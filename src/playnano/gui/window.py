"""
Main GUI window for browsing and exporting HS-AFM image stacks.

Provides:
- Frame playback controls (play/pause, slider, FPS).
- Raw vs. processed toggling and filter application.
- Z-scale histogram with draggable range lines.
- Export tabs for GIF, NPZ, OME-TIFF, HDF5.
"""

import logging
from importlib.resources import files
from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
from matplotlib import colors
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QListWidget,
    QListWidgetItem,
    QAbstractItemView,
    QMessageBox,
    QFileDialog,
    QInputDialog,
)

from playnano.afm_stack import AFMImageStack
from playnano.gui.widgets.controls import PlaybackControls
from playnano.gui.widgets.viewer import ViewerWidget
from playnano.processing.pipeline import ProcessingPipeline
from playnano.utils.colormaps import DEFAULT_CMAP
from playnano.utils.constants import default_steps_with_kwargs
from playnano.utils.io_utils import compute_zscale_range, prepare_output_directory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main window for the playNano GUI application."""

    def __init__(
        self,
        afm_stack: AFMImageStack,
        processing_steps: Optional[list[tuple[str, dict]]] = None,
        output_dir: Optional[str] = None,
        output_name: str = "",
        scale_bar_nm: int = 100,
        zmin: str = "auto",
        zmax: str = "auto",
        cmap: str = DEFAULT_CMAP,
        fps: float = 5.0,
    ):
        """
        Initialize the main application window.

        Parameters
        ----------
        afm_stack : AFMImageStack
            The loaded AFM image stack to display and process.
        processing_steps : list of (str, dict), optional
            A list of (filter_name, kwargs) tuples defining the default
            processing pipeline steps.  If None, defaults will be used.
        output_dir : str, optional
            Base directory in which to write exported files.
        output_name : str, default="playNano_export"
            Base filename to use for exports.
        scale_bar_nm : int, default=100
            Physical length (nm) of the scale bar to draw on images.
        zmin, zmax : 'auto' or float, default="auto"
            Display range endpoints; if "auto", they will be computed
            from the data.
        cmap : str, default=DEFAULT_CMAP
            Name of the colormap to use for visualisation on launch.
        fps : float, default=5.0
            Initial frame rate for the GIF in frames per second.
        Returns
        -------
        None

        Raises
        ------
        ValueError
            If zmin/zmax cannot be parsed (not 'auto' or float).

        """
        super().__init__()
        self.setWindowTitle("playNano Player")

        steps_path = files("playnano.resources.fonts").joinpath(
            "Steps-Mono/Steps-Mono.otf"
        )
        steps_id = QFontDatabase.addApplicationFont(str(steps_path))

        basic_path = files("playnano.resources.fonts").joinpath(
            "basic/basic_regular.ttf"
        )
        basic_id = QFontDatabase.addApplicationFont(str(basic_path))

        steps_family = (
            QFontDatabase.applicationFontFamilies(steps_id)[0]
            if steps_id != -1
            else None
        )
        basic_family = (
            QFontDatabase.applicationFontFamilies(basic_id)[0]
            if basic_id != -1
            else None
        )

        if not steps_family:
            logger.warning(
                "Failed to load Steps Mono font. Falling back to Arial for annotations."
            )
            steps_family = "Arial"

        if not basic_family:
            logger.warning("Failed to load basic font. GUI stylesheet will fallback.")

        self._available_cmaps = [
            DEFAULT_CMAP,
            "playnano_gold",
            "classic_afm",
            "afmhot",
            "gray",
            "viridis",
            "cividis",
            "magma",
            "inferno",
            "plasma",
            "coolwarm",
            "turbo",
        ]

        self._cmap_name = cmap if cmap in self._available_cmaps else DEFAULT_CMAP

        self.annotation_font = QFont(steps_family, 18)

        self.afm_stack: AFMImageStack = afm_stack

        # if this stack was loaded from one of our bundles, it will have
        # a 'raw' snapshot in processed.  Treat that as the "true" raw
        # and the stack.data as the "flat" (processed) frames.
        if "raw" in self.afm_stack.processed:
            # raw frames (unfiltered)
            self._frames = self.afm_stack.processed["raw"]
            # processed / "flat" frames
            self._flat = self.afm_stack.data.copy()
            # start in processed view by default
            self._show_flat = True
        else:
            # standard case: no prior bundle, stack.data is raw
            self._frames = self.afm_stack.data
            self._flat = None
            self._show_flat = False

        # self.resize(
        #     int(self.afm_stack.width * 1.5),
        #     self.afm_stack.height + 200,
        # )
        self.resize(1200, 800)
        self.processing_steps: list[tuple[str, dict]] = processing_steps or []
        # Per-tab processing steps keyed by tab name.  The "Processing" and
        # "Analysis" tabs each own an independent pipeline.
        self._tab_processing_steps: dict[str, list[tuple[str, dict]]] = {}
        self.output_dir = output_dir
        self.output_name = output_name
        self.scale_bar_nm = scale_bar_nm
        self.zmin = zmin
        self.zmax = zmax
        self._idx = 0
        self._percentile_P = 25
        self.fps = fps

        # Raw view z-scale
        self._zmin_raw, self._zmax_raw = compute_zscale_range(
            self._frames, zmin=zmin, zmax=zmax
        )
        self._zperc_raw = float(np.percentile(self._frames, self._percentile_P))

        # Processed (flat) view z-scale
        if self._flat is not None:
            self._zmin_flat, self._zmax_flat = compute_zscale_range(
                self._flat, zmin=zmin, zmax=zmax
            )
            self._zperc_flat = float(np.percentile(self._flat, self._percentile_P))
        else:
            # No processed stack yet: initialize to raw values
            self._zmin_flat, self._zmax_flat = self._zmin_raw, self._zmax_raw
            self._zperc_flat = self._zperc_raw

        # Prepare Matplotlib Figure and Canvas
        self.hist_fig = Figure(figsize=(4, 2))
        self.hist_fig.patch.set_facecolor("#252525")
        self.hist_canvas = FigureCanvas(self.hist_fig)
        self.hist_ax = self.hist_fig.add_subplot(111)

        # Create spin boxes for numeric zmin/zmax control
        RANGE_MIN = -1e5
        RANGE_MAX = +1e5

        self.zmin_spin = QDoubleSpinBox()
        self.zmin_spin.setRange(RANGE_MIN, RANGE_MAX)
        self.zmin_spin.setSingleStep(0.1)
        self.zmin_spin.setValue(self._zmin_raw)
        self.zmin_spin.setDecimals(1)

        self.zmax_spin = QDoubleSpinBox()
        self.zmax_spin.setRange(RANGE_MIN, RANGE_MAX)
        self.zmax_spin.setSingleStep(0.1)
        self.zmax_spin.setValue(self._zmax_raw)
        self.zmax_spin.setDecimals(1)

        self._init_ui(fps=self.fps)

    def _init_ui(self, fps=5.0):
        """
        Construct and lay out all GUI widgets.

        This method builds the left-hand viewer panel, playback controls,
        annotation toggles, and right-hand export tabs.

        Returns
        -------
        None
        """

        # ─── Top-level container ─────────────────────────────────
        container = QWidget()
        main_layout = QHBoxLayout(container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ─── Left Panel ─────────────────────────────────────
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # Set zero margins and spacing so viewer is flush
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # Viewer widget stays at the top, no padding
        self.viewer = ViewerWidget()
        self.viewer.setObjectName("viewer")
        self.viewer.setMinimumSize(min(self.afm_stack.width, 256), 256)
        self.viewer.set_annotation_font(self.annotation_font)
        self.viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.viewer.set_background_color(
            z_to_rgb(
                self._zperc_raw,
                self._zmin_raw,
                self._zmax_raw,
                cmap_name=self._cmap_name,
            )
        )
        left_layout.addWidget(self.viewer)

        # Wrap the controls in a container widget with padding
        controls_container = QWidget()
        controls_layout = QVBoxLayout(controls_container)
        controls_layout.setContentsMargins(10, 10, 10, 10)  # <-- padding here
        controls_layout.setSpacing(8)  # spacing between controls

        # Annotation controls
        self.show_timestamp_box = QCheckBox("Show Timestamp")
        self.show_timestamp_box.setChecked(True)
        self.show_timestamp_box.toggled.connect(lambda: self.show_frame(self._idx))
        self.show_scale_bar_box = QCheckBox("Show Scale Bar")
        self.show_scale_bar_box.setChecked(True)
        self.show_scale_bar_box.toggled.connect(lambda: self.show_frame(self._idx))

        annotation_hbox = QHBoxLayout()
        annotation_hbox.addWidget(self.show_timestamp_box)
        annotation_hbox.addWidget(self.show_scale_bar_box)
        controls_layout.addLayout(annotation_hbox)

        self.controls = PlaybackControls(initial_fps=fps)
        play_btn = self.controls.play_btn
        fps_label = QLabel("FPS:")
        fps_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)

        n_frames = self._frames.shape[0]
        slider = self.controls.slider
        slider.setRange(0, n_frames - 1)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(max(1, n_frames // 10))
        slider.valueChanged.connect(self.show_frame)
        slider.setValue(0)

        play_btn.setFixedSize(78, 30)
        play_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        slider.setMinimumWidth(200)

        fps_container = QWidget()
        fps_layout = QHBoxLayout(fps_container)
        fps_layout.setContentsMargins(0, 0, 0, 0)
        fps_layout.setSpacing(5)
        fps_layout.addWidget(fps_label)
        fps_layout.addWidget(self.controls.fps_box)
        fps_layout.addStretch(1)
        self.controls.fps_box.setFixedWidth(80)

        playback_hbox = QHBoxLayout()
        playback_hbox.addWidget(play_btn)
        playback_hbox.addSpacing(10)
        playback_hbox.addWidget(slider, 1)
        playback_hbox.addWidget(fps_container)

        controls_layout.addLayout(playback_hbox)

        self.controls.play_btn.clicked.connect(self.toggle_play)
        self.controls.fps_box.valueChanged.connect(self._update_timer_interval)

        self.apply_btn = QPushButton("Apply Filters (F)")
        self.toggle_proc_btn = QPushButton("Toggle Raw/Processed (R)")

        filter_hbox = QHBoxLayout()
        filter_hbox.addWidget(self.apply_btn)
        filter_hbox.addWidget(self.toggle_proc_btn)
        controls_layout.addLayout(filter_hbox)

        self.apply_btn.clicked.connect(lambda: self.apply_filters(self.processing_tab))
        self.toggle_proc_btn.clicked.connect(self.toggle_processed)

        # Add the controls container (with padding) below the viewer
        left_layout.addWidget(controls_container)

        main_layout.addWidget(left_panel, 2)

        # ─── Right Panel ─────────────────────────────────────────────────────
        right_panel = QWidget()
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(0, 0, 0, 0)
        right_panel_layout.setSpacing(6)
        right_panel.setMinimumWidth(250)
        right_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        # ── Z-Scale Histogram (always visible at the top) ────────────────────
        hist_group = QGroupBox("Z-Scale Histogram")
        hist_layout = QVBoxLayout(hist_group)
        hist_layout.setContentsMargins(10, 25, 10, 10)
        hist_group.setFixedHeight(150)

        # Matplotlib canvas
        hist_layout.addWidget(self.hist_canvas)

        # Spinboxes beneath the canvas
        spin_layout = QHBoxLayout()
        spin_layout.addWidget(QLabel("zmin:"))
        spin_layout.addWidget(self.zmin_spin)
        spin_layout.addSpacing(10)
        spin_layout.addWidget(QLabel("zmax:"))
        spin_layout.addWidget(self.zmax_spin)
        hist_layout.addLayout(spin_layout)

        # Auto button on its own line, right-aligned
        self.auto_btn = QPushButton("Auto")
        self.auto_btn.setToolTip("Reset to automatic (1st/99th percentile) z-range")
        hist_layout.addWidget(self.auto_btn, alignment=Qt.AlignRight)

        hist_group.setLayout(hist_layout)

        self.zmin_spin.setFixedWidth(80)
        self.zmax_spin.setFixedWidth(80)
        self.auto_btn.setFixedHeight(30)
        self.auto_btn.setFixedWidth(60)

        right_panel_layout.addWidget(hist_group)

        # ── Tabs (below the histogram) ───────────────────────────────────────
        right_tabs = QTabWidget()
        right_tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        # ── File Tab ───────────────────────────────────────────────────────
        file_tab = QWidget()
        file_layout = QVBoxLayout(file_tab)
        file_layout.setContentsMargins(10, 10, 10, 10)

        # File operations group
        file_ops_group = QGroupBox("File Operations")
        file_ops_layout = QVBoxLayout()
        file_ops_layout.setContentsMargins(10, 25, 10, 10)

        # Open file / folder buttons
        self.open_file_btn = QPushButton("📂 Open File...")
        self.open_file_btn.setToolTip(
            "Open a new AFM image stack from a file (NPZ, TIFF, HDF5, H5-JPK, ASD, ARIS)"
        )
        self.open_file_btn.setFixedHeight(35)

        self.open_folder_btn = QPushButton("📁 Open Folder...")
        self.open_folder_btn.setToolTip(
            "Open an AFM image stack from a folder (JPK, SPM)"
        )
        self.open_folder_btn.setFixedHeight(35)

        file_ops_layout.addWidget(self.open_file_btn)
        file_ops_layout.addWidget(self.open_folder_btn)
        file_ops_layout.addStretch()

        # Exit button at bottom
        self.exit_btn = QPushButton("🚪 Exit")
        self.exit_btn.setToolTip("Exit the application")
        self.exit_btn.setFixedHeight(35)
        file_ops_layout.addWidget(self.exit_btn)

        file_ops_group.setLayout(file_ops_layout)

        # File info group
        file_info_group = QGroupBox("Current File Info")
        file_info_layout = QVBoxLayout()
        file_info_layout.setContentsMargins(10, 25, 10, 10)

        self.file_info_label = QLabel("No file loaded")
        self.file_info_label.setWordWrap(True)
        self.file_info_label.setStyleSheet("color: #888; font-size: 10pt;")

        # Add some file statistics
        self.file_stats_label = QLabel("")
        self.file_stats_label.setStyleSheet("color: #666; font-size: 9pt;")

        file_info_layout.addWidget(self.file_info_label)
        file_info_layout.addWidget(self.file_stats_label)
        file_info_group.setLayout(file_info_layout)

        file_layout.addWidget(file_ops_group)
        file_layout.addWidget(file_info_group)
        file_layout.addStretch()

        right_tabs.addTab(file_tab, "File")

        # ── Processing Tab ────────────────────────────────────────────────────
        self.processing_tab = self._create_pipeline_tab("Processing")
        right_tabs.addTab(self.processing_tab, "Processing")

        # ── Analysis Tab ──────────────────────────────────────────────────────
        self.analysis_tab = self._create_pipeline_tab("Analysis")
        right_tabs.addTab(self.analysis_tab, "Analysis")

        # ── Export Tab ───────────────────────────────────────────────────────
        export_tab = QWidget()
        export_layout = QVBoxLayout(export_tab)

        # ── Group: Animation Export ────────────────────────────────────────────────
        animated_group = QGroupBox("Save Animated Data")
        animated_layout = QVBoxLayout()
        animated_layout.setContentsMargins(10, 25, 10, 10)

        self.animated_raw_radio = QRadioButton("Save Raw")
        self.animated_processed_radio = QRadioButton("Save Processed")
        self.animated_processed_radio.setChecked(True)

        animated_radio_group = QButtonGroup(self)
        animated_radio_group.addButton(self.animated_raw_radio)
        animated_radio_group.addButton(self.animated_processed_radio)

        # Format checkboxes in a horizontal layout
        animated_hbox = QHBoxLayout()
        self.export_gif_cb = QCheckBox("GIF")
        self.export_mp4_cb = QCheckBox("MP4")
        self.export_avi_cb = QCheckBox("AVI")
        self.export_png_folder_cb = QCheckBox("PNG Folder")

        for cb in [
            self.export_gif_cb,
            self.export_mp4_cb,
            self.export_avi_cb,
            self.export_png_folder_cb,
        ]:
            cb.setChecked(True)
            animated_hbox.addWidget(cb)

        animated_layout.addLayout(animated_hbox)

        self.save_animated_btn = QPushButton("Save Animated Data")

        radio_row = QHBoxLayout()
        radio_row.addWidget(self.animated_raw_radio)
        radio_row.addWidget(self.animated_processed_radio)

        animated_layout.addLayout(radio_row)
        animated_layout.addWidget(self.save_animated_btn)
        animated_group.setLayout(animated_layout)

        # ── Group:Colour map selector ─────────────────────────────
        color_group = QGroupBox("Colour map selector")
        color_layout = QVBoxLayout(color_group)
        color_layout.setContentsMargins(10, 25, 10, 25)
        color_group.setFixedHeight(30)

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(self._available_cmaps)

        self.cmap_combo.setCurrentText(self._cmap_name)
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)

        export_layout.addWidget(QLabel("Colormap"))
        export_layout.addWidget(self.cmap_combo)
        export_layout.addSpacing(10)

        # ── Group: Data Export ───────────────────────────────────────────────
        data_group = QGroupBox("Data Export")
        data_layout = QVBoxLayout()
        data_layout.setContentsMargins(10, 25, 10, 10)

        # Add radio buttons for processed/raw selection
        self.data_raw_radio = QRadioButton("Export Raw")
        self.data_processed_radio = QRadioButton("Export Processed")
        self.data_processed_radio.setChecked(True)

        data_radio_group = QButtonGroup(self)
        data_radio_group.addButton(self.data_raw_radio)
        data_radio_group.addButton(self.data_processed_radio)

        radio_row = QHBoxLayout()
        radio_row.addWidget(self.data_raw_radio)
        radio_row.addWidget(self.data_processed_radio)
        data_layout.addLayout(radio_row)

        # Format checkboxes in a horizontal layout
        format_hbox = QHBoxLayout()
        self.export_npz_cb = QCheckBox("NPZ")
        self.export_ome_tiff_cb = QCheckBox("OME-TIFF")
        self.export_h5_cb = QCheckBox("HDF5")

        for cb in [self.export_npz_cb, self.export_ome_tiff_cb, self.export_h5_cb]:
            cb.setChecked(True)
            format_hbox.addWidget(cb)

        data_layout.addLayout(format_hbox)

        # Export button
        self.export_btn = QPushButton("Export Selected")
        data_layout.addWidget(self.export_btn)
        data_group.setLayout(data_layout)

        # ── Add to export tab layout ─────────────────────────────────────────
        export_layout.addWidget(animated_group)
        export_layout.addSpacing(10)
        export_layout.addWidget(data_group)
        export_layout.addStretch(1)

        right_tabs.addTab(export_tab, "Export")

        # Add the tabs to the right panel, below the histogram
        right_panel_layout.addWidget(right_tabs, 1)

        main_layout.addWidget(right_panel, 1)

        self.setCentralWidget(container)

        # Connect file tab signals
        self.open_file_btn.clicked.connect(self._on_open_file)
        self.open_folder_btn.clicked.connect(self._on_open_folder)
        self.exit_btn.clicked.connect(self.close)

        self.save_animated_btn.clicked.connect(self._export_animated)
        self.export_btn.clicked.connect(self._export_checked)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next_frame)
        self._update_export_options()
        self.show_frame(0)

        # Draw histogram & connect interactions
        QTimer.singleShot(0, self._draw_bars)
        QTimer.singleShot(0, self._init_lines)
        QTimer.singleShot(0, self._connect_hist_events)

        # Connect spin boxes to slot
        self.zmin_spin.valueChanged.connect(
            lambda v: self._on_spinbox_changed("min", v)
        )
        self.zmax_spin.valueChanged.connect(
            lambda v: self._on_spinbox_changed("max", v)
        )
        self.auto_btn.clicked.connect(self._on_auto)

        # Update file info with current data
        self._update_file_info()

        # Update pipeline info for both tabs (now that all widgets are created)
        self._update_pipeline_info(
            self.processing_tab.pipeline_status_label,
            self.processing_tab.filter_list,
            self.processing_tab.tab_name,
        )
        self._update_pipeline_info(
            self.analysis_tab.pipeline_status_label,
            self.analysis_tab.filter_list,
            self.analysis_tab.tab_name,
        )

        # Gate interactions based on whether a real file is loaded
        self._update_interaction_state()

    def _create_pipeline_tab(self, tab_name):
        """
        Create a processing-pipeline tab with its own independent widgets.

        Parameters
        ----------
        tab_name : str
            Human-readable name used for logging and widget object names.

        Returns
        -------
        QWidget
            The fully constructed tab widget.
        """
        # Give each tab its own independent processing-steps list
        if tab_name not in self._tab_processing_steps:
            self._tab_processing_steps[tab_name] = list(self.processing_steps)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        # Pipeline controls group
        pipeline_group = QGroupBox(f"{tab_name} Pipeline")
        pipeline_controls_layout = QVBoxLayout()
        pipeline_controls_layout.setContentsMargins(10, 25, 10, 10)

        pipeline_label = QLabel(
            "Use the buttons below to reorder filters.\n"
            "Select a filter and click 'Move Up' or 'Move Down'."
        )
        pipeline_label.setWordWrap(True)
        pipeline_label.setStyleSheet("color: #aaa; font-size: 10pt;")
        pipeline_controls_layout.addWidget(pipeline_label)

        pipeline_controls_layout.addSpacing(5)

        # Filter list (no drag-and-drop)
        filter_list = QListWidget()
        filter_list.setMinimumHeight(150)
        filter_list.setMaximumHeight(300)
        filter_list.setStyleSheet("""
            QListWidget {
                background-color: #2a2a2a;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 6px;
                color: #ddd;
                border-bottom: 1px solid #333;
            }
            QListWidget::item:selected {
                background-color: #3a5a7a;
                color: white;
            }
            QListWidget::item:hover {
                background-color: #333;
            }
        """)
        filter_list.setSelectionMode(QAbstractItemView.SingleSelection)
        pipeline_controls_layout.addWidget(filter_list)

        # Move up/down buttons
        move_row = QHBoxLayout()
        move_up_btn = QPushButton("⬆ Move Up")
        move_up_btn.setToolTip("Move the selected filter up")
        move_up_btn.setFixedHeight(30)
        move_down_btn = QPushButton("⬇ Move Down")
        move_down_btn.setToolTip("Move the selected filter down")
        move_down_btn.setFixedHeight(30)
        move_row.addWidget(move_up_btn)
        move_row.addWidget(move_down_btn)
        pipeline_controls_layout.addLayout(move_row)

        # Add/remove/clear buttons
        button_row = QHBoxLayout()
        add_filter_btn = QPushButton("➕ Add Filter")
        add_filter_btn.setToolTip("Add a new filter to the pipeline")
        add_filter_btn.setFixedHeight(30)
        remove_filter_btn = QPushButton("➖ Remove Selected")
        remove_filter_btn.setToolTip("Remove the selected filter from the pipeline")
        remove_filter_btn.setFixedHeight(30)
        clear_pipeline_btn = QPushButton("🗑️ Clear All")
        clear_pipeline_btn.setToolTip("Remove all filters from the pipeline")
        clear_pipeline_btn.setFixedHeight(30)
        button_row.addWidget(add_filter_btn)
        button_row.addWidget(remove_filter_btn)
        button_row.addWidget(clear_pipeline_btn)
        pipeline_controls_layout.addLayout(button_row)

        pipeline_controls_layout.addSpacing(10)

        # Apply pipeline button
        apply_pipeline_btn = QPushButton("▶ Apply Pipeline")
        apply_pipeline_btn.setToolTip("Apply all filters in the pipeline")
        apply_pipeline_btn.setFixedHeight(35)
        apply_pipeline_btn.setStyleSheet("""
            QPushButton {
                font-weight: bold;
                background-color: #2a5a2a;
            }
            QPushButton:hover {
                background-color: #3a7a3a;
            }
        """)
        pipeline_controls_layout.addWidget(apply_pipeline_btn)

        pipeline_group.setLayout(pipeline_controls_layout)

        # Pipeline info group
        pipeline_info_group = QGroupBox("Pipeline Status")
        pipeline_info_layout = QVBoxLayout()
        pipeline_info_layout.setContentsMargins(10, 25, 10, 10)

        pipeline_status_label = QLabel("Pipeline not applied")
        pipeline_status_label.setStyleSheet("color: #888;")
        pipeline_info_layout.addWidget(pipeline_status_label)

        processing_time_label = QLabel("Last processing time: N/A")
        processing_time_label.setStyleSheet("color: #666; font-size: 9pt;")
        pipeline_info_layout.addWidget(processing_time_label)

        pipeline_info_group.setLayout(pipeline_info_layout)

        layout.addWidget(pipeline_group)
        layout.addWidget(pipeline_info_group)
        layout.addStretch()

        # Stash widget references on the tab for easy access
        tab.filter_list = filter_list
        tab.move_up_btn = move_up_btn
        tab.move_down_btn = move_down_btn
        tab.add_filter_btn = add_filter_btn
        tab.remove_filter_btn = remove_filter_btn
        tab.clear_pipeline_btn = clear_pipeline_btn
        tab.apply_pipeline_btn = apply_pipeline_btn
        tab.pipeline_status_label = pipeline_status_label
        tab.processing_time_label = processing_time_label
        tab.tab_name = tab_name

        # Connect signals, closing over this tab's widgets
        move_up_btn.clicked.connect(
            lambda: self._move_filter_up(filter_list, tab_name)
        )
        move_down_btn.clicked.connect(
            lambda: self._move_filter_down(filter_list, tab_name)
        )
        add_filter_btn.clicked.connect(
            lambda: self._on_add_pipeline_step(
                filter_list, pipeline_status_label, tab_name
            )
        )
        remove_filter_btn.clicked.connect(
            lambda: self._on_remove_pipeline_step(
                filter_list, pipeline_status_label, tab_name
            )
        )
        clear_pipeline_btn.clicked.connect(
            lambda: self._on_clear_pipeline(
                filter_list, pipeline_status_label, tab_name
            )
        )
        apply_pipeline_btn.clicked.connect(
            lambda: self.apply_filters(tab)
        )

        return tab

    def _get_tab_steps(self, tab_name):
        """Return the processing-steps list for a given tab name."""
        return self._tab_processing_steps.setdefault(tab_name, [])

    def _get_tab_for_name(self, tab_name):
        """Return the pipeline tab widget for a given tab name."""
        if tab_name == "Analysis":
            return getattr(self, "analysis_tab", None)
        return getattr(self, "processing_tab", None)

    # ------------------------------------------------------------------
    # Data / state helpers
    # ------------------------------------------------------------------

    def _has_real_data(self) -> bool:
        """Return True if a real stack is loaded (not the placeholder)."""
        fp = getattr(self.afm_stack, "file_path", None)
        return bool(fp) and str(fp) not in ("", ".")

    def _update_interaction_state(self):
        """
        Enable or disable interactions based on whether a real file is loaded.

        When no real stack is loaded (the placeholder is in use), filters,
        pipelines, and exports are disabled.  Once a file is opened via the
        File tab, the relevant buttons are re-enabled by calling this method
        from `_replace_stack`.

        Returns
        -------
        None
        """
        has_real = self._has_real_data()

        # Left-panel playback/filters
        self.apply_btn.setEnabled(has_real)

        # Pipeline tabs: all editing and application controls
        for tab in (
            getattr(self, "processing_tab", None),
            getattr(self, "analysis_tab", None),
        ):
            if tab is None:
                continue
            tab.add_filter_btn.setEnabled(has_real)
            tab.remove_filter_btn.setEnabled(has_real)
            tab.clear_pipeline_btn.setEnabled(has_real)
            tab.move_up_btn.setEnabled(has_real)
            tab.move_down_btn.setEnabled(has_real)
            tab.apply_pipeline_btn.setEnabled(has_real)

        # Exports (also gated on processed data availability inside
        # _update_export_options, which we call for the filtered radios)
        self._update_export_options()
        if not has_real:
            # Force exports off, even if _update_export_options left them on
            self.export_btn.setEnabled(False)
            self.save_animated_btn.setEnabled(False)
            self.export_gif_cb.setEnabled(False)
            self.export_mp4_cb.setEnabled(False)
            self.export_avi_cb.setEnabled(False)
            self.export_png_folder_cb.setEnabled(False)
            self.export_npz_cb.setEnabled(False)
            self.export_ome_tiff_cb.setEnabled(False)
            self.export_h5_cb.setEnabled(False)
            self.animated_raw_radio.setEnabled(False)
            self.data_raw_radio.setEnabled(False)
        else:
            self.export_gif_cb.setEnabled(True)
            self.export_mp4_cb.setEnabled(True)
            self.export_avi_cb.setEnabled(True)
            self.export_png_folder_cb.setEnabled(True)
            self.export_npz_cb.setEnabled(True)
            self.export_ome_tiff_cb.setEnabled(True)
            self.export_h5_cb.setEnabled(True)
            self.animated_raw_radio.setEnabled(True)
            self.data_raw_radio.setEnabled(True)

    # ------------------------------------------------------------------
    # Filter registry helpers
    # ------------------------------------------------------------------

    def _get_filter_registry(self) -> dict:
        """Return the {name: callable} dict of registered filters."""
        try:
            from playnano.processing import filters as filters_mod
        except ImportError:
            logger.warning("Could not import playnano.processing.filters")
            return {}
        try:
            return filters_mod.register_filters()
        except Exception as e:
            logger.error(f"register_filters() failed: {e}")
            return {}

    def _get_available_filters(self) -> list[str]:
        """Return the sorted list of registered filter names."""
        return sorted(self._get_filter_registry().keys())

    def _prompt_filter_params(self, filter_name: str):
        """
        Prompt the user for any keyword arguments of the given filter.

        Only parameters without a default are strictly required; parameters
        with defaults are prefilled and may be left unchanged by pressing OK.

        Returns
        -------
        dict or None
            Parsed kwargs, or None if the user cancelled any prompt.
        """
        import inspect

        fn = self._get_filter_registry().get(filter_name)
        if fn is None:
            return {}

        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            # Builtins or otherwise uninspectable: no params
            return {}

        # Names that represent the array argument, not user-facing kwargs
        skip_names = {"self", "data", "arr", "image", "frame", "stack"}

        params: dict = {}
        for name, p in sig.parameters.items():
            if name in skip_names:
                continue
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue

            has_default = p.default is not inspect.Parameter.empty
            default = p.default if has_default else ""
            # Prefill with the default so pressing OK keeps it
            prefill = "" if default == "" else str(default)

            text, ok = QInputDialog.getText(
                self,
                f"{filter_name} — {name}",
                (
                    f"Value for '{name}'"
                    + (f" (default {default})" if has_default else " (required)")
                    + ":"
                ),
                text=prefill,
            )
            if not ok:
                return None

            if text == "":
                if has_default:
                    continue  # keep the default (i.e., omit from kwargs)
                QMessageBox.warning(
                    self,
                    "Missing value",
                    f"Parameter '{name}' is required.",
                )
                return None

            try:
                params[name] = self._coerce_param(text, p)
            except ValueError:
                QMessageBox.warning(
                    self,
                    "Invalid value",
                    f"Could not parse '{text}' for parameter '{name}'.",
                )
                return None

        return params

    @staticmethod
    def _coerce_param(text: str, param):
        """Best-effort coercion of a text field to the parameter's type."""
        ann = param.annotation
        default = param.default

        # Annotation first (most reliable)
        if ann is int:
            return int(text)
        if ann is float:
            return float(text)
        if ann is bool:
            return text.strip().lower() in {"1", "true", "yes", "y", "on"}
        if ann in (list, tuple):
            parts = [p.strip() for p in text.split(",") if p.strip()]
            try:
                return [float(p) for p in parts]
            except ValueError:
                return parts
        # Fall back to the default's type
        if isinstance(default, bool):
            return text.strip().lower() in {"1", "true", "yes", "y", "on"}
        if isinstance(default, int):
            return int(text)
        if isinstance(default, float):
            return float(text)
        # Last resort: plain string
        return text

    def _move_filter_up(self, filter_list, tab_name="Processing"):
        """Move the selected filter up in the given list."""
        current_row = filter_list.currentRow()
        if current_row > 0:
            item = filter_list.takeItem(current_row)
            item_text = item.text()
            item_data = item.data(Qt.UserRole)
            new_item = QListWidgetItem(item_text)
            new_item.setData(Qt.UserRole, item_data)
            filter_list.insertItem(current_row - 1, new_item)
            filter_list.setCurrentItem(new_item)
            self._update_processing_steps_from_list(filter_list, tab_name)
            logger.info(f"Moved filter up: {item_text}")

    def _move_filter_down(self, filter_list, tab_name="Processing"):
        """Move the selected filter down in the given list."""
        current_row = filter_list.currentRow()
        if current_row >= 0 and current_row < filter_list.count() - 1:
            item = filter_list.takeItem(current_row)
            item_text = item.text()
            item_data = item.data(Qt.UserRole)
            new_item = QListWidgetItem(item_text)
            new_item.setData(Qt.UserRole, item_data)
            filter_list.insertItem(current_row + 1, new_item)
            filter_list.setCurrentItem(new_item)
            self._update_processing_steps_from_list(filter_list, tab_name)
            logger.info(f"Moved filter down: {item_text}")

    def _update_processing_steps_from_list(self, filter_list, tab_name="Processing"):
        """Update the tab's processing-steps list from the given list's order."""
        new_steps = []
        for i in range(filter_list.count()):
            item = filter_list.item(i)
            step_data = item.data(Qt.UserRole)
            if step_data:
                new_steps.append(step_data)
        self._tab_processing_steps[tab_name] = new_steps
        # Keep the legacy shared attribute in sync with the Processing tab
        if tab_name == "Processing":
            self.processing_steps = new_steps

    def _update_file_info(self):
        """
        Update the file info display with current stack information.

        Shows the loaded file/folder name and frame statistics when a real
        stack is loaded.  When the GUI was launched without a file (i.e. the
        placeholder stack is in use), shows a prompt directing the user to
        the File tab's open buttons instead of misleading stats for the
        empty placeholder array.
        """
        if not hasattr(self, "afm_stack") or self.afm_stack is None:
            self.file_info_label.setText("No file loaded")
            self.file_stats_label.setText("")
            return

        if not self._has_real_data():
            self.file_info_label.setText(
                "No file loaded — use 'Open File...' or 'Open Folder...'"
            )
            self.file_stats_label.setText("")
            return

        n_frames = self._frames.shape[0]
        height, width = self._frames.shape[1], self._frames.shape[2]
        filename = Path(str(self.afm_stack.file_path)).name

        self.file_info_label.setText(f"File: {filename}")
        self.file_stats_label.setText(
            f"Frames: {n_frames} | Size: {width}×{height} | "
            f"Raw/Processed: {self._show_flat}"
        )

    def _update_pipeline_info(
        self, status_label=None, filter_list=None, tab_name="Processing"
    ):
        """Update the pipeline status label for a given tab."""
        if status_label is None:
            return
        steps = self._get_tab_steps(tab_name)
        if steps and len(steps) > 0:
            status_label.setText(
                f"Pipeline ready to apply ({len(steps)} steps)"
            )
            status_label.setStyleSheet("color: #4CAF50;")
        else:
            status_label.setText("Pipeline not applied")
            status_label.setStyleSheet("color: #888;")

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    def _on_open_file(self):
        """Handle the Open File button click."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open AFM Data File",
            "",
            (
                "All Supported Files "
                "(*.npz *.tif *.tiff *.ome.tif *.ome.tiff *.h5 *.hdf5 "
                "*.h5-jpk *.asd *.aris);;"
                "playNano Bundles (*.npz *.tif *.tiff *.ome.tif *.h5);;"
                "Instrument Files (*.h5-jpk *.asd *.aris);;"
                "All Files (*)"
            ),
        )
        if not file_path:
            return
        self._load_and_swap(file_path)

    def _on_open_folder(self):
        """Handle the Open Folder button click."""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Open AFM Data Folder",
            "",
            QFileDialog.ShowDirsOnly,
        )
        if not folder_path:
            return
        self._load_and_swap(folder_path)

    def _load_and_swap(self, path_str: str):
        """
        Load an AFM stack from a file or folder and swap it into the viewer.

        Parameters
        ----------
        path_str : str
            Path to a file or folder supported by ``AFMImageStack.load_data``.

        Returns
        -------
        None
        """
        path = Path(path_str)
        # Cursor feedback for potentially slow loads
        self.setCursor(Qt.WaitCursor)
        try:
            new_stack = AFMImageStack.load_data(path)
        except Exception as e:
            self.unsetCursor()
            logger.exception(f"Failed to load AFM data from {path}")
            QMessageBox.critical(
                self,
                "Error Loading File",
                f"Failed to load '{path.name}':\n{e}",
            )
            return

        try:
            self._replace_stack(new_stack, source_path=path)
        except Exception as e:
            self.unsetCursor()
            logger.exception("Failed to swap in the new stack")
            QMessageBox.critical(
                self,
                "Error Swapping Stack",
                f"Loaded the file but failed to update the viewer:\n{e}",
            )
            return
        finally:
            self.unsetCursor()

        logger.info(f"Loaded new stack from {path}")

    def _replace_stack(self, new_stack: AFMImageStack, source_path: Optional[Path] = None):
        """
        Swap in a new AFMImageStack and refresh all dependent GUI state.

        Parameters
        ----------
        new_stack : AFMImageStack
            The freshly loaded stack.
        source_path : Path, optional
            Path the stack was loaded from; stored for display/logging.

        Returns
        -------
        None
        """
        # --- 1. Stop playback so a stale timer can't tick on the old array
        if self._timer.isActive():
            self._timer.stop()
            self.controls.play_btn.setText("▶️ Play")

        # --- 2. Swap the stack and re-derive raw / flat references
        self.afm_stack = new_stack
        if source_path is not None:
            try:
                self.afm_stack.file_path = source_path
            except Exception:
                pass  # harmless if the attribute is read-only

        if "raw" in self.afm_stack.processed:
            self._frames = self.afm_stack.processed["raw"]
            self._flat = self.afm_stack.data.copy()
            self._show_flat = True
        else:
            self._frames = self.afm_stack.data
            self._flat = None
            self._show_flat = False

        # --- 3. Reset frame index and recompute z-ranges from scratch
        self._idx = 0
        self._zmin_raw, self._zmax_raw = compute_zscale_range(
            self._frames, zmin=self.zmin, zmax=self.zmax
        )
        self._zperc_raw = float(np.percentile(self._frames, self._percentile_P))
        if self._flat is not None:
            self._zmin_flat, self._zmax_flat = compute_zscale_range(
                self._flat, zmin=self.zmin, zmax=self.zmax
            )
            self._zperc_flat = float(
                np.percentile(self._flat, self._percentile_P)
            )
        else:
            self._zmin_flat, self._zmax_flat = self._zmin_raw, self._zmax_raw
            self._zperc_flat = self._zperc_raw

        # --- 4. Update viewer geometry (new stack may differ in size)
        self.viewer.setMinimumSize(min(self.afm_stack.width, 256), 256)

        # --- 5. Reset playback slider to new frame count
        n_frames = self._frames.shape[0]
        self.controls.slider.blockSignals(True)
        self.controls.slider.setRange(0, max(0, n_frames - 1))
        self.controls.slider.setTickInterval(max(1, n_frames // 10))
        self.controls.slider.setValue(0)
        self.controls.slider.blockSignals(False)

        # --- 6. Sync spinboxes to the new raw range (no signals)
        lo, hi = sorted((self._zmin_raw, self._zmax_raw))
        self.zmin_spin.blockSignals(True)
        self.zmax_spin.blockSignals(True)
        self.zmin_spin.setValue(lo)
        self.zmax_spin.setValue(hi)
        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(False)

        # --- 7. Clear per-tab pipelines so the new stack starts fresh
        for tab in (getattr(self, "processing_tab", None),
                    getattr(self, "analysis_tab", None)):
            if tab is None:
                continue
            tab.filter_list.clear()
            self._tab_processing_steps[tab.tab_name] = []
            if hasattr(tab, "pipeline_status_label"):
                tab.pipeline_status_label.setText("Pipeline not applied")
                tab.pipeline_status_label.setStyleSheet("color: #888;")
            if hasattr(tab, "processing_time_label"):
                tab.processing_time_label.setText("Last processing time: N/A")
        self.processing_steps = []

        # --- 8. Refresh histogram, viewer, exports, file info
        self._draw_bars()
        self._init_lines()
        self._update_background_color()
        self.show_frame(0)

        # Enable interactions now that a real file is loaded
        self._update_interaction_state()

        # Default export radios back to raw (no processed data yet)
        self.animated_raw_radio.setChecked(True)
        self.data_raw_radio.setChecked(True)

        self._update_file_info()

    # ------------------------------------------------------------------
    # Add / remove / clear pipeline steps
    # ------------------------------------------------------------------

    def _on_add_pipeline_step(
        self, filter_list, status_label, tab_name="Processing"
    ):
        """Handle adding a new pipeline step to the given tab."""
        if not self._has_real_data():
            return
        available = self._get_available_filters()
        if not available:
            QMessageBox.information(
                self,
                "No Filters",
                "No processing filters are registered.",
            )
            return

        filter_name, ok = QInputDialog.getItem(
            self,
            "Add Filter",
            "Select filter to add:",
            available,
            0,
            False,
        )
        if not (ok and filter_name):
            return

        # Prompt for any non-default parameters (returns {} if none)
        params = self._prompt_filter_params(filter_name)
        if params is None:
            return  # user cancelled

        # Add to the tab's processing steps
        step_data = (filter_name, params)
        self._get_tab_steps(tab_name).append(step_data)
        if tab_name == "Processing":
            self.processing_steps = self._get_tab_steps(tab_name)

        # Add to list, showing params inline for clarity
        label = filter_name
        if params:
            arg_str = ", ".join(f"{k}={v}" for k, v in params.items())
            label = f"{filter_name}({arg_str})"
        item = QListWidgetItem(label)
        item.setData(Qt.UserRole, step_data)
        filter_list.addItem(item)

        self._update_pipeline_info(status_label, filter_list, tab_name)
        logger.info(f"Added filter: {filter_name} with {params}")

    def _on_remove_pipeline_step(
        self, filter_list, status_label, tab_name="Processing"
    ):
        """Handle removing a pipeline step from the given tab."""
        if not self._has_real_data():
            return
        current_row = filter_list.currentRow()
        if current_row < 0:
            QMessageBox.information(
                self,
                "No Selection",
                "Please select a filter to remove."
            )
            return

        filter_list.takeItem(current_row)
        steps = self._get_tab_steps(tab_name)
        if current_row < len(steps):
            removed = steps.pop(current_row)
            logger.info(f"Removed filter: {removed[0]}")

        self._update_pipeline_info(status_label, filter_list, tab_name)

        # Re-run remaining pipeline (or revert to raw if empty) on raw input
        tab = self._get_tab_for_name(tab_name)
        self._reapply_after_pipeline_change(tab)

    def _on_clear_pipeline(
        self, filter_list, status_label, tab_name="Processing"
    ):
        """Handle clearing all pipeline steps from the given tab."""
        if not self._has_real_data():
            return
        # Confirm with user
        reply = QMessageBox.question(
            self,
            "Clear Pipeline",
            "Remove all filters from the pipeline?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            filter_list.clear()
            self._tab_processing_steps[tab_name] = []
            if tab_name == "Processing":
                self.processing_steps = []
            self._update_pipeline_info(status_label, filter_list, tab_name)
            logger.info(f"Cleared all pipeline steps ({tab_name})")

            # Revert to raw view since no steps remain
            tab = self._get_tab_for_name(tab_name)
            self._reapply_after_pipeline_change(tab)

    # ------------------------------------------------------------------
    # Pipeline re-run / raw reset helpers
    # ------------------------------------------------------------------

    def _reset_stack_to_raw(self):
        """Restore `stack.data` from the preserved raw snapshot, if present."""
        raw = self.afm_stack.processed.get("raw")
        if raw is not None:
            self.afm_stack.data = raw.copy()
            return True
        logger.warning("No 'raw' snapshot available to reset stack.data")
        return False

    def _reapply_after_pipeline_change(self, tab):
        """
        Re-run the given tab's pipeline from raw after edits.

        If the tab has steps, re-applies them from the raw snapshot.  If the
        tab is empty, clears the processed view and reverts to raw.

        Parameters
        ----------
        tab : QWidget
            The pipeline tab whose list was just edited.

        Returns
        -------
        None
        """
        if tab is None:
            return

        steps = self._get_tab_steps(tab.tab_name)
        has_steps = bool(steps) or (
            hasattr(tab, "filter_list") and tab.filter_list.count() > 0
        )

        if has_steps:
            # Reset to raw so the new pipeline runs on fresh input, not on
            # whatever the previous pipeline left in stack.data.
            self._reset_stack_to_raw()
            self.apply_filters(tab)
            return

        # No steps left: revert to raw view
        self._reset_stack_to_raw()
        self._flat = None
        self._show_flat = False

        # Recompute raw z-range
        self._zmin_raw, self._zmax_raw = compute_zscale_range(
            self._frames, zmin=self.zmin, zmax=self.zmax
        )
        self._zperc_raw = float(
            np.percentile(self._frames, self._percentile_P)
        )

        # Sync spinboxes to raw range
        lo, hi = sorted((self._zmin_raw, self._zmax_raw))
        self.zmin_spin.blockSignals(True)
        self.zmax_spin.blockSignals(True)
        self.zmin_spin.setValue(lo)
        self.zmax_spin.setValue(hi)
        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(False)

        # Refresh histogram + viewer
        self._draw_bars()
        self._init_lines()
        self._move_lines()
        self._update_background_color()
        self.show_frame(self._idx)

        # Update pipeline status labels
        if hasattr(tab, "pipeline_status_label"):
            tab.pipeline_status_label.setText("Pipeline not applied")
            tab.pipeline_status_label.setStyleSheet("color: #888;")
        if hasattr(tab, "processing_time_label"):
            tab.processing_time_label.setText("Last processing time: N/A")

        self._update_export_options()
        self._update_file_info()
        logger.info("Pipeline cleared; reverted to raw view")

    def _get_cmap(self):
        try:
            return matplotlib.colormaps.get_cmap(self._cmap_name)
        except Exception:
            logger.warning(
                f"Invalid cmap '{self._cmap_name}', falling back to '{DEFAULT_CMAP}'"
            )
            self._cmap_name = DEFAULT_CMAP
            return matplotlib.colormaps.get_cmap(DEFAULT_CMAP)

    def apply_filters(self, tab=None):
        """
        Apply the selected processing pipeline to the AFM stack.

        Builds a ProcessingPipeline from the given tab's steps (or defaults),
        runs it, updates the flattened data (`self._flat`), recomputes display
        ranges, and refreshes the viewer.

        Parameters
        ----------
        tab : QWidget, optional
            The pipeline tab whose filter list should be applied.  If None,
            the "Processing" tab is used.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the processing pipeline fails.

        """
        if not self._has_real_data():
            QMessageBox.information(
                self,
                "No File",
                "Load a file before applying filters.",
            )
            return

        import time
        start_time = time.time()

        if tab is None:
            tab = getattr(self, "processing_tab", None)

        tab_name = getattr(tab, "tab_name", "Processing") if tab is not None else "Processing"

        # Read the current pipeline from the tab's list
        pipeline_steps = []
        if tab is not None and hasattr(tab, "filter_list"):
            filter_list = tab.filter_list
            for i in range(filter_list.count()):
                item = filter_list.item(i)
                step_data = item.data(Qt.UserRole)
                if step_data:
                    step_name, params = step_data
                    pipeline_steps.append((step_name, params))

        # If pipeline is empty, use that tab's steps or defaults
        if not pipeline_steps:
            pipeline_steps = self._get_tab_steps(tab_name) or default_steps_with_kwargs

        # Always start the pipeline from the raw snapshot, so repeated runs
        # are deterministic and independent of previous pipeline history.
        if "raw" in self.afm_stack.processed:
            self.afm_stack.data = self.afm_stack.processed["raw"].copy()

        # Execute pipeline
        pipeline = ProcessingPipeline(self.afm_stack)
        for name, params in pipeline_steps:
            pipeline.add_filter(name, **params)
        pipeline.run()

        # stash filtered frames
        self._flat = self.afm_stack.data

        # recompute display range for the new (filtered) data
        self._zmin_flat, self._zmax_flat = compute_zscale_range(
            self._flat,
            zmin=self.zmin,
            zmax=self.zmax,
        )
        self._zperc_flat = float(np.percentile(self._flat, self._percentile_P))
        # switch to showing flattened
        self._show_flat = True  # ← this ensures flattened view is active
        # Sync spin-boxes to new flat range
        self.zmin_spin.blockSignals(True)
        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(True)
        self.zmax_spin.blockSignals(False)
        # and for z scale
        if self._show_flat:
            lo, hi = sorted((self._zmin_flat, self._zmax_flat))
        else:
            lo, hi = sorted((self._zmin_raw, self._zmax_raw))
        self.zmin_spin.blockSignals(True)
        self.zmax_spin.blockSignals(True)

        self.zmin_spin.setValue(lo)
        self.zmax_spin.setValue(hi)

        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(False)

        # then refresh histogram & viewer
        self._draw_bars()
        self._init_lines()
        self._move_lines()
        self.show_frame(self._idx)

        self._update_export_options()
        # Select processed for both GIF and data after filtering
        self.animated_processed_radio.setChecked(True)
        self.data_processed_radio.setChecked(True)

        # Update file info
        self._update_file_info()

        # Update pipeline status on the applied tab
        elapsed = time.time() - start_time
        if tab is not None:
            if hasattr(tab, "pipeline_status_label"):
                tab.pipeline_status_label.setText("Pipeline applied successfully")
                tab.pipeline_status_label.setStyleSheet("color: #4CAF50;")
            if hasattr(tab, "processing_time_label"):
                tab.processing_time_label.setText(
                    f"Last processing time: {elapsed:.2f}s"
                )

    def toggle_play(self):
        """
        Start or stop automatic frame advancement.

        If playing, stops the QTimer; if paused, starts it at the current FPS.

        Returns
        -------
        None

        """
        if self._timer.isActive():
            self._timer.stop()
            self.controls.play_btn.setText("▶️ Play")
        else:
            fps = self.controls.fps_box.value()
            interval_ms = int(1000 / fps) if fps > 0 else 50
            self._timer.start(interval_ms)
            self.controls.play_btn.setText("⏸ Pause")

    def _next_frame(self):
        """
        Advance to the next frame and update the display.

        Called on each QTimer timeout when playing.

        Returns
        -------
        None
        """
        self._idx = (self._idx + 1) % len(self._frames)
        self.show_frame(self._idx)
        self.controls.slider.setValue(self._idx)

    def show_frame(self, idx: int):
        """
        Render a specific frame in the viewer.

        Parameters
        ----------
        idx : int
            Index of the frame to display (raw or processed, depending on state).

        Returns
        -------
        None

        Raises
        ------
        IndexError
            If `idx` is out of bounds.
        """
        logger.debug(f"[show_frame] Showing index {idx}")
        self._idx = idx
        arr = (
            self._flat if (self._show_flat and self._flat is not None) else self._frames
        )[idx]
        rgb = self._colormap_and_normalize(arr)

        # Read timestamp
        timestamp = self.afm_stack.time_for_frame(idx)
        pixel_size_nm = self.afm_stack.scaling_for_frame(idx)

        if not isinstance(pixel_size_nm, (float, int)) or pixel_size_nm <= 0:
            pixel_size_nm = 1.0  # fallback or disable scale bar

        # Draw with annotations
        try:
            self.viewer.set_annotations(
                timestamp=timestamp,
                draw_ts=self.show_timestamp_box.isChecked(),
                draw_scale=self.show_scale_bar_box.isChecked(),
                draw_raw_label=not self._show_flat,
                pixel_size_nm=pixel_size_nm,
                scale_bar_nm=self.scale_bar_nm,
            )
        except Exception as e:
            logger.error(f"[MainWindow] Failed to set annotations: {e}")

        self.viewer.display_frame(rgb)

    def _colormap_and_normalize(self, arr):
        """
        Map a 2D array to an RGB uint8 image via z-scaling and colormap.

        Parameters
        ----------
        arr : (H, W) array
            Height map to render.

        Returns
        -------
        rgb : (H, W, 3) uint8 array
            Rendered RGB image.
        """
        if self._show_flat and self._flat is not None:
            zmin, zmax = self._zmin_flat, self._zmax_flat
        else:
            zmin, zmax = self._zmin_raw, self._zmax_raw

        if zmin == zmax:
            norm8 = np.zeros_like(arr, dtype=np.uint8)
        else:
            clipped = np.clip(arr, zmin, zmax)
            norm8 = ((clipped - zmin) / (zmax - zmin) * 255).astype(np.uint8)

        cmap = self._get_cmap()

        rgba = cmap(norm8 / 255.0)
        return (rgba[..., :3] * 255).astype(np.uint8)

    def _on_cmap_changed(self, name: str):
        if name not in matplotlib.colormaps:
            logger.warning(f"Colormap '{name}' not registered")
            return

        self._cmap_name = name
        self._update_background_color()
        self.show_frame(self._idx)

        # Rebuild histogram with new colormap
        self._draw_bars()
        # and redraw lines on top
        self._init_lines()

    def keyPressEvent(self, ev):
        """
        Handle key press events for shortcuts.

        Parameters
        ----------
        ev : QKeyEvent
            The key event to handle.

        Returns
        -------
        None

        Raises
        ------
        None

        Notes
        -----
        Key mapping:
        Space → toggle play/pause
        F → apply filters
        R → toggle raw/processed view
        G → export GIF
        E → export data in checked formats
        """
        k = ev.key()
        if k == Qt.Key_Space:
            self.toggle_play()
        elif k == Qt.Key_F:
            self.apply_filters(self.processing_tab)
        elif k == Qt.Key_R:
            self.toggle_processed()
        elif k == Qt.Key_G:
            self._export_gif()
        elif k == Qt.Key_E:
            self._export_checked()
        else:
            super().keyPressEvent(ev)

    def toggle_processed(self):
        """
        Flip between raw and processed (flattened) data views.

        If no processed data exists yet, does nothing.

        Returns
        -------
        None
        """
        # If we've never applied filters, nothing to toggle
        if self._flat is None:
            return

        # flip a flag
        self._show_flat = not getattr(self, "_show_flat", False)
        # choose which z-range to use
        zmin, zmax = (
            (self._zmin_flat, self._zmax_flat)
            if self._show_flat
            else (self._zmin_raw, self._zmax_raw)
        )
        # update spinboxes (block signals to avoid recursive updates)
        if self._show_flat:
            lo, hi = self._zmin_flat, self._zmax_flat
        else:
            lo, hi = self._zmin_raw, self._zmax_raw

        lo, hi = sorted((zmin, zmax))
        self.zmin_spin.blockSignals(True)
        self.zmax_spin.blockSignals(True)

        self._set_spinbox_value(self.zmin_spin, lo)
        self._set_spinbox_value(self.zmax_spin, hi)

        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(False)
        # rebuild histogram for the newly-selected data
        self._draw_bars()
        self._init_lines()
        # then update viewer
        self._update_background_color()
        self.show_frame(self._idx)

        # Update file info
        self._update_file_info()

    def _set_spinbox_value(self, spinbox, value):
        """
        Safely set a QDoubleSpinBox's value without emitting signals.

        Parameters
        ----------
        spinbox : QDoubleSpinBox
            The widget to update.
        value : float
            New value to set.

        Returns
        -------
        None
        """

        spinbox.blockSignals(True)
        spinbox.setValue(value)
        spinbox.clearFocus()  # force repaint
        spinbox.repaint()  # in case it didn't
        spinbox.blockSignals(False)

    def _update_background_color(self):
        """
        Update the viewer background color based on current z-percentile.

        Chooses raw vs. flat background depending on `self._show_flat`.
        """
        if self._show_flat and self._flat is not None:
            z_bg = self._zperc_flat
            zmin, zmax = self._zmin_flat, self._zmax_flat
        else:
            z_bg = self._zperc_raw
            zmin, zmax = self._zmin_raw, self._zmax_raw

        rgb = z_to_rgb(z_bg, zmin, zmax, cmap_name=self._cmap_name)
        self.viewer.set_background_color(rgb)

    def _update_timer_interval(self, fps: int):
        """
        Change the playback timer interval when FPS is adjusted.

        Parameters
        ----------
        fps : int
            New frames-per-second rate.
        """
        if self._timer.isActive():
            interval_ms = int(1000 / fps) if fps > 0 else 50
            self._timer.start(interval_ms)

    def _export_gif(self):
        """
        Export the current stack view as an animated GIF.

        Honors the "Raw vs Processed" radio button and writes to
        `self.output_dir`/"output" with filename "gui_export.gif".

        Returns
        -------
        None

        Raises
        ------
        Exception
            If GIF export fails.
        """
        if not self._has_real_data():
            QMessageBox.information(
                self, "No File", "Load a file before exporting."
            )
            return

        from playnano.io.gif_export import export_gif

        raw = self.animated_raw_radio.isChecked()
        save_dir = prepare_output_directory(self.output_dir, "output")

        # Check for presence of raw data if user requests it
        if raw and "raw" not in self.afm_stack.processed:
            logger.debug("Data is unprocessed, exporting the unprocessed data.")
            raw = False

        # Grab exactly what the viewer is using right now:
        if raw:
            zmin, zmax = self._zmin_raw, self._zmax_raw
        else:
            zmin, zmax = self._zmin_flat, self._zmax_flat

        try:
            export_gif(
                self.afm_stack,
                True,
                save_dir,
                output_name=self.output_name,
                scale_bar_nm=self.scale_bar_nm,
                raw=raw,
                zmin=zmin,
                zmax=zmax,
                draw_ts=self.show_timestamp_box.isChecked(),
                draw_scale=self.show_scale_bar_box.isChecked(),
                cmap_name=self._cmap_name,
                fps=self.controls.fps_box.value(),
            )
            logger.info("Exported GIF.")
        except Exception as e:
            logger.error(f"GIF export failed: {e}")

    def _export_animated(self):
        """
        Export animated versions of the AFM stack in the selected formats.

            Honors the "Raw vs Processed" radio button and writes to
        `self.output_dir`/"output" with filename "gui_export.gif".

        Returns
        -------
        None

        Raises
        ------
        Exception
            If GIF export fails.
        """
        if not self._has_real_data():
            QMessageBox.information(
                self, "No File", "Load a file before exporting."
            )
            return

        from playnano.io import video_export
        from playnano.io.gif_export import export_gif
        from playnano.io.image_sequence_export import (  # if you have this
            export_image_sequence,
        )

        save_dir = prepare_output_directory(self.output_dir, "output")

        # Determine raw vs processed once
        raw = self.animated_raw_radio.isChecked()

        if raw and "raw" not in self.afm_stack.processed:
            logger.info(
                "Raw requested but not available — exporting processed instead."
            )
            raw = False

        if raw:
            zmin, zmax = self._zmin_raw, self._zmax_raw
        else:
            zmin, zmax = self._zmin_flat, self._zmax_flat

        exported_any = False

        # ---- GIF ----
        if self.export_gif_cb.isChecked():
            logger.info("Exporting GIF...")
            export_gif(
                self.afm_stack,
                True,
                save_dir,
                output_name=self.output_name,
                raw=raw,
                fps=self.controls.fps_box.value(),
                zmin=zmin,
                zmax=zmax,
                scale_bar_nm=self.scale_bar_nm,
                draw_ts=self.show_timestamp_box.isChecked(),
                draw_scale=self.show_scale_bar_box.isChecked(),
                cmap_name=self._cmap_name,
            )
            exported_any = True

        # ---- MP4 / AVI (same exporter) ----
        for fmt, cb in [
            ("mp4", self.export_mp4_cb),
            ("avi", self.export_avi_cb),
        ]:
            if cb.isChecked():
                logger.info(f"Exporting {fmt.upper()}...")
                video_export.export_video(
                    self.afm_stack,
                    True,
                    output_folder=save_dir,
                    output_name=self.output_name,
                    fmt=fmt,
                    raw=raw,
                    zmin=zmin,
                    zmax=zmax,
                    fps=self.controls.fps_box.value(),
                    scale_bar_nm=self.scale_bar_nm,
                    draw_ts=self.show_timestamp_box.isChecked(),
                    draw_scale=self.show_scale_bar_box.isChecked(),
                    cmap_name=self._cmap_name,
                )
                exported_any = True

        # ---- PNG folder ----
        if self.export_png_folder_cb.isChecked():
            logger.info("Exporting PNG image sequence...")
            export_image_sequence(
                self.afm_stack,
                True,
                output_folder=save_dir,
                output_name=self.output_name,
                raw=raw,
                zmin=zmin,
                zmax=zmax,
                scale_bar_nm=self.scale_bar_nm,
                draw_ts=self.show_timestamp_box.isChecked(),
                draw_scale=self.show_scale_bar_box.isChecked(),
                cmap_name=self._cmap_name,
            )
            exported_any = True

        if not exported_any:
            logger.warning("No animation formats selected — nothing exported.")

    def _export_checked(self):
        """
        Export the AFM stack in the formats selected (NPZ, OME-TIFF, HDF5).

        Uses the "Export Raw" / "Export Processed" radio buttons to decide
        which data to write.
        """
        if not self._has_real_data():
            QMessageBox.information(
                self, "No File", "Load a file before exporting."
            )
            return

        from playnano.io.export_data import export_bundles

        formats = []
        if self.export_npz_cb.isChecked():
            formats.append("npz")
        if self.export_ome_tiff_cb.isChecked():
            formats.append("tif")
        if self.export_h5_cb.isChecked():
            formats.append("h5")

        if not formats:
            logger.info("No export formats selected.")
            return

        raw = self.data_raw_radio.isChecked()

        # Check for presence of raw data if user requests it
        if raw and "raw" not in self.afm_stack.processed:
            logger.debug("Data is unprocessed, exporting the unprocessed data.")
            raw = False

        save_dir = prepare_output_directory(self.output_dir, "output")
        try:
            export_bundles(
                self.afm_stack,
                save_dir,
                self.output_name,
                formats,
                raw=raw,
            )
            logger.info(f"Exported: {', '.join(formats)}")
        except Exception as e:
            logger.error(f"Export failed: {e}")

    def _update_export_options(self):
        """
        Enable/disable export-format controls based on processing state.

        Disables processed-data options if no filters have been applied yet,
        and disables everything if no real file is loaded.
        """
        has_real = self._has_real_data()
        has_filtered = (
            has_real
            and "raw" in self.afm_stack.processed
            and any(k != "raw" for k in self.afm_stack.processed)
        )

        # For animated export
        self.animated_processed_radio.setEnabled(has_filtered)
        if not has_filtered:
            self.animated_raw_radio.setChecked(True)

        # For data export
        self.data_processed_radio.setEnabled(has_filtered)
        if not has_filtered:
            self.data_raw_radio.setChecked(True)

    def _draw_bars(self):
        """Draw only the main histogram bars (with outlier clipping)."""
        ax = self.hist_ax
        ax.clear()
        ax.set_facecolor("#252525")

        # pick raw vs. flat
        data = (
            self._flat if (self._show_flat and self._flat is not None) else self._frames
        )
        vals = np.nan_to_num(data).ravel()

        # clip to 1-99th percentiles (+ small buffer)
        p_low, p_high = np.percentile(vals, [1, 99])
        hist_min = p_low - abs(p_low) / 3
        hist_max = p_high + abs(p_high) / 3

        counts, edges = np.histogram(vals, bins=250, range=(hist_min, hist_max))
        centers = (edges[:-1] + edges[1:]) / 2

        # draw bars & style
        # Choose the same z-range as the viewer
        if self._show_flat and self._flat is not None:
            zmin, zmax = self._zmin_flat, self._zmax_flat
        else:
            zmin, zmax = self._zmin_raw, self._zmax_raw

        norm = colors.Normalize(vmin=zmin, vmax=zmax)
        cmap = self._get_cmap()

        bar_colors = cmap(norm(centers))

        self._hist_centers = centers
        self._hist_bars = ax.bar(
            centers,
            counts,
            width=edges[1] - edges[0],
            color=bar_colors,
            edgecolor="none",
        )
        ax.set_xlim(hist_min, hist_max)
        ax.set_ylim(0, counts.max() * 1.1)
        ax.set_facecolor("#252525")
        ax.grid(True, color="#444", linestyle="--", linewidth=0.5)
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", colors="#888", labelsize=8)
        ax.spines["bottom"].set_color("#555")
        self.hist_fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.18)
        self.hist_canvas.draw_idle()

    def _update_histogram_colors(self):
        """Update bar colors based on current zmin/zmax without clearing axes."""
        if not hasattr(self, "_hist_bars"):
            return

        if self._show_flat and self._flat is not None:
            zmin, zmax = self._zmin_flat, self._zmax_flat
        else:
            zmin, zmax = self._zmin_raw, self._zmax_raw

        norm = colors.Normalize(vmin=zmin, vmax=zmax)
        cmap = self._get_cmap()

        new_colors = cmap(norm(self._hist_centers))

        for bar, color in zip(self._hist_bars, new_colors, strict=False):
            bar.set_color(color)

        self.hist_canvas.draw_idle()

    def _init_lines(self):
        """Add two vertical red lines & shaded spans at the current zmin/zmax."""
        ax = self.hist_ax
        xmin, xmax = ax.get_xlim()

        zmin = self._zmin_flat if self._show_flat else self._zmin_raw
        zmax = self._zmax_flat if self._show_flat else self._zmax_raw

        # lines
        self.line_min = ax.axvline(zmin, color="#ff0000", linewidth=2, picker=5)
        self.line_max = ax.axvline(zmax, color="#3700ff", linewidth=2, picker=5)

        # spans
        self.span_left = ax.axvspan(
            xmin, zmin, facecolor="#209ba5", alpha=0.2, linewidth=0
        )
        self.span_right = ax.axvspan(
            zmax, xmax, facecolor="#209ba5", alpha=0.2, linewidth=0
        )

        self.hist_canvas.draw_idle()

    def _move_lines(self):
        """Reposition the red lines & update their shaded spans—no clearing axes."""
        ax = self.hist_ax
        xmin, xmax = ax.get_xlim()
        zmin = self._zmin_flat if self._show_flat else self._zmin_raw
        zmax = self._zmax_flat if self._show_flat else self._zmax_raw

        # move lines
        self.line_min.set_xdata([zmin, zmin])
        self.line_max.set_xdata([zmax, zmax])

        # refresh spans
        self.span_left.remove()
        self.span_right.remove()
        self.span_left = ax.axvspan(
            xmin, zmin, facecolor="#209ba5", alpha=0.2, linewidth=0
        )
        self.span_right = ax.axvspan(
            zmax, xmax, facecolor="#209ba5", alpha=0.2, linewidth=0
        )
        # Update bar colors to reflect new zmin/zmax
        self._update_histogram_colors()

        self.hist_canvas.draw_idle()

    def _connect_hist_events(self):
        """Wire up picking and dragging of the histogram lines."""
        self._dragging = None
        self.hist_canvas.mpl_connect("pick_event", self._on_pick)
        self.hist_canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.hist_canvas.mpl_connect("button_release_event", self._on_release)

    def _on_pick(self, event):
        """
        Start dragging if a line is picked.

        Parameters
        ----------
        event : MatplotlibEvent
            The event object.

        Returns
        -------
        None
        """
        if event.artist in (self.line_min, self.line_max):
            self._dragging = event.artist

    def _on_motion(self, event):
        """
        While dragging, move line, update spinbox, and refresh viewer.

        Parameters
        ----------
        event : MatplotlibEvent
            The event object.

        Returns
        -------
        None
        """
        if self._dragging and event.xdata is not None:
            x = float(event.xdata)
            # Clamp within data range
            x = max(self.zmin_spin.minimum(), min(self.zmax_spin.maximum(), x))

            # Update the line
            self._dragging.set_xdata([x, x])
            self.hist_canvas.draw_idle()

            # Update the corresponding zmin/zmax and spinbox
            if self._dragging is self.line_min:
                if self._show_flat and self._flat is not None:
                    self._zmin_flat = x
                else:
                    self._zmin_raw = x
                self.zmin_spin.blockSignals(True)
                self.zmin_spin.setValue(x)
                self.zmin_spin.blockSignals(False)
            else:
                if self._show_flat and self._flat is not None:
                    self._zmax_flat = x
                else:
                    self._zmax_raw = x
                self.zmax_spin.blockSignals(True)
                self.zmax_spin.setValue(x)
                self.zmax_spin.blockSignals(False)

            # rebuild histogram (so shading and lines update)
            self._move_lines()

            # Update bar colors to reflect new zmin/zmax
            self._update_histogram_colors()

            self._update_background_color()
            self.show_frame(self._idx)

    def _on_release(self, event):
        """Stop dragging when mouse release."""
        self._dragging = None

    def _on_spinbox_changed(self, which: str, val: float) -> None:
        """
        Handle changes from the zmin/zmax spinboxes: update histogram lines and viewer.

        Parameters
        ----------
        which : str
            Either 'min' or 'max', indicating which spinbox changed.
        val : float
            The new value from the spinbox.

        Returns
        -------
        None
        """
        val = float(val)
        if which == "min":
            if self._show_flat and self._flat is not None:
                self._zmin_flat = val
            else:
                self._zmin_raw = val
            self.line_min.set_xdata([val, val])
        else:
            if self._show_flat and self._flat is not None:
                self._zmax_flat = val
            else:
                self._zmax_raw = val
            self.line_max.set_xdata([val, val])

        # rebuild histogram (so shading and lines update)
        self._move_lines()
        self._update_background_color()
        self.show_frame(self._idx)

    def _on_auto(self) -> None:
        """
        Reset the z-scale to automatic (1st/99th percentile) and refresh the display.

        This method:
        - Determines whether to use raw data or processed ("flat") data.
        - Recomputes the zmin and zmax using :func:`compute_zscale_range` with "auto".
        - Updates the zmin/zmax spinboxes without emitting value-changed signals.
        - Redraws the histogram bars and vertical lines.
        - Updates the viewer background color.
        - Redisplays the current frame.

        Returns
        -------
        None
        """
        # recompute auto-ranges for raw or flat
        arr = (
            self._flat if (self._show_flat and self._flat is not None) else self._frames
        )
        # use compute_zscale_range utility
        zmin, zmax = compute_zscale_range(arr, zmin="auto", zmax="auto")
        # store
        if self._show_flat:
            self._zmin_flat, self._zmax_flat = zmin, zmax
        else:
            self._zmin_raw, self._zmax_raw = zmin, zmax

        # Update widgets
        # Sync spin-boxes
        lo, hi = sorted((self._zmin_flat, self._zmax_flat))
        self.zmin_spin.blockSignals(True)
        self.zmax_spin.blockSignals(True)

        self.zmin_spin.setValue(lo)
        self.zmax_spin.setValue(hi)

        self.zmin_spin.blockSignals(False)
        self.zmax_spin.blockSignals(False)

        # Rebuild histogram for the newly-selected data
        self._draw_bars()
        self._init_lines()
        # then update viewer
        self._update_background_color()
        self.show_frame(self._idx)


def z_to_rgb(z_value, zmin, zmax, cmap_name=DEFAULT_CMAP):
    """
    Map a single height value to an RGB triple via a matplotlib colormap.

    Parameters
    ----------
    z_value : float
        Height value to map.
    zmin, zmax : float
        Data range for normalization.  If zmax == zmin, returns black.
    cmap_name : str, default=DEFAULT_CMAP
        Name of the matplotlib colormap to use.

    Returns
    -------
    rgb : tuple of int
        (R, G, B) values in [0, 255].
    """
    span = zmax - zmin
    if span <= 0:
        return (0, 0, 0)
    normed = np.clip((z_value - zmin) / span, 0, 1)
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgba = cmap(normed)
    return tuple(int(255 * c) for c in rgba[:3])