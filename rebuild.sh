#!/bin/bash

conda deactivate

conda remove -n playnano --all

conda create -n playnano python=3.11

conda activate playnano 


pip install -e /users/phyaha/playNano/.
