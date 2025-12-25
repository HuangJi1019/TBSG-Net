#!/bin/bash

# 设置工作目录
workdir=/data/Ji_code/UniMD
cd ${workdir}

# 激活 Python 虚拟环境
# source /home/40448930@eeecs.qub.ac.uk/miniconda3/envs/UniMD/bin/activate UniMD/

# 启动 debugpy
python -m debugpy --listen 2222 --wait-for-client /home/40448930@eeecs.qub.ac.uk/miniconda3/envs/UniMD/bin/python eval.py --config configs/charades/charades_i3d_convnext_bs2_70e_stop20e.yaml --ckpt checkpoint/individual/charades/charadesSTA_individual.pth.tar --data_type "mr"