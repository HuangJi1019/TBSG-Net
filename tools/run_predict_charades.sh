workdir=../
cd ${workdir}
echo "workdir"
echo $(pwd)
echo "python3:"
echo $(which python)

config=configs/charades/charades_i3d_convnext_bs2_70e_stop20e.yaml
ckpt=checkpoint/individual/charades/charadesSTA_individual.pth.tar

CUDA_VISIBLE_DEVICES=0 python3 eval.py --config ${config} \
  --ckpt ${ckpt} \
  --data_type "mr" # tad, mr, all