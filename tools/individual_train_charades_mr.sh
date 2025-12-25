workdir=../
cd ${workdir}
echo "workdir"
echo $(pwd)
echo "python3:"
echo $(which python)

config=/data/Ji_code/UniMD/configs/charades/charades_i3dsgClip_bs4_40e_stop35e_warm15_test_sgweight_gnnts_weight_0110.yaml
output=mr

CUDA_VISIBLE_DEVICES=2 python3 train_random.py \
--config ${config} \
-p 50 \
--output ${output}  \
--data_type "mr"
#--skip-val-epoch 5