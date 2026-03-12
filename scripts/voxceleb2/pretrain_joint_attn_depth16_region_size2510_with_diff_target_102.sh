# Set the path to save checkpoints
server=105
attn="joint"
batch_size=48
lr=3e-4
mask_ratio=0.9
input_size=224
model="pretrain_videomae_base_patch16_224"
model_dir="videomae_pretrain_base_dim512_${attn}_attn_depth16_region_size2510_patch16_224_frame_16x4_ratio_0.9_e100_with_diff_target"
OUTPUT_DIR="./saved/model/pretraining/voxceleb2/${model}_server${server}"
if [ ! -d "$OUTPUT_DIR" ]; then
mkdir -p $OUTPUT_DIR
fi
# Set the path to pre-training dataset.
DATA_PATH='./saved/data/voxceleb2/info_clean.csv'
# batch_size can be adjusted according to number of GPUs
# this script is for 4 GPUs (1 nodes x 4 GPUs)
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        --master_port 17320 \
        run_mae_pretraining.py \
        --data_path ${DATA_PATH} \
        --mask_type ${mask_type} \
        --mask_ratio ${mask_ratio} \
        --input_size ${input_size} \
        --model ${model} \
        --encoder_depth 16 \
        --decoder_depth 4 \
        --batch_size ${batch_size} \
        --num_frames 16 \
        --sampling_rate 4 \
        --opt adamw \
        --opt_betas 0.9 0.95 \
        --warmup_epochs 5 \
        --save_ckpt_freq 10 \
        --epochs 100 \
        --log_dir ${OUTPUT_DIR} \
        --output_dir ${OUTPUT_DIR} \
        --lr 3e-4 \
        --num_workers 24 \
        --attn_type ${attn} \
        --dual_pipeline \
        --mask_type_1 qem \
        --mask_type_2 tube \
#        >${OUTPUT_DIR}/nohup.out 2>&1 &
