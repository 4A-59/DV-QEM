server=200
pretrain_dataset='voxceleb2'
pretrain_server=103
finetune_dataset='dfew'
num_labels=7
ckpts=(99)
input_size=224
sr=4
model="vit_base_patch16_224"
model_dir="pretrain_videomae_base_patch16_224_server${pretrain_server}"

splits=(1 2 3 4 5) # you can change it to other folds, e.g., (2,3,4,5)
lr=1e-3
epochs=100
for ckpt in "${ckpts[@]}";
do
  for split in "${splits[@]}";
  do

    OUTPUT_DIR="./saved/model/finetuning/${finetune_dataset}/${pretrain_dataset}_${model_dir}/checkpoint-${ckpt}/eval_split0${split}_lr_${lr}_epoch_${epochs}_size${input_size}_sr${sr}_server${server}"
    if [ ! -d "$OUTPUT_DIR" ]; then
      mkdir -p $OUTPUT_DIR
    fi
    # path to split files (train.csv/val.csv/test.csv)
    DATA_PATH="./saved/data/${finetune_dataset}/org/split0${split}"
    # path to pre-trained model
    MODEL_PATH="./saved/model/pretraining/${pretrain_dataset}/${model_dir}/checkpoint-${ckpt}.pth"

    # batch_size can be adjusted according to number of GPUs
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        --master_port 15356 \
        run_class_finetuning.py \
        --model ${model} \
        --depth 16 \
        --data_set ${finetune_dataset^^} \
        --nb_classes ${num_labels} \
        --data_path ${DATA_PATH} \
        --finetune ${MODEL_PATH} \
        --log_dir ${OUTPUT_DIR} \
        --output_dir ${OUTPUT_DIR} \
        --batch_size 32 \
        --num_sample 1 \
        --input_size ${input_size} \
        --short_side_size ${input_size} \
        --save_ckpt_freq 1000 \
        --num_frames 16 \
        --sampling_rate ${sr} \
        --opt adamw \
        --lr ${lr} \
        --opt_betas 0.9 0.999 \
        --weight_decay 0.05 \
        --epochs ${epochs} \
        --dist_eval \
        --test_num_segment 2 \
        --test_num_crop 2 \
        --attn_type joint \
        --num_workers 16 \
        >${OUTPUT_DIR}/nohup.out 2>&1

  done
done
echo "Done!"

