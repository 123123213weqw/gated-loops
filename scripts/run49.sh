#!/bin/bash
# A full-strength front loop at equal steps, with the better optimizer.
#
# Every loop in the continued-pretraining runs so far sat behind a gate that
# started at zero, and the model kept it at about 0.015: taking the second
# pass out of a trained checkpoint moves the loss by 0.0002. Those runs also
# gave the loop 12% fewer steps. This is the comparison for someone who does
# not mind the extra training compute: the block 2:6 run twice at full
# strength from the first step, same 13,950 steps, same cosine schedule, same
# rate and seed as the Adafactor control (2.2860 on seed 1, 2.2861 on seed 0),
# which is the best dense model of section 16. The cost is paid at step 0, the
# duplication of the block before training; the question is whether the model
# comes back below the control.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/rep4090
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8

run() {
  gpu=$1; s=$2
  tag=p5_2_6_s$s
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adafactor --lr 1e-5 --amp --grad_ckpt --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --steps 13950 --export_at 13950 --seed $s \
      --variant mid_fixed --loop_start 2 --loop_end 6 --loops 2 > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue49.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue49.status"
run 0 0 &
run 1 1 &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue49.status"
