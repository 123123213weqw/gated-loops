#!/bin/bash
# Two parallel lines on the free L40 GPUs.
#
# 1) math with thinking ON (the previous run had it disabled, which removes the
#    very thing the loop is supposed to help with). orca-math train, GSM8K eval.
# 2) shared vs unshared loop at 135M: identical compute, but the unshared
#    variant has distinct parameters per pass. Isolates weight sharing, which is
#    the mechanism every looped model depends on.
P=python3
cd /data/wangyue/code/loopgate || exit 1
M=/data/wangyue/runs/math
R=/data/wangyue/runs/retrofit7
mkdir -p "$M" "$R"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COMMON_M="--bs 4 --limit 200 --max_new_tokens 512 --train_file /data/wangyue/datasets/math/orca.parquet --out_dir $M"

CUDA_VISIBLE_DEVICES=7 $P -u gsm8k.py --variant dense --steps 1000 --max_len 896 \
  --eval_depths 1 --tag m_dense_think $COMMON_M > "$M/dense.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 $P -u gsm8k.py --variant loop --steps 737 --max_len 896 \
  --eval_depths 2 --tag m_loop_think $COMMON_M > "$M/loop.log" 2>&1 &

D="--model /data/wangyue/models/SmolLM-135M \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $R \
   --optim adamw --amp --grad_ckpt --accum 4 --lr 1e-4 --bs 2 --block 512 \
   --eval_blocks 64 --eval_depths 3 --eval_every 1000 \
   --loop_start 11 --loop_end 21 --loops 2 --steps 3000"
CUDA_VISIBLE_DEVICES=0 $P -u retrofit2.py --tag shared_135m --variant mid_fixed \
  $D > "$R/shared_135m.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $P -u retrofit2.py --tag unshared_135m --variant mid_fixed \
  --unshare $D > "$R/unshared_135m.log" 2>&1 &

wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$R/queue.status"
