#!/bin/bash
# Inference with a fixed group of statistics.
# The ECDFs exclude the images that pipeline.py used for selection (--selection split, the
# default, recomputes the same split from the image paths). For keys selected by a v1 run on
# all reference images, add "--selection reuse --num_candidates <M>" (the certificate then
# pays a union bound over the M candidates), or --legacy for the exact v1 behaviour.

# Base directory for logs
LOGS_BASE_DIR="logs"

# Generate timestamped logs directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOGS_DIR="$LOGS_BASE_DIR/run_$TIMESTAMP"
mkdir -p "$LOGS_DIR"

# Execute inference with hardcoded arguments
python inference.py \
    --ensemble_test "manual-stouffer" \
    --batch_size 16 \
    --output_dir "$LOGS_DIR" \
    --num_data_workers 3 \
    --max_workers 3 \
    --experiment_id "plots" \
    --gpu "0" \
    --independent_keys \
        PatchProcessing_statistic=RIGID.DINO.05_patch_size=512_seed=38 \
        PatchProcessing_statistic=RIGID.CLIPOPENAI.05_patch_size=512_seed=38 \
    --patch_divisors 0 \
    --cdf_bins 400 \
    --dataset_type ALL \
    --seed 38 \
    --sample_size 512 \
    --threshold 0.9 \
    --pkls_dir pkls/AIStats/new_stats \
    --run_id inference_plot_run_$TIMESTAMP \
    --inference_aug none \
    --use_mlflow 0
