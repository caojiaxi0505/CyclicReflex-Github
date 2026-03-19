#!/bin/bash
# BSS Grid Search - GPU 0 (60 experiments)
# 1.5B 全部 5 datasets x 12 grids = 60 组

export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"

AMPLITUDES=(1.5 3.0 5.0)
TARGET_SPANS=(150 300 500 800)
# min_span = target_span * 0.3
MIN_SPANS_150=45
MIN_SPANS_300=90
MIN_SPANS_500=150
MIN_SPANS_800=240

MODEL="qwen1.5b"
DATASETS=("math500" "aime2024" "aime2025" "aime2026" "amc2023")
GPU=0

get_min_span() {
    case $1 in
        150) echo 45 ;;
        300) echo 90 ;;
        500) echo 150 ;;
        800) echo 240 ;;
    esac
}

for amp in "${AMPLITUDES[@]}"; do
    for ts in "${TARGET_SPANS[@]}"; do
        ms=$(get_min_span $ts)
        for ds in "${DATASETS[@]}"; do
            echo "=========================================="
            echo "[GPU${GPU}] model=${MODEL} ds=${ds} amp=${amp} ts=${ts} ms=${ms}"
            echo "=========================================="
            CUDA_VISIBLE_DEVICES=${GPU} python3 evaluate_bss.py \
                --model_choice ${MODEL} \
                --datasets ${ds} \
                --max_new_tokens 8192 \
                --logits_processor_type bss \
                --mode CoT_withThinking \
                --bss_amplitude ${amp} \
                --bss_target_span ${ts} \
                --bss_min_span ${ms} \
                --wandb_project bss_grid
        done
    done
done

echo "GPU0 ALL DONE"
