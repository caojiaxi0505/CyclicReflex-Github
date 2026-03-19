#!/bin/bash
# BSS Grid Search - Qwen3.5-9B - GPU 0 (30 experiments)
# amp ∈ {1.5, 3.0, 5.0} × ts ∈ {150, 300, 500, 800} 的前半部分
# GPU0: amp=1.5 全部 (4×5=20) + amp=3.0 ts∈{150,300} (2×5=10) = 30 组

export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"

MODEL="qwen35_9b"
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

# amp=1.5, ts=150/300/500/800
for ts in 150 300 500 800; do
    ms=$(get_min_span $ts)
    for ds in "${DATASETS[@]}"; do
        echo "=========================================="
        echo "[GPU${GPU}] model=${MODEL} ds=${ds} amp=1.5 ts=${ts} ms=${ms}"
        echo "=========================================="
        CUDA_VISIBLE_DEVICES=${GPU} python3 evaluate_vllm.py \
            --model_choice ${MODEL} \
            --datasets ${ds} \
            --max_new_tokens 8192 \
            --logits_processor_type bss \
            --mode CoT_withThinking \
            --bss_amplitude 1.5 \
            --bss_target_span ${ts} \
            --bss_min_span ${ms} \
            --wandb_project bss_grid_qwen35
    done
done

# amp=3.0, ts=150/300
for ts in 150 300; do
    ms=$(get_min_span $ts)
    for ds in "${DATASETS[@]}"; do
        echo "=========================================="
        echo "[GPU${GPU}] model=${MODEL} ds=${ds} amp=3.0 ts=${ts} ms=${ms}"
        echo "=========================================="
        CUDA_VISIBLE_DEVICES=${GPU} python3 evaluate_vllm.py \
            --model_choice ${MODEL} \
            --datasets ${ds} \
            --max_new_tokens 8192 \
            --logits_processor_type bss \
            --mode CoT_withThinking \
            --bss_amplitude 3.0 \
            --bss_target_span ${ts} \
            --bss_min_span ${ms} \
            --wandb_project bss_grid_qwen35
    done
done

echo "GPU0 Qwen3.5-9B BSS Grid Search ALL DONE"
