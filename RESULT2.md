# MMLU Pro Debug (Validation)

## Qwen3.5-9B

### CyclicReflex (80.0, 1534.9)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_dev.py --model_choice qwen35_9b --datasets mmlu_pro --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### Direct (82.9, 1514.1)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_dev.py --model_choice qwen35_9b --datasets mmlu_pro --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

benchmark选取：

MATH500，AIME2026，GPQA-Diamond，MMLU-Pro

模型选取：

Qwen3.5-9B

Qwen3.5-27B

Qwen3.5-35B-A3B

GLM-4.7-Flash

