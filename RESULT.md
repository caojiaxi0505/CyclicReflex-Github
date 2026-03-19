# Qwen3.5-9B BSS Grid Search 结果汇总 (Best BSS vs Direct vs CyclicReflex)

Grid: amplitude ∈ {1.5, 3.0, 5.0} × target_span ∈ {150, 300, 500, 800}, 共 60 组实验

## Qwen3.5-9B

| Dataset  | Direct (Acc%, Len) | CyclicReflex (Acc%, Len) | Best BSS (Acc%, Len) | BSS 参数 (amp, ts, ms) |
|----------|--------------------|--------------------------|-----------------------|------------------------|
| MATH500  | 83.2, 1052.7       | 84.0, 1063.5             | **85.2**, 349.0       | 5.0, 150, 45           |
| AIME2024 | 40.0, 2839.9       | 40.0, 2841.8             | **66.7**, 2041.3      | 5.0, 150, 45           |
| AIME2025 | 26.7, 2935.5       | 30.0, 2963.9             | **33.3**, 2220.4      | 5.0, 150, 45           |
| AIME2026 | 26.7, 2935.5       | 16.7, 3087.2             | **33.3**, 2273.0      | 1.5, 150, 45           |
| AMC2023  | 70.0, 1524.7       | 62.5, 1585.5             | **80.0**, 701.5       | 5.0, 150, 45           |

> **观察**: BSS 在 Qwen3.5-9B 上全面超越 Direct 和 CyclicReflex，且生成长度普遍更短。
> 注意: 同一 amplitude 下不同 target_span/min_span 的结果完全一致，说明 BSS 的 span 参数在该模型上未生效或无影响。

---

## BSS Grid Search 详细结果

<details>
<summary>点击展开完整 Grid Search 输出</summary>

```
======================================================================
  Model: qwen35_9b  |  Dataset: aime2024
======================================================================
  Rank  Amp    TgtSpan  MinSpan  Acc(%)   AvgLen
  --------------------------------------------------
  1     5.0    150      45       66.7     2041.3     *
  2     5.0    300      90       66.7     2041.3
  3     5.0    500      150      66.7     2041.3
  4     5.0    800      240      66.7     2041.3
  5     3.0    150      45       63.3     1988.6
  6     3.0    300      90       63.3     1988.6
  7     3.0    500      150      63.3     1988.6
  8     3.0    800      240      63.3     1988.6
  9     1.5    150      45       53.3     2415.7
  10    1.5    300      90       53.3     2415.7
  11    1.5    500      150      53.3     2415.7
  12    1.5    800      240      53.3     2415.7

======================================================================
  Model: qwen35_9b  |  Dataset: aime2025
======================================================================
  Rank  Amp    TgtSpan  MinSpan  Acc(%)   AvgLen
  --------------------------------------------------
  1     5.0    150      45       33.3     2220.4     *
  2     5.0    300      90       33.3     2220.4
  3     5.0    500      150      33.3     2220.4
  4     5.0    800      240      33.3     2220.4
  5     1.5    150      45       26.7     2613.4
  6     1.5    300      90       26.7     2613.4
  7     1.5    500      150      26.7     2613.4
  8     1.5    800      240      26.7     2613.4
  9     3.0    150      45       26.7     2360.2
  10    3.0    300      90       26.7     2360.2
  11    3.0    500      150      26.7     2360.2
  12    3.0    800      240      26.7     2360.2

======================================================================
  Model: qwen35_9b  |  Dataset: aime2026
======================================================================
  Rank  Amp    TgtSpan  MinSpan  Acc(%)   AvgLen
  --------------------------------------------------
  1     1.5    150      45       33.3     2273.0     *
  2     1.5    300      90       33.3     2273.0
  3     1.5    500      150      33.3     2273.0
  4     1.5    800      240      33.3     2273.0
  5     3.0    150      45       26.7     1834.0
  6     3.0    300      90       26.7     1834.0
  7     3.0    500      150      26.7     1834.0
  8     3.0    800      240      26.7     1834.0
  9     5.0    150      45       26.7     1834.0
  10    5.0    300      90       26.7     1834.0
  11    5.0    500      150      26.7     1834.0
  12    5.0    800      240      26.7     1834.0

======================================================================
  Model: qwen35_9b  |  Dataset: amc2023
======================================================================
  Rank  Amp    TgtSpan  MinSpan  Acc(%)   AvgLen
  --------------------------------------------------
  1     5.0    150      45       80.0     701.5      *
  2     5.0    300      90       80.0     701.5
  3     5.0    500      150      80.0     701.5
  4     5.0    800      240      80.0     701.5
  5     1.5    800      240      77.5     1106.7
  6     1.5    150      45       75.0     1111.7
  7     1.5    300      90       75.0     1111.7
  8     1.5    500      150      75.0     1111.7
  9     3.0    150      45       75.0     749.6
  10    3.0    300      90       75.0     749.6
  11    3.0    500      150      75.0     749.6
  12    3.0    800      240      75.0     749.6

======================================================================
  Model: qwen35_9b  |  Dataset: math500
======================================================================
  Rank  Amp    TgtSpan  MinSpan  Acc(%)   AvgLen
  --------------------------------------------------
  1     5.0    150      45       85.2     349.0      *
  2     5.0    300      90       85.2     349.0
  3     5.0    500      150      85.2     349.0
  4     5.0    800      240      85.2     349.0
  5     3.0    150      45       85.0     365.3
  6     3.0    300      90       85.0     365.3
  7     3.0    500      150      85.0     365.3
  8     1.5    150      45       84.8     536.8
  9     3.0    800      240      84.8     366.2
  10    1.5    300      90       84.2     550.0
  11    1.5    500      150      84.0     551.7
  12    1.5    800      240      83.8     551.1
```

</details>

---

# Qwen3.5-9B BSS Grid Search 启动命令

Grid: amplitude ∈ {1.5, 3.0, 5.0} × target_span ∈ {150, 300, 500, 800} = 12组 × 5数据集 = 60实验
双卡并行，GPU0 30组 (amp=1.5全部 + amp=3.0 ts=150/300)，GPU1 30组 (amp=3.0 ts=500/800 + amp=5.0全部)：

```
cd /home/ubuntu/jxcao/openclaw/CyclicReflex-Github/Base
nohup bash run_bss_grid_qwen35_gpu0.sh > logs/bss_grid_qwen35_gpu0.log 2>&1 &
nohup bash run_bss_grid_qwen35_gpu1.sh > logs/bss_grid_qwen35_gpu1.log 2>&1 &
```

---

# VLLM 0.17.1 + Qwen3.5-9B 兼容性测试

## CyclicReflex

### MATH500 (84.0, 1063.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets math500 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (40.0, 2841.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2024 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (30.0, 2963.9)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2025 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (16.7, 3087.2)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2026 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AMC2023 (62.5, 1585.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets amc2023 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```


## Direct

### MATH500 (83.2, 1052.7)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets math500 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (40.0, 2839.9)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2024 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (26.7, 2935.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2025 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (26.7, 2935.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets aime2026 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AMC2023 (70.0, 1524.7)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_vllm.py --model_choice qwen35_9b --datasets amc2023 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```

---

# BSS Grid Search 结果汇总 (Best BSS vs Direct vs CyclicReflex)

Grid: amplitude ∈ {1.5, 3.0, 5.0} × target_span ∈ {150, 300, 500, 800}, 共 120 组实验

## DeepSeek-R1-Distill-Qwen-1.5B

| Dataset  | CyclicReflex (Acc, Len) | Direct (Acc, Len) | Best BSS (Acc, Len) | BSS 参数 (amp, ts, ms) |
|----------|------------------------|--------------------|----------------------|------------------------|
| MATH500  | 74.4, 1158.6           | 73.8, 1136.1       | **76.4**, 1167.0     | 1.5, 300, 90           |
| AIME2024 | 16.7, 3576.7           | **23.3**, 3819.5   | 16.7, 3878.3         | 1.5, 150, 45           |
| AIME2025 | **20.0**, 3334.7       | **23.3**, 3463.6   | **20.0**, 3851.2     | 3.0, 150, 45           |
| AIME2026 | 10.0, 3741.2           | **16.7**, 3898.6   | **16.7**, 4039.1     | 3.0, 150, 45           |
| AMC2023  | 57.5, 2111.4           | **67.5**, 2003.6   | 62.5, 2235.4         | 3.0, 150, 45           |

## DeepSeek-R1-Distill-Qwen-7B

| Dataset  | CyclicReflex (Acc, Len) | Direct (Acc, Len) | Best BSS (Acc, Len) | BSS 参数 (amp, ts, ms) |
|----------|------------------------|--------------------|----------------------|------------------------|
| MATH500  | 86.6, 825.6            | 87.6, 767.9        | **88.2**, 820.5      | 3.0, 500, 150          |
| AIME2024 | **53.3**, 2832.3       | 36.7, 2833.1       | 43.3, 2792.7         | 3.0, 150, 45           |
| AIME2025 | 26.7, 3112.2           | 30.0, 3248.8       | **36.7**, 3361.8     | 1.5, 300, 90           |
| AIME2026 | 26.7, 3117.5           | **40.0**, 3255.8   | **40.0**, 3257.5     | 5.0, 300, 90           |
| AMC2023  | 82.5, 1488.3           | **87.5**, 1250.8   | **87.5**, 1583.2     | 1.5, 300, 90           |

---

# BSS Grid Search 启动命令

GPU0 (qwen1.5b, 60组) 和 GPU1 (qwen7b, 60组) 同时启动，日志分别记录：

```
cd /home/ubuntu/jxcao/openclaw/CyclicReflex-Github/Base
nohup bash run_bss_grid_gpu0.sh > logs/bss_grid_gpu0.log 2>&1 &
nohup bash run_bss_grid_gpu1.sh > logs/bss_grid_gpu1.log 2>&1 &
```

Grid: amplitude ∈ {1.5, 3.0, 5.0} × target_span ∈ {150, 300, 500, 800} = 12组 × 5数据集 × 2模型 = 120实验

汇总结果：
```
cd /home/ubuntu/jxcao/openclaw/CyclicReflex-Github/Base
python3 collect_bss_grid_results.py
```


---

# DeepSeek-R1-Distill-Qwen-1.5B

## CyclicReflex

### MATH500 (74.4, 1158.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets math500 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (16.7, 3576.7)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets aime2024 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (20.0, 3334.7)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets aime2025 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (10.0, 3741.2)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets aime2026 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AMC2023 (57.5, 2111.4)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets amc2023 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```

## Direct

### MATH500 (73.8, 1136.1)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets math500 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (23.3, 3819.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets aime2024 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (23.3, 3463.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets aime2025 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (16.7, 3898.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets aime2026 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AMC2023 (67.5, 2003.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen1.5b --datasets amc2023 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```

## BSS

### MATH500 (73.8, 1380.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets math500 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2024 (10.0, 3937.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets aime2024 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2025 (16.7, 3957.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets aime2025 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2026 (10.0, 4133.9)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets aime2026 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AMC2023 (50.0, 2426.2)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen1.5b --datasets amc2023 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

# DeepSeek-R1-Distill-Qwen-7B

## CyclicReflex

### MATH500 (86.6, 825.6)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets math500 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (53.3, 2832.3)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets aime2024 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (26.7, 3112.2)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets aime2025 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (26.7, 3117.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets aime2026 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AMC2023 (82.5, 1488.3)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets amc2023 --max_new_tokens 8192 --logits_processor_type cyclical --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```

## Direct

### MATH500 (87.6, 767.9)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets math500 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2024 (36.7, 2833.1)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets aime2024 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2025 (30.0, 3248.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets aime2025 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### AIME2026 (40.0, 3255.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets aime2026 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 1200 --mode CoT_withThinking
```

### ARC2023 (87.5, 1250.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_base.py --model_choice qwen7b --datasets amc2023 --max_new_tokens 8192 --wait_cyclical_amplitude 5.0 --wait_cyclical_period 900 --mode CoT_withThinking
```

## BSS

### MATH500 (86.8, 857.0)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets math500 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2024 (36.7, 2984.1)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets aime2024 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2025 (33.3, 3670.5)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets aime2025 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AIME2026 (36.7, 3253.8)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets aime2026 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```

### AMC2023 (85.0, 1501.3)

```
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache"
export HF_HUB_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/hub"
export HF_DATASETS_CACHE="/home/ubuntu/jxcao/openclaw/CyclicReflex/Base/hf_cache/datasets"
CUDA_VISIBLE_DEVICES=0 python3 evaluate_bss.py --model_choice qwen7b --datasets amc2023 --max_new_tokens 8192 --logits_processor_type bss --mode CoT_withThinking
```