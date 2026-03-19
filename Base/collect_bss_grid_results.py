import os
import torch
import glob
import re
from collections import defaultdict

"""
汇总 BSS Grid Search 结果
扫描 results/evaluation/bss_grid/ 下所有 .pt 文件，提取 accuracy 和 avg generation length
输出按 (model, dataset) 分组的表格
"""

def parse_filename(filename):
    """从文件名中解析参数"""
    basename = os.path.basename(filename)

    # 判断 dataset
    for ds in ["math500", "aime2024", "aime2025", "aime2026", "amc2023"]:
        if basename.startswith(ds + "_"):
            dataset = ds
            break
    else:
        return None

    # 判断 model
    if "qwen35_9b" in basename:
        model = "qwen35_9b"
    elif "qwen1.5b" in basename:
        model = "qwen1.5b"
    elif "qwen7b" in basename:
        model = "qwen7b"
    else:
        return None

    # 解析 BSS 参数: amp{X}ts{X}ms{X}...
    amp_match = re.search(r'amp([\d.]+)', basename)
    ts_match = re.search(r'ts([\d.]+)', basename)
    ms_match = re.search(r'ms([\d.]+)', basename)

    if not (amp_match and ts_match and ms_match):
        return None

    return {
        "dataset": dataset,
        "model": model,
        "amplitude": float(amp_match.group(1)),
        "target_span": float(ts_match.group(1)),
        "min_span": float(ms_match.group(1)),
    }


def load_results(filepath):
    """从 .pt 文件中提取 accuracy 和 avg generation length"""
    try:
        data = torch.load(filepath, map_location="cpu")
    except Exception as e:
        print(f"  [WARN] 无法加载 {filepath}: {e}")
        return None

    if isinstance(data, dict):
        outputs = data.get("outputs", [])
        accuracy = data.get("accuracy", None)
    elif isinstance(data, list):
        outputs = data
        accuracy = None
    else:
        return None

    if not outputs:
        return None

    correct = 0
    total = 0
    total_len = 0
    for item in outputs:
        if item is None:
            continue
        total += 1
        if item.get("correct", False):
            correct += 1
        total_len += item.get("generation_length", 0)

    if total == 0:
        return None

    if accuracy is None:
        accuracy = correct / total

    avg_len = total_len / total
    return {"accuracy": accuracy * 100, "avg_len": avg_len, "total": total}


def main():
    # result_dir = "results/evaluation/bss_grid"
    result_dir = "results/evaluation/bss_grid_qwen35"
    if not os.path.exists(result_dir):
        print(f"结果目录 {result_dir} 不存在")
        return

    pt_files = glob.glob(os.path.join(result_dir, "*.pt"))
    print(f"找到 {len(pt_files)} 个结果文件\n")

    # 按 (model, dataset) 分组
    groups = defaultdict(list)

    for f in sorted(pt_files):
        params = parse_filename(f)
        if params is None:
            continue

        result = load_results(f)
        if result is None:
            continue

        key = (params["model"], params["dataset"])
        groups[key].append({
            **params,
            **result,
        })

    # 输出
    for (model, dataset) in sorted(groups.keys()):
        entries = groups[(model, dataset)]
        entries.sort(key=lambda x: -x["accuracy"])

        print(f"{'='*70}")
        print(f"  Model: {model}  |  Dataset: {dataset}")
        print(f"{'='*70}")
        print(f"  {'Rank':<5} {'Amp':<6} {'TgtSpan':<8} {'MinSpan':<8} {'Acc(%)':<8} {'AvgLen':<10}")
        print(f"  {'-'*50}")

        for i, e in enumerate(entries):
            marker = " *" if i == 0 else ""
            print(f"  {i+1:<5} {e['amplitude']:<6} {e['target_span']:<8.0f} {e['min_span']:<8.0f} {e['accuracy']:<8.1f} {e['avg_len']:<10.1f}{marker}")
        print()


if __name__ == "__main__":
    main()
