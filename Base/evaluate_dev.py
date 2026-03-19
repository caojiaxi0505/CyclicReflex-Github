import os
# ==============================================================================
# 阶段一：强制环境变量层面的确定性 (必须在 import torch 之前执行)
# ==============================================================================
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# vLLM v0.17+ spawn 模式下子进程无法 import 项目内的模块 (sys.path 不含 CWD)，
# 禁用 V1 多进程以避免此问题。单 GPU / tensor_parallel 由 NCCL 自行管理，无需额外进程。
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import random
import numpy as np
import torch
import wandb
from datasets import load_dataset, concatenate_datasets
from vllm import LLM, SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
from tqdm import tqdm

# ------------------------------------------------------------------------------------
# Model configuration & Utils
# ------------------------------------------------------------------------------------
from utils import model_data, check_answer_overall
from transformers import AutoTokenizer


# ==============================================================================
# vLLM v0.17+ 兼容层：将旧式 per-request callable logits processor 包装为
# 新版 AdapterLogitsProcessor 子类，并通过 LLM(logits_processors=[...]) 注册
# ==============================================================================
# 全局注册表：每种 processor 类型 → 对应的 callable 工厂函数
# 在 main() 中根据用户参数设置，在 Adapter.new_req_logits_processor() 中读取
_GLOBAL_PROCESSOR_FACTORIES = []


class CallableLogitsProcessorAdapter(AdapterLogitsProcessor):
    """
    适配器：将旧式 Callable[[list[int], Tensor], Tensor] 风格的 per-request
    logits processor 桥接到 vLLM v0.17+ 的 LogitsProcessor 接口。

    工作原理：
    - 在 LLM 构造时注册此类
    - 每个 request 到来时，new_req_logits_processor 被调用
    - 我们从全局 _GLOBAL_PROCESSOR_FACTORIES 中取出所有工厂函数，
      将它们组合成一个 callable 返回给 vLLM
    """

    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params):
        """为每个 request 返回一个组合了所有注册 processor 的 callable"""
        if not _GLOBAL_PROCESSOR_FACTORIES:
            return None

        # 捕获当前工厂列表的快照
        factories = list(_GLOBAL_PROCESSOR_FACTORIES)

        def combined_processor(token_ids, logits):
            for proc in factories:
                logits = proc(token_ids, logits)
            return logits

        return combined_processor

def setup_seed(seed: int):
    """
    阶段二：框架与算子层面的全局种子锁定
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    random.seed(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    print(f"[*] 全局随机种子已强行锁定为: {seed}")


def cyclical_processor(
    tokenizer,
    wait_token_strs=["wait", "Wait", "but", "But", "Alternatively"],
    amplitude=3.0,
    period=100.0,
    shift=0.0,
    phi=None
):
    wait_token_ids = [tokenizer.convert_tokens_to_ids(s) for s in wait_token_strs]
    end_think_token_id = tokenizer.convert_tokens_to_ids("</think>")

    def processor(token_ids, logits):
        current_pos = len(token_ids)

        if end_think_token_id in token_ids:
            return logits

        if phi is not None and not any(start <= current_pos < end for start, end in phi):
            return logits

        shifted_pos = (current_pos + shift * period) % period
        cycle_pos = shifted_pos / period

        if cycle_pos <= 0.25:
            penalty = (cycle_pos / 0.25) * amplitude  # 0 → +A
        elif cycle_pos <= 0.75:
            penalty = amplitude - ((cycle_pos - 0.25) / 0.5) * 2 * amplitude  # +A → -A
        else:
            penalty = -amplitude + ((cycle_pos - 0.75) / 0.25) * amplitude  # -A → 0

        for wait_token_id in wait_token_ids:
            logits[wait_token_id] += penalty

        return logits

    return processor


def _safe_token_text(tokenizer, token_id):
    try:
        return tokenizer.decode([int(token_id)], skip_special_tokens=False)
    except Exception:
        tok = tokenizer.convert_ids_to_tokens(int(token_id))
        return tok if tok is not None else ""


def _collect_single_token_ids(tokenizer, candidate_strs):
    token_ids = []
    for s in candidate_strs:
        try:
            ids = tokenizer.encode(s, add_special_tokens=False)
        except Exception:
            ids = []
        if len(ids) == 1:
            token_ids.append(ids[0])
    return sorted(set(token_ids))


def bss_processor(
    tokenizer,
    boundary_token_strs=["\n", "Next", "Then", "Thus", "Therefore", "Hence", "So", "But", "Now", "Case", "Let", "Suppose", "Assume", "First", "Second", "Finally", "Claim", "Observe", "Consider"],
    amplitude=5.0,          # 边界 token 的最大调制强度，越大越会主动推动模型在合适位置结束当前小段并进入下一步
    target_span=208,        # 目标段长：希望相邻推理边界之间平均间隔多少 token
    min_span=64,            # 最小段长：在距离上一个边界太近时，抑制再次触发边界，避免碎片化输出
    suppress_scale=0.35,    # 早触发抑制强度：当前段长小于 min_span 时，对边界 token 施加多大负向压制
    hazard_center=0.9,      # 危险率曲线中心：当前段长达到目标段长多少比例后开始明显提升边界概率
    hazard_slope=6.0,       # 危险率曲线斜率：控制从"抑制边界"过渡到"鼓励边界"的陡峭程度
    adapt_strength=0.6,     # 自适应强度：根据最近快/慢两种时间尺度的段长趋势，动态调整目标段长的幅度
    fast_segments=3,        # 快时间尺度窗口：用最近多少个段来估计短期节奏
    slow_segments=10,       # 慢时间尺度窗口：用最近多少个段来估计长期节奏
    target_floor_ratio=0.8, # 自适应目标下界：动态目标段长最低不低于基础 target_span 的多少倍
    target_ceil_ratio=1.5,  # 自适应目标上界：动态目标段长最高不超过基础 target_span 的多少倍
    phi=None,               # 生效区间：仅在指定 token 位置区间内启用 BSS；为 None 时对整个 thinking 段生效
):
    boundary_token_ids = _collect_single_token_ids(tokenizer, boundary_token_strs)
    end_think_token_id = tokenizer.convert_tokens_to_ids("</think>")
    hard_boundary_markers = ["\n", ".", "?", "!", ";", ":"]

    def _is_hard_boundary(token_id):
        txt = _safe_token_text(tokenizer, token_id)
        return any(m in txt for m in hard_boundary_markers)

    def processor(token_ids, logits):
        current_pos = len(token_ids)
        if end_think_token_id in token_ids:
            return logits
        if phi is not None and not any(start <= current_pos < end for start, end in phi):
            return logits
        if not boundary_token_ids:
            return logits

        need_spans = max(int(slow_segments), int(fast_segments), 1) + 1
        lookback_tokens = int(max(512, min(1536, max(float(target_span) * 6.0, float(min_span) * 10.0))))
        start_idx = max(0, len(token_ids) - lookback_tokens)
        boundary_positions = []
        for idx in range(len(token_ids) - 1, start_idx - 1, -1):
            if _is_hard_boundary(token_ids[idx]):
                boundary_positions.append(idx)
                if len(boundary_positions) >= need_spans + 1:
                    break

        last_boundary_pos = boundary_positions[0] if boundary_positions else -1
        segment_span = current_pos if last_boundary_pos < 0 else (current_pos - 1 - last_boundary_pos)

        recent_spans = []
        for i in range(len(boundary_positions) - 1):
            span = boundary_positions[i] - boundary_positions[i + 1]
            if span > 0:
                recent_spans.append(span)
        hist = list(reversed(recent_spans[:max(int(slow_segments), 1)]))

        if hist:
            fast_hist = hist[-max(int(fast_segments), 1):]
            fast_mean = float(np.mean(fast_hist))
            slow_mean = float(np.mean(hist))
        else:
            fast_mean = float(target_span)
            slow_mean = float(target_span)

        trend = (slow_mean - fast_mean) / max(slow_mean, 1.0)
        dynamic_scale = 1.0 + float(adapt_strength) * float(np.tanh(trend))
        dynamic_scale = float(np.clip(dynamic_scale, float(target_floor_ratio), float(target_ceil_ratio)))
        adaptive_target = float(target_span) * dynamic_scale

        if segment_span < min_span:
            span_signal = -float(suppress_scale) * (1.0 - float(segment_span) / max(float(min_span), 1.0))
        else:
            span_ratio = float(segment_span) / max(adaptive_target, 1.0)
            span_signal = (2.0 / (1.0 + np.exp(-float(hazard_slope) * (span_ratio - float(hazard_center))))) - 1.0

        delta = float(amplitude) * float(np.tanh(span_signal))
        if segment_span < min_span:
            delta = min(delta, 0.0)

        for tok_id in boundary_token_ids:
            logits[tok_id] += delta
        return logits

    return processor


def add_processor(tokenizer, wait_token_strs=["wait", "Wait", "but", "But", "Alternatively"], delta=-3, phi=None):
    wait_token_ids = [tokenizer.convert_tokens_to_ids(s) for s in wait_token_strs]
    end_think_token_id = tokenizer.convert_tokens_to_ids("</think>")

    def processor(token_ids, logits):
        current_pos = len(token_ids)
        if end_think_token_id in token_ids:
            return logits

        if phi is not None and not any(start <= current_pos < end for start, end in phi):
            return logits
        for wait_token_id in wait_token_ids:
            logits[wait_token_id] += delta
        return logits
    return processor


def load_model_and_tokenizer(model_choice, seed=42, device="cuda", use_logits_processors=False):
    num_gpus = torch.cuda.device_count()

    # 新版 vLLM (>=0.17) 的 logits_processors 必须在 LLM 构造时通过类注册
    # 直接传类对象（因为已禁用 V1 多进程，不存在 pickle 问题）
    logits_procs_arg = [CallableLogitsProcessorAdapter] if use_logits_processors else None

    # 禁用 enforce_eager 和 disable_custom_all_reduce 以配合随机性锁定
    # Qwen3.5 等混合架构 (含 GDN/Mamba 层) 需要额外 SSM 状态显存，
    # 降低 gpu_memory_utilization 为 SSM 状态预留空间，避免 OOM
    llm = LLM(
        model=model_data[model_choice]["model_name"],
        download_dir="./cache",
        tensor_parallel_size=num_gpus,
        dtype="float16",
        enforce_eager=True,
        disable_custom_all_reduce=True,
        seed=seed,
        gpu_memory_utilization=0.85,
        logits_processors=logits_procs_arg,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_data[model_choice]["tokenizer_name"], cache_dir="./cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, llm


# ------------------------------------------------------------------------------------
# AIME2024 Evaluation (Batched)
# ------------------------------------------------------------------------------------
def evaluate_aime2024(
        model, tokenizer, device="cuda", split="train", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False, 
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    ds = load_dataset("HuggingFaceH4/aime_2024")
    data = ds[split]
    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["problem"]
        
        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer:"
        else:
            if cot:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Let's reason this step by step.\nAnswer:"
                else:
                    prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer: <think>"
            else:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Answer:"
                else:
                    prompt += f"Question: {question}\nAnswer: <think>"
        
        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if results_list[step].get("question") == question and results_list[step].get("prompt") == prompt:
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] AIME2024: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0

    with tqdm(total=len(data), desc=f"Evaluating AIME2024") as pbar:
        for step, example in enumerate(data):
            question = example["problem"]
            gold_solution = example["solution"]
            gold_answer = example["answer"]
            prompt = all_prompts[step]

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            is_correct, predicted_answer = check_answer_overall(output_text, gold_answer)
            correct += 1 if is_correct else 0
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({"accuracy": f"{current_accuracy:.3f}", "avg_len": f"{avg_generation_length:.1f}"})

            if wandb_logging:
                wandb.log({"accuracy": current_accuracy, "avg_generation_length": avg_generation_length}, step=step)

            results_list[step] = {
                "question": question,
                "prompt": prompt,
                "gold_solution": gold_solution,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


# ------------------------------------------------------------------------------------
# AMC2023 Evaluation (Batched)
# ------------------------------------------------------------------------------------
def evaluate_amc2023(
        model, tokenizer, device="cuda", split="test", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False, 
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    ds = load_dataset("zwhe99/amc23")
    data = ds[split]
    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["question"]
        
        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer:"
        else:
            if cot:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Let's reason this step by step.\nAnswer:"
                else:
                    prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer: <think>"
            else:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Answer:"
                else:
                    prompt += f"Question: {question}\nAnswer: <think>"
        
        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if results_list[step].get("question") == question and results_list[step].get("prompt") == prompt:
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] AMC2023: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0

    with tqdm(total=len(data), desc=f"Evaluating AMC2023") as pbar:
        for step, example in enumerate(data):
            question = example["question"]
            gold_answer = str(example["answer"])
            prompt = all_prompts[step]

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            is_correct, predicted_answer = check_answer_overall(output_text, gold_answer)
            correct += 1 if is_correct else 0
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({"accuracy": f"{current_accuracy:.3f}", "avg_len": f"{avg_generation_length:.1f}"})

            if wandb_logging:
                wandb.log({"accuracy": current_accuracy, "avg_generation_length": avg_generation_length}, step=step)

            results_list[step] = {
                "question": question,
                "prompt": prompt,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


# ------------------------------------------------------------------------------------
# AIME2025 Evaluation (Batched)
# ------------------------------------------------------------------------------------
def evaluate_aime2025(
        model, tokenizer, device="cuda", split="train", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False, 
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    aime2025_i = load_dataset("opencompass/AIME2025", 'AIME2025-I')[split]
    aime2025_ii = load_dataset("opencompass/AIME2025", 'AIME2025-II')[split]
    ds = concatenate_datasets([aime2025_i, aime2025_ii])

    data = ds
    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["question"]
        
        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer:"
        else:
            if cot:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Let's reason this step by step.\nAnswer:"
                else:
                    prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer: <think>"
            else:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Answer:"
                else:
                    prompt += f"Question: {question}\nAnswer: <think>"
        
        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if results_list[step].get("question") == question and results_list[step].get("prompt") == prompt:
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] AIME2025: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0

    with tqdm(total=len(data), desc=f"Evaluating AIME2025") as pbar:
        for step, example in enumerate(data):
            question = example["question"]
            gold_answer = example["answer"]
            prompt = all_prompts[step]

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            is_correct, predicted_answer = check_answer_overall(output_text, gold_answer)
            correct += 1 if is_correct else 0
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({"accuracy": f"{current_accuracy:.3f}", "avg_len": f"{avg_generation_length:.1f}"})

            if wandb_logging:
                wandb.log({"accuracy": current_accuracy, "avg_generation_length": avg_generation_length}, step=step)

            results_list[step] = {
                "question": question,
                "prompt": prompt,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


# ------------------------------------------------------------------------------------
# AIME2026 Evaluation (Batched)
# ------------------------------------------------------------------------------------
def evaluate_aime2026(
        model, tokenizer, device="cuda", split="train", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False,
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    ds = load_dataset("MathArena/aime_2026")
    data = ds[split]

    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["problem"]

        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer:"
        else:
            if cot:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Let's reason this step by step.\nAnswer:"
                else:
                    prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer: <think>"
            else:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Answer:"
                else:
                    prompt += f"Question: {question}\nAnswer: <think>"

        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if (
                results_list[step].get("question") == question and
                results_list[step].get("prompt") == prompt
            ):
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] AIME2026: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0

    with tqdm(total=len(data), desc="Evaluating AIME2026") as pbar:
        for step, example in enumerate(data):
            problem_idx = example.get("problem_idx", step)
            question = example["problem"]
            gold_answer = str(example["answer"])
            prompt = all_prompts[step]

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            is_correct, predicted_answer = check_answer_overall(output_text, gold_answer)
            correct += 1 if is_correct else 0
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({
                "accuracy": f"{current_accuracy:.3f}",
                "avg_len": f"{avg_generation_length:.1f}"
            })

            if wandb_logging:
                wandb.log({
                    "accuracy": current_accuracy,
                    "avg_generation_length": avg_generation_length
                }, step=step)

            results_list[step] = {
                "problem_idx": problem_idx,
                "question": question,
                "prompt": prompt,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


# ------------------------------------------------------------------------------------
# Math500 evaluator (Batched)
# ------------------------------------------------------------------------------------
def evaluate_math500(
        model, tokenizer, device="cuda", split="test", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False, 
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    data = load_dataset("HuggingFaceH4/MATH-500")[split]

    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["problem"]
        
        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer:"
        else:
            if cot:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Let's reason this step by step.\nAnswer:"
                else:
                    prompt += f"Question: {question}\nLet's reason this step by step.\nAnswer: <think>"
            else:
                if nothink:
                    prompt += f"Question: {question}\n<think> </think> Answer:"
                else:
                    prompt += f"Question: {question}\nAnswer: <think>"
        
        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if results_list[step].get("question") == question and results_list[step].get("prompt") == prompt:
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] Math500: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0
    correctness_per_level = {1: [], 2: [], 3: [], 4: [], 5: []}

    with tqdm(total=len(data), desc=f"Evaluating Math500") as pbar:
        for step, example in enumerate(data):
            question = example["problem"]
            gold_solution = example["solution"]
            gold_answer = example["answer"]
            difficulty_level = example.get("level", 1)
            prompt = all_prompts[step]

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            is_correct, predicted_answer = check_answer_overall(output_text, gold_answer)

            if is_correct:
                correct += 1
                correctness_per_level[difficulty_level].append(1)
            else:
                correctness_per_level[difficulty_level].append(0)
                
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({"accuracy": f"{current_accuracy:.3f}", "avg_len": f"{avg_generation_length:.1f}"})

            if wandb_logging:
                wandb.log({
                    "accuracy": current_accuracy,
                    "avg_generation_length": avg_generation_length,
                    "math500_acc_level_1": np.mean(correctness_per_level[1]) if len(correctness_per_level[1]) > 0 else 0,
                    "math500_acc_level_2": np.mean(correctness_per_level[2]) if len(correctness_per_level[2]) > 0 else 0,
                    "math500_acc_level_3": np.mean(correctness_per_level[3]) if len(correctness_per_level[3]) > 0 else 0,
                    "math500_acc_level_4": np.mean(correctness_per_level[4]) if len(correctness_per_level[4]) > 0 else 0,
                    "math500_acc_level_5": np.mean(correctness_per_level[5]) if len(correctness_per_level[5]) > 0 else 0,
                }, step=step)

            results_list[step] = {
                "question": question,
                "prompt": prompt,
                "gold_solution": gold_solution,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct,
                "difficulty_level": difficulty_level,
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


# ------------------------------------------------------------------------------------
# MMLU-Pro evaluator (Batched)
# ------------------------------------------------------------------------------------
def evaluate_mmlu_pro(
        model, tokenizer, device="cuda", split="validation", max_samples=None,
        nothink=False, cot=False, manual_prompt=False, wandb_logging=False,
        file_name=None, sampling_params=None, qualified_idx_list=None
):
    import re

    ds = load_dataset("TIGER-Lab/MMLU-Pro")
    data = ds[split]

    if max_samples:
        data = data.select(range(min(max_samples, len(data))))
    if qualified_idx_list is not None:
        data = data.select(qualified_idx_list)

    results_list = []
    if file_name and os.path.exists(file_name):
        results_list = torch.load(file_name)
        if type(results_list) is not list:
            results_list = results_list.get("outputs", [])

    while len(results_list) < len(data):
        results_list.append(None)

    all_prompts = []
    prompts_to_generate = []
    indices_to_generate = []

    for step, example in enumerate(data):
        question = example["question"]
        raw_options = example["options"]

        # 过滤掉数据里可能出现的 N/A
        options = [opt for opt in raw_options if str(opt).strip() != "N/A"]
        option_letters = [chr(ord("A") + i) for i in range(len(options))]
        option_text = "\n".join([f"{letter}. {opt}" for letter, opt in zip(option_letters, options)])

        prompt = "You are a helpful AI bot that answers questions for a user. Keep your response short and direct. <｜User｜>"
        if manual_prompt:
            prompt += (
                f"Question: {question}\n"
                f"Options:\n{option_text}\n"
                "Let's reason this step by step.\n"
                "Return the final answer as a single capital letter.\n"
                "Answer:"
            )
        else:
            if cot:
                if nothink:
                    prompt += (
                        f"Question: {question}\n"
                        f"Options:\n{option_text}\n"
                        "<think> </think> Let's reason this step by step.\n"
                        "Return the final answer as a single capital letter.\n"
                        "Answer:"
                    )
                else:
                    prompt += (
                        f"Question: {question}\n"
                        f"Options:\n{option_text}\n"
                        "Let's reason this step by step.\n"
                        "Return the final answer as a single capital letter.\n"
                        "Answer: <think>"
                    )
            else:
                if nothink:
                    prompt += (
                        f"Question: {question}\n"
                        f"Options:\n{option_text}\n"
                        "<think> </think> Return the final answer as a single capital letter.\n"
                        "Answer:"
                    )
                else:
                    prompt += (
                        f"Question: {question}\n"
                        f"Options:\n{option_text}\n"
                        "Return the final answer as a single capital letter.\n"
                        "Answer: <think>"
                    )

        all_prompts.append(prompt)

        cached = False
        if results_list[step] is not None:
            if results_list[step].get("question") == question and results_list[step].get("prompt") == prompt:
                cached = True

        if not cached:
            prompts_to_generate.append(prompt)
            indices_to_generate.append(step)

    generated_outputs = {}
    if prompts_to_generate:
        print(f"[*] MMLU-Pro: 发现 {len(prompts_to_generate)} 条未缓存数据，开始 vLLM 批量加速推理...")
        vllm_outputs = model.generate(prompts_to_generate, sampling_params)
        for i, out in enumerate(vllm_outputs):
            orig_idx = indices_to_generate[i]
            generated_outputs[orig_idx] = out.outputs[0].text

    correct = 0
    total = 0
    total_generated_length = 0

    with tqdm(total=len(data), desc=f"Evaluating MMLU-Pro") as pbar:
        for step, example in enumerate(data):
            question = example["question"]
            raw_options = example["options"]
            options = [opt for opt in raw_options if str(opt).strip() != "N/A"]
            valid_letters = [chr(ord("A") + i) for i in range(len(options))]
            prompt = all_prompts[step]

            # gold label：优先用 answer，其次 fallback 到 answer_index
            if "answer" in example and example["answer"] is not None:
                gold_answer = str(example["answer"]).strip().upper()
            else:
                gold_answer = chr(ord("A") + int(example["answer_index"]))

            if step in generated_outputs:
                output_text = generated_outputs[step]
                generated_length = len(output_text.split())
            else:
                output_text = results_list[step]["full_generation"]
                generated_length = results_list[step]["generation_length"]

            # 简单稳健的多选答案抽取：优先抓最后一次明确表态
            matches = []
            patterns = [
                r"(?i)final answer\s*[:：]?\s*\(?([A-Z])\)?",
                r"(?i)answer\s*[:：]?\s*\(?([A-Z])\)?",
                r"(?i)the answer is\s*\(?([A-Z])\)?",
                r"\(([A-Z])\)",
                r"\b([A-Z])\b\s*$",
            ]
            for pat in patterns:
                found = re.findall(pat, output_text)
                if found:
                    matches.extend(found)

            predicted_answer = None
            for cand in reversed(matches):
                cand = cand.upper()
                if cand in valid_letters:
                    predicted_answer = cand
                    break

            is_correct = (predicted_answer == gold_answer)

            correct += 1 if is_correct else 0
            total += 1
            total_generated_length += generated_length

            current_accuracy = correct / total if total > 0 else 0
            avg_generation_length = total_generated_length / total if total > 0 else 0

            pbar.update(1)
            pbar.set_postfix({"accuracy": f"{current_accuracy:.3f}", "avg_len": f"{avg_generation_length:.1f}"})

            if wandb_logging:
                wandb.log(
                    {
                        "accuracy": current_accuracy,
                        "avg_generation_length": avg_generation_length,
                    },
                    step=step
                )

            results_list[step] = {
                "question": question,
                "prompt": prompt,
                "options": options,
                "predicted_answer": predicted_answer,
                "gold_answer": gold_answer,
                "full_generation": output_text,
                "generation_length": generated_length,
                "correct": is_correct,
            }

    if file_name:
        torch.save(results_list, file_name)

    accuracy = correct / total if total > 0 else 0
    return accuracy, results_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_choice", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=100000)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--datasets", type=str, default="math500")
    parser.add_argument("--mode", choices=["NoCoT_withThinking", "NoCoT_withoutThinking", "CoT_withoutThinking", "CoT_withThinking", "Plain"], required=True)
    parser.add_argument("--max_new_tokens", type=int, default=4000)

    parser.add_argument("--logits_processor_type", type=str, default=None,
                        choices=["add", "cyclical", "bss", None])
    parser.add_argument("--wait_decay_alpha", type=float, default=0.0)
    parser.add_argument("--wait_add_delta", type=float, default=0.0)

    parser.add_argument("--wait_cyclical_amplitude", type=float, default=1.0)
    parser.add_argument("--wait_cyclical_period", type=float, default=600)
    parser.add_argument("--wait_cyclical_shift", type=float, default=0)

    # Paper core method: Boundary Step Scheduling (BSS)
    parser.add_argument("--bss_amplitude", type=float, default=5.0)
    parser.add_argument("--bss_target_span", type=float, default=208)
    parser.add_argument("--bss_min_span", type=float, default=64)
    parser.add_argument("--bss_suppress_scale", type=float, default=0.35)
    parser.add_argument("--bss_center", type=float, default=0.9)
    parser.add_argument("--bss_slope", type=float, default=6.0)
    parser.add_argument("--bss_adapt_strength", type=float, default=0.6)
    parser.add_argument("--bss_fast_segments", type=int, default=3)
    parser.add_argument("--bss_slow_segments", type=int, default=10)
    parser.add_argument("--bss_target_floor_ratio", type=float, default=0.8)
    parser.add_argument("--bss_target_ceil_ratio", type=float, default=1.5)

    parser.add_argument("--wait_range_phi", type=int, nargs='+', default=[0, 8192])
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    setup_seed(args.seed)

    phi_list = [(args.wait_range_phi[i], args.wait_range_phi[i+1]) for i in range(0, len(args.wait_range_phi), 2)]
    phi_str = "_".join([f"{s}-{e}" for s, e in phi_list])

    safe_model_choice = args.model_choice.replace('/', '-')

    name_parts = [safe_model_choice, args.mode, str(args.max_new_tokens), str(args.seed)]
    if args.logits_processor_type:
        name_parts.append(f"{args.logits_processor_type}")
        if args.logits_processor_type == "add":
            name_parts.append(f"delta{args.wait_add_delta}phi{phi_str}")
        if args.logits_processor_type == "cyclical":
            name_parts.append(f"amplitude{args.wait_cyclical_amplitude}period{args.wait_cyclical_period}shift{args.wait_cyclical_shift}phi{phi_str}")
        if args.logits_processor_type == "bss":
            name_parts.append(
                f"amp{args.bss_amplitude}ts{args.bss_target_span}ms{args.bss_min_span}"
                f"ss{args.bss_suppress_scale}c{args.bss_center}s{args.bss_slope}"
                f"a{args.bss_adapt_strength}f{args.bss_fast_segments}sl{args.bss_slow_segments}"
                f"lo{args.bss_target_floor_ratio}hi{args.bss_target_ceil_ratio}phi{phi_str}"
            )

    base_run_name = "_".join(map(str, name_parts))
    
    if args.wandb_project:
        wandb.init(
            project=args.wandb_project,
            name=str(args.datasets) + "_" + base_run_name + "-eval",
            config=vars(args)
        )

    save_dir = f"results/evaluation/{args.wandb_project}/" if args.wandb_project else "results/evaluation/default/"
    os.makedirs(save_dir, exist_ok=True)

    tokenizer, model = load_model_and_tokenizer(
        args.model_choice, seed=args.seed, device=args.device,
        use_logits_processors=(args.logits_processor_type is not None),
    )

    # 新版 vLLM (>=0.17)：logits processor 不再放入 SamplingParams，
    # 而是通过全局注册表 + AdapterLogitsProcessor 在 LLM 级别注册。
    # 这里将用户指定的 processor callable 注册到全局列表中。
    _GLOBAL_PROCESSOR_FACTORIES.clear()
    if args.logits_processor_type is not None:
        if args.logits_processor_type == "add":
            _GLOBAL_PROCESSOR_FACTORIES.append(
                add_processor(tokenizer=tokenizer, delta=args.wait_add_delta, phi=phi_list)
            )
        if args.logits_processor_type == "cyclical":
            _GLOBAL_PROCESSOR_FACTORIES.append(
                cyclical_processor(
                    tokenizer=tokenizer,
                    amplitude=args.wait_cyclical_amplitude,
                    period=args.wait_cyclical_period,
                    shift=args.wait_cyclical_shift,
                    phi=phi_list,
                )
            )
        if args.logits_processor_type == "bss":
            _GLOBAL_PROCESSOR_FACTORIES.append(
                bss_processor(
                    tokenizer=tokenizer,
                    amplitude=args.bss_amplitude,
                    target_span=args.bss_target_span,
                    min_span=args.bss_min_span,
                    suppress_scale=args.bss_suppress_scale,
                    hazard_center=args.bss_center,
                    hazard_slope=args.bss_slope,
                    adapt_strength=args.bss_adapt_strength,
                    fast_segments=args.bss_fast_segments,
                    slow_segments=args.bss_slow_segments,
                    target_floor_ratio=args.bss_target_floor_ratio,
                    target_ceil_ratio=args.bss_target_ceil_ratio,
                    phi=phi_list,
                )
            )

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
        seed=args.seed
    )

    combos = {
        "NoCoT_withThinking": [False, False],
        "NoCoT_withoutThinking": [True, False],
        "CoT_withThinking": [False, True],
        "CoT_withoutThinking": [True, True],
        "Plain": [False, False]
    }
    manual_prompt = (args.mode == "Plain")
    qualified_idx_list = None

    if 'math500' in args.datasets:
        ds_filename = os.path.join(save_dir, f"math500_{base_run_name}_vllmoutputs.pt")
        accuracy, math500_results_list = evaluate_math500(
            model,
            tokenizer,
            device=args.device,
            wandb_logging=bool(args.wandb_project),
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )

        math500_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": math500_results_list
        }
        print(f"[{args.mode}] Math500 accuracy over {args.max_samples} samples: {accuracy:.3f}")
        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_math500_final_accuracy"] = accuracy
        torch.save(math500_results, ds_filename)


    if 'aime2024' in args.datasets:
        ds_filename = os.path.join(save_dir, f"aime2024_{base_run_name}_vllmoutputs.pt")
        accuracy, results_list = evaluate_aime2024(
            model,
            tokenizer,
            device=args.device,
            split="train",
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            wandb_logging=bool(args.wandb_project),
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )
        aime2024_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": results_list
        }
        print(f"[{args.mode}] AIME2024 accuracy over {args.max_samples} samples: {accuracy:.3f}")

        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_aime2024_final_accuracy"] = accuracy
        torch.save(aime2024_results, ds_filename)


    if 'aime2025' in args.datasets:
        ds_filename = os.path.join(save_dir, f"aime2025_{base_run_name}_vllmoutputs.pt")
        accuracy, results_list = evaluate_aime2025(
            model,
            tokenizer,
            device=args.device,
            split="test",
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            wandb_logging=bool(args.wandb_project),
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )
        aime2025_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": results_list
        }
        print(f"[{args.mode}] AIME2025 accuracy over {args.max_samples} samples: {accuracy:.3f}")

        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_aime2025_final_accuracy"] = accuracy
        torch.save(aime2025_results, ds_filename)

    if 'amc2023' in args.datasets:
        ds_filename = os.path.join(save_dir, f"amc2023_{base_run_name}_vllmoutputs.pt")
        accuracy, results_list = evaluate_amc2023(
            model,
            tokenizer,
            device=args.device,
            split="test",
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            wandb_logging=bool(args.wandb_project),
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )
        amc2023_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": results_list
        }
        print(f"[{args.mode}] AMC2023 accuracy over {args.max_samples} samples: {accuracy:.3f}")

        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_amc2023_final_accuracy"] = accuracy
        torch.save(amc2023_results, ds_filename)

    if 'aime2026' in args.datasets:
        ds_filename = os.path.join(save_dir, f"aime2026_{base_run_name}_vllmoutputs.pt")
        accuracy, results_list = evaluate_aime2026(
            model,
            tokenizer,
            device=args.device,
            split="train",
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            wandb_logging=bool(args.wandb_project),
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )
        aime2026_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": results_list
        }
        print(f"[{args.mode}] AIME2026 accuracy over {args.max_samples} samples: {accuracy:.3f}")

        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_aime2026_final_accuracy"] = accuracy
        torch.save(aime2026_results, ds_filename)

    if 'mmlu_pro' in args.datasets:
        ds_filename = os.path.join(save_dir, f"mmlu_pro_{base_run_name}_vllmoutputs.pt")
        accuracy, results_list = evaluate_mmlu_pro(
            model,
            tokenizer,
            device=args.device,
            split="validation",   # 调参建议先 validation，最终再改成 test
            max_samples=args.max_samples,
            nothink=combos[args.mode][0],
            cot=combos[args.mode][1],
            manual_prompt=manual_prompt,
            wandb_logging=bool(args.wandb_project),
            file_name=ds_filename,
            sampling_params=sampling_params,
            qualified_idx_list=qualified_idx_list
        )

        mmlu_pro_results = {
            "model": args.model_choice,
            "mode": args.mode,
            "accuracy": accuracy,
            "outputs": results_list
        }
        print(f"[{args.mode}] MMLU-Pro accuracy over {args.max_samples} samples: {accuracy:.3f}")

        if args.wandb_project:
            wandb.run.summary[f"{args.model_choice}_{args.mode}_mmlu_pro_final_accuracy"] = accuracy
        torch.save(mmlu_pro_results, ds_filename)

if __name__ == "__main__":
    main()