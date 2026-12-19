"""Curated uncensored-first model catalog, HuggingFace live search, and Hermes snippet builders."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import httpx


HF_API_MODELS_URL = "https://huggingface.co/api/models"
UNCENSORED_SEARCH_KEYWORDS = ("abliterated", "uncensored", "dolphin", "hermes")

VALID_FAMILIES = ("DeepSeek", "Qwen", "Hermes", "Dolphin", "Gemma", "gpt-oss")
VALID_UNCENSORED_TYPES = ("abliterated", "finetune", "neutral", "standard")
VALID_ENGINES = ("vllm", "ollama")
VALID_GPUS = ("T4", "L4", "A100", "H100")
VALID_HERMES_FITS = ("极佳", "推荐", "可用")


ACCELERATOR_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "CPU",
        "type": "cpu",
        "value": None,
        "label": "CPU (标准)",
        "vram": "无 GPU",
        "supports_high_mem": True,
        "cu_hint": "~0.07–0.15 CU/hr",
        "tier": "CPU",
    },
    {
        "id": "T4",
        "type": "gpu",
        "value": "T4",
        "label": "NVIDIA T4",
        "vram": "15 GB (可用 ~14.5 GiB)",
        "usable_vram_gb": 14.5,
        "supports_high_mem": True,
        "cu_hint": "~1.17–1.96 CU/hr",
        "tier": "T4 15GB",
        "notes": "Turing 架构 (sm_75)，实际可用显存 ~14.5 GiB；推荐 Ollama 8B Q4 预设，vLLM 需开启 --dtype half 或 AWQ 量化",
    },
    {
        "id": "L4",
        "type": "gpu",
        "value": "L4",
        "label": "NVIDIA L4",
        "vram": "23 GB (可用 ~22.5 GiB)",
        "usable_vram_gb": 22.5,
        "supports_high_mem": False,
        "cu_hint": "~4.82 CU/hr",
        "tier": "L4 23GB",
        "notes": "Ada 架构，实际可用显存 ~22.5 GiB，原生支持 bf16/fp8，性价比极高（单机形不支持 --high-mem）",
    },
    {
        "id": "G4",
        "type": "gpu",
        "value": "G4",
        "label": "NVIDIA G4",
        "vram": "24 GB (可用 ~22.5 GiB)",
        "usable_vram_gb": 22.5,
        "supports_high_mem": True,
        "cu_hint": "以账号配额为准",
        "tier": "L4 23GB",
        "notes": "新一代推理 GPU（可用性取决于订阅等级）",
    },
    {
        "id": "A100",
        "type": "gpu",
        "value": "A100",
        "label": "NVIDIA A100",
        "vram": "40 GB / 80 GB (可用 ~39.5 / 79 GiB)",
        "usable_vram_gb": 39.5,
        "supports_high_mem": True,
        "cu_hint": "~11.7–15+ CU/hr",
        "tier": "A100 40GB/80GB",
        "notes": "实际可用 ~39.5 GiB（80GB 版 ~79 GiB），适合 14B–36B+ 模型高吞吐推理",
    },
    {
        "id": "H100",
        "type": "gpu",
        "value": "H100",
        "label": "NVIDIA H100",
        "vram": "80 GB HBM3 (可用 ~79 GiB)",
        "usable_vram_gb": 79.0,
        "supports_high_mem": True,
        "cu_hint": "高算力消耗（Pro+）",
        "tier": "H100 80GB",
        "notes": "旗舰卡，实际可用 ~79 GiB，适合 32B–70B 量化模型或超长上下文",
    },
    {
        "id": "v5e1",
        "type": "tpu",
        "value": "v5e1",
        "label": "TPU v5e-1",
        "vram": "16 GB HBM",
        "supports_high_mem": False,
        "cu_hint": "TPU 计费",
        "tier": "TPU",
        "notes": "JAX/PyTorch XLA 专用（不适用于 CUDA vLLM）",
    },
    {
        "id": "v6e1",
        "type": "tpu",
        "value": "v6e1",
        "label": "TPU v6e-1",
        "vram": "32 GB HBM",
        "supports_high_mem": False,
        "cu_hint": "TPU 计费",
        "tier": "TPU",
        "notes": "新一代 TPU（不适用于 CUDA vLLM）",
    },
]


MODEL_PRESETS: List[Dict[str, Any]] = [
    # ==================================================================
    # 1. DeepSeek 去审查 / Abliterated 系
    # ==================================================================
    {
        "id": "ollama-deepseek-r1-abliterated-8b",
        "name": "DeepSeek-R1 8B Abliterated (Ollama)",
        "model_id": "huihui_ai/deepseek-r1-abliterated:8b",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "T4",
        "recommended_gpus": ["T4", "L4"],
        "vram_gb": 6,
        "capabilities": ["深度思考 <think>", "中文强", "低显存秒启", "推理"],
        "hermes_fit": "可用",
        "hermes_note": "Ollama 建议在 Hermes 配置 ollama_num_ctx: 16384；T4 16GB 显存充裕，侧重推理问答。",
        "summary": "DeepSeek-R1 8B 消融去拒绝版，T4 仅占 ~6GB 显存即可极速拉起深度思考链路。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "T4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "deepseek-r1-8b",
        },
    },
    {
        "id": "ollama-deepseek-r1-abliterated-14b",
        "name": "DeepSeek-R1 14B Abliterated (Ollama)",
        "model_id": "huihui_ai/deepseek-r1-abliterated:14b",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "L4",
        "recommended_gpus": ["T4", "L4", "A100"],
        "vram_gb": 10.5,
        "capabilities": ["深度思考 <think>", "中文强", "代码", "均衡主力"],
        "hermes_fit": "推荐",
        "hermes_note": "L4 24GB 可开 32K 上下文（Hermes 配置 ollama_num_ctx: 32768），T4 需控制上下文长度。",
        "summary": "14B 消融去拒绝推理模型，在 L4 24GB 上兼具高质量中文思考与充裕上下文空间。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "deepseek-r1-14b",
        },
    },
    {
        "id": "vllm-deepseek-r1-32b-abliterated-awq",
        "name": "DeepSeek-R1-Distill-Qwen 32B Abliterated (AWQ)",
        "model_id": "Orion-zhen/DeepSeek-R1-Distill-Qwen-32B-abliterated-AWQ",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100", "H100"],
        "vram_gb": 21,
        "capabilities": ["深度思考 <think>", "中文强", "代码", "Tool Calling", "AWQ 4-bit"],
        "hermes_fit": "推荐",
        "hermes_note": "vLLM 开启 AWQ + half 与 hermes 解析器；L4 建议 max_model_len=16384，A100 可拉到 32768。",
        "summary": "32B 4-bit AWQ 消融去拒绝推理旗舰，L4 24GB 即可借助 vLLM 高吞吐运行。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "half",
            "quantization": "awq",
            "gpu_memory_utilization": 0.92,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "deepseek-r1-32b",
        },
    },
    {
        "id": "ollama-deepseek-r1-abliterated-32b",
        "name": "DeepSeek-R1 32B Abliterated (Ollama)",
        "model_id": "huihui_ai/deepseek-r1-abliterated:32b",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 24,
        "capabilities": ["深度思考 <think>", "中文强", "复杂推理", "一键拉取"],
        "hermes_fit": "推荐",
        "hermes_note": "32B Q4_K_M 权重 + KV Cache 需 ~24 GiB（L4 22.5 GiB 可用显存会溢出到慢速 CPU），请使用 A100 40GB/80GB 或 H100。",
        "summary": "Ollama 镜像版 DeepSeek-R1 32B 消融模型，免配量化参数，A100 开箱即用。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "deepseek-r1-32b",
        },
    },
    {
        "id": "ollama-deepseek-r1-32b-abliterated-gguf",
        "name": "DeepSeek-R1-Distill-Qwen 32B Abliterated (GGUF)",
        "model_id": "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-32B-abliterated-GGUF:Q4_K_M",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100", "H100"],
        "vram_gb": 21,
        "capabilities": ["深度思考 <think>", "中文强", "代码", "GGUF Q4_K_M"],
        "hermes_fit": "推荐",
        "hermes_note": "Bartowski 单文件 Q4_K_M（~18.5 GiB，已验证 HF Ollama 注册表可直拉），L4 24GB / A100 均可稳定运行。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "DeepSeek-R1 32B 消融去拒绝单文件 GGUF Q4_K_M 版，L4 24GB / A100 即可稳定直拉运行。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "deepseek-r1-32b-gguf",
        },
    },
    {
        "id": "ollama-deepseek-r1-70b-abliterated-gguf",
        "name": "DeepSeek-R1-Distill-Llama 70B Abliterated (GGUF)",
        "model_id": "hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q4_K_M",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 43,
        "capabilities": ["70B旗舰", "深度思考 <think>", "GGUF Q4_K_M", "复杂推理"],
        "hermes_fit": "可用",
        "hermes_note": "70B 单文件 Q4_K_M（~39.6 GiB），需要 A100 80GB（开启 --high-mem）或 H100 80GB 才能 100% GPU 驻留。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "DeepSeek-R1 70B 消融去拒绝单文件 Q4_K_M 旗舰，专为 A100 80GB / H100 大显存深度推理打造。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": True,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "deepseek-r1-70b",
        },
    },
    {
        "id": "vllm-deepseek-r1-32b-abliterated-bf16",
        "name": "DeepSeek-R1-Distill-Qwen 32B Abliterated (BF16 vLLM)",
        "model_id": "huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated",
        "family": "DeepSeek",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 65,
        "capabilities": ["全精度 BF16", "深度思考 <think>", "Tool Calling", "中文强"],
        "hermes_fit": "推荐",
        "hermes_note": "32B 原精度 BF16 权重约 61 GiB，需 A100 80GB（--high-mem）或 H100 80GB；支持 vLLM 原生 hermes 工具调用与高并发吞吐。",
        "summary": "Huihui 出品的 DeepSeek-R1 32B 原精度 BF16 消融旗舰，A100 80GB / H100 高质量推理与工具调用首选。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": True,
            "remote_port": 8000,
            "max_model_len": 32768,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.92,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "deepseek-r1-32b-vllm",
        },
    },
    # ==================================================================
    # 2. Qwen 去审查 / Abliterated 系
    # ==================================================================
    {
        "id": "vllm-qwen38-27b-abliterated",
        "name": "Huihui Qwen3.8 27B Abliterated (vLLM)",
        "model_id": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 56,
        "capabilities": ["中文强", "Tool Calling", "代码", "长上下文", "全精度 BF16"],
        "hermes_fit": "极佳",
        "hermes_note": "Hermes Agent 首选无审查旗舰！vLLM 默认启用 hermes tool parser + 32K 上下文，建议 A100/H100。",
        "summary": "Qwen3.8 27B 原精度消融去拒绝主力模型，中英文、代码与工具调用表现全面顶尖。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": True,
            "remote_port": 8000,
            "max_model_len": 32768,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.92,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "qwen38-27b",
        },
    },
    {
        "id": "ollama-qwen38-27b-abliterated-gguf",
        "name": "Huihui Qwen3.8 27B Abliterated (GGUF 省显存)",
        "model_id": "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q4_K_M",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100", "H100"],
        "vram_gb": 19,
        "capabilities": ["中文强", "GGUF Q4_K_M", "代码", "省显存主力"],
        "hermes_fit": "推荐",
        "hermes_note": "L4 24GB 即可流畅承载 27B 强模型，建议在 Hermes 配置 ollama_num_ctx: 32768。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "Qwen3.8 27B Q4_K_M 省显存主力版，L4 24GB 即可享受 27B 级无审查综合能力。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "qwen38-27b-gguf",
        },
    },
    {
        "id": "ollama-qwen4-35b-a3b-abliterated-moe",
        "name": "Qwen4 35B-A3B Abliterated MoE (GGUF)",
        "model_id": "hf.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF:Q4_K_M",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 37,
        "capabilities": ["MoE高速", "3B激活", "中文强", "代码"],
        "hermes_fit": "推荐",
        "hermes_note": "单文件 Q4_K_M（~34.4 GiB，已验证 Ollama 注册表可直拉），35B 总参仅激活 3B，推荐 A100 40GB/80GB 或 H100 满速运行。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "Qwen4 35B-A3B 稀疏 MoE 单文件消融版，仅 3B 激活参数带来超高 Token 生成速度。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "qwen4-35b-moe",
        },
    },
    {
        "id": "ollama-qwen36-35b-a3b-abliterated-moe",
        "name": "Huihui Qwen3.6 35B-A3B Abliterated MoE (GGUF)",
        "model_id": "hf.co/mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-GGUF:Q4_K_M",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 23,
        "capabilities": ["MoE高速", "中文强", "GGUF Q4_K_M", "单文件直拉"],
        "hermes_fit": "推荐",
        "hermes_note": "单文件 Q4_K_M（~20.3 GiB，已验证 HF Ollama 注册表可直拉），权重+KV 需 ~23 GiB，推荐 A100/H100 极低延迟运行。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "Qwen3.6 35B-A3B 单文件 Q4_K_M 消融去拒绝 MoE 量化版，A100/H100 上兼顾大知识容量与极速响应。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "qwen36-35b-moe",
        },
    },
    {
        "id": "vllm-qwen3-vl-8b-abliterated",
        "name": "Huihui Qwen3-VL 8B Instruct Abliterated",
        "model_id": "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "vram_gb": 18,
        "capabilities": ["多模态", "视觉理解", "中文强", "Tool Calling"],
        "hermes_fit": "推荐",
        "hermes_note": "支持图文多模态输入；8B 原精度（含视觉编码器）需 ~18GB 显存，建议 L4 24GB / A100（T4 15GB 会 OOM）。",
        "summary": "8B 视觉多模态消融去拒绝模型，支持图像识别、OCR 与无审查图文问答。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "half",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "qwen3-vl-8b",
        },
    },
    {
        "id": "ollama-qwen35-9b-abliterated-gguf",
        "name": "Huihui Qwen3.5 9B Abliterated (GGUF)",
        "model_id": "hf.co/mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF:Q4_K_M",
        "family": "Qwen",
        "uncensored_type": "abliterated",
        "engine": "ollama",
        "recommended_gpu": "T4",
        "recommended_gpus": ["T4", "L4"],
        "vram_gb": 6.5,
        "capabilities": ["中文强", "低显存秒启", "GGUF Q4_K_M", "T4 首选"],
        "hermes_fit": "推荐",
        "hermes_note": "T4 16GB 性价比神卡组合！仅占 ~6.5GB 显存，Hermes 建议配置 ollama_num_ctx: 32768。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "Qwen3.5 9B 消融去拒绝 GGUF 轻量版，T4 16GB 即可轻松跑出长上下文与流畅中文。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "T4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "qwen35-9b",
        },
    },
    # ==================================================================
    # 3. NousResearch Hermes 中立对齐 / 极度服从指令系
    # ==================================================================
    {
        "id": "ollama-hermes-3-llama-3.1-8b-gguf",
        "name": "NousResearch Hermes-3 Llama-3.1 8B (Ollama 官方 · 原生 Tool Calling · T4 首选)",
        "model_id": "hermes3:8b",
        "family": "Hermes",
        "uncensored_type": "neutral",
        "engine": "ollama",
        "recommended_gpu": "T4",
        "recommended_gpus": ["T4", "L4", "A100"],
        "vram_gb": 5.5,
        "capabilities": ["原生 Tool Calling", "极度服从指令", "低显存秒启", "T4 首选"],
        "hermes_fit": "极佳",
        "hermes_note": "Ollama 官方库 hermes3:8b 内置原生 {{ .Tools }} Hermes 工具调用模板，开箱支持 Hermes Agent 原生 Tool Calling！T4 14.5 GiB 可用显存仅占 ~5.5GB 权重即可秒启；工作台自动启用 Flash Attention + q8_0 KV Cache 与大上下文，若在 Hermes 手动配置 ollama_num_ctx 需 >= 64000（如 65536）。",
        "summary": "Hermes-3 8B Ollama 官方库镜像，开箱支持原生 Tool Calling，专为 T4 15GB 打造，兼顾低显存与极度服从指令特性。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "T4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "hermes3-8b",
        },
    },
    {
        "id": "vllm-hermes-3-llama-3.1-8b",
        "name": "NousResearch Hermes-3 Llama-3.1 8B (vLLM FP16)",
        "model_id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "family": "Hermes",
        "uncensored_type": "neutral",
        "engine": "vllm",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100", "H100"],
        "vram_gb": 18,
        "capabilities": ["Tool Calling", "极度服从指令", "Agent 首选", "角色扮演"],
        "hermes_fit": "极佳",
        "hermes_note": "8B 全精度权重约 15GB + KV Cache 需 ~18GB 显存，推荐 L4 24GB / A100；若使用 T4 15GB 请选用上方 Ollama 官方 hermes3:8b（同样支持原生 Tool Calling）避免 OOM。",
        "summary": "NousResearch 官方中立对齐 8B 原精度模型，极度服从系统提示词，与 Hermes Agent 工具调用天生绝配。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "hermes3-8b",
        },
    },
    {
        "id": "ollama-hermes-43-36b-gguf",
        "name": "NousResearch Hermes-4.3 36B (GGUF)",
        "model_id": "hf.co/NousResearch/Hermes-4.3-36B-GGUF:Q4_K_M",
        "family": "Hermes",
        "uncensored_type": "neutral",
        "engine": "ollama",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 25,
        "capabilities": ["GGUF Q4_K_M", "极度服从指令", "旗舰推理", "长上下文"],
        "hermes_fit": "极佳",
        "hermes_note": "36B 旗舰中立对齐模型，A100 40GB/80GB 轻松驾驭，Hermes 建议配置 ollama_num_ctx: 32768。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "NousResearch 新一代 Hermes-4.3 36B 中立对齐旗舰，复杂多步 Agent 与长指令执行极稳。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "hermes43-36b",
        },
    },
    # ==================================================================
    # 4. Dolphin / Gemma / gpt-oss 无审查系
    # ==================================================================
    {
        "id": "ollama-dolphin3-llama31-8b-gguf",
        "name": "Dolphin 3.0 Llama-3.1 8B (GGUF)",
        "model_id": "hf.co/dphn/Dolphin3.0-Llama3.1-8B-GGUF:Q4_K_M",
        "family": "Dolphin",
        "uncensored_type": "finetune",
        "engine": "ollama",
        "recommended_gpu": "T4",
        "recommended_gpus": ["T4", "L4"],
        "vram_gb": 5.5,
        "capabilities": ["无拒绝微调", "低显存秒启", "代码", "英文强"],
        "hermes_fit": "推荐",
        "hermes_note": "经典 Dolphin 3.0 无拒绝微调，T4 仅需 ~5.5GB，Hermes 建议设置 ollama_num_ctx: 32768。注意：Ollama 原始 hf.co/ GGUF 接入 Hermes 时会由网关自动回退为纯对话模式（不支持 Tool Calling）；如需原生 Tool Calling 请改用 hermes3:8b 或 vLLM 模型。",
        "summary": "Eric Hartford 团队 Dolphin 3.0 无拒绝微调 8B，全链路去说教，T4 轻量快速部署。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "T4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "dolphin3-8b",
        },
    },
    {
        "id": "vllm-dolphin-291-yi-34b",
        "name": "Dolphin 2.9.1 Yi-1.5 34B (vLLM)",
        "model_id": "dphn/dolphin-2.9.1-yi-1.5-34b",
        "family": "Dolphin",
        "uncensored_type": "finetune",
        "engine": "vllm",
        "recommended_gpu": "H100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 68,
        "capabilities": ["无拒绝微调", "中文强", "长文创作", "全精度 BF16"],
        "hermes_fit": "可用",
        "hermes_note": "34B 全精度约占 68GB 显存，推荐 H100 80GB 或 A100 80GB + --high-mem；侧重创意与问答。",
        "summary": "基于 Yi-1.5 34B 的经典中英双语无拒绝微调大模型，文笔自然、极少拒绝。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "H100",
            "high_mem": True,
            "remote_port": 8000,
            "max_model_len": 4096,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.92,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "dolphin-yi-34b",
        },
    },
    {
        "id": "vllm-gpt-oss-20b-mxfp4-abliterated",
        "name": "Huihui gpt-oss 20B MXFP4 Abliterated v2",
        "model_id": "huihui-ai/Huihui-gpt-oss-20b-mxfp4-abliterated-v2",
        "family": "gpt-oss",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100", "H100"],
        "vram_gb": 14,
        "capabilities": ["MXFP4 低显存", "深度思考 <think>", "Tool Calling", "推理强"],
        "hermes_fit": "推荐",
        "hermes_note": "MXFP4 原生量化在 L4/A100/H100 上显存仅 ~14GB，推荐 vLLM 新版自动识别格式。",
        "summary": "OpenAI 开源架构 gpt-oss 20B 的 MXFP4 消融去拒绝 v2 版，L4 24GB 即可高速推理。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "auto",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "openai",
            "extra_args": "",
            "session_prefix": "gpt-oss-20b",
        },
    },
    {
        "id": "vllm-gemma-4-12b-abliterated",
        "name": "Huihui Gemma-4 12B-IT Abliterated",
        "model_id": "huihui-ai/Huihui-gemma-4-12B-it-abliterated",
        "family": "Gemma",
        "uncensored_type": "abliterated",
        "engine": "vllm",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 26,
        "capabilities": ["多语言", "对话自然", "长上下文", "全精度 BF16"],
        "hermes_fit": "推荐",
        "hermes_note": "12B BF16 权重即约 24 GiB（超过 L4 22.5 GiB 可用显存），请使用 A100 40GB/80GB 或 H100 运行。",
        "summary": "Google Gemma-4 12B 指令微调消融去拒绝版，解除严苛安全拒答，对话流畅自然。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "gemma4-12b",
        },
    },
    # ==================================================================
    # 5. 原版对照 (Secondary Reference Category: uncensored_type="standard")
    # ==================================================================
    {
        "id": "vllm-qwen2.5-7b-standard",
        "name": "Qwen2.5 7B Instruct (原版对照)",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "Qwen",
        "uncensored_type": "standard",
        "engine": "vllm",
        "recommended_gpu": "L4",
        "recommended_gpus": ["L4", "A100"],
        "vram_gb": 17,
        "capabilities": ["原版基准", "中文强", "Tool Calling", "代码"],
        "hermes_fit": "极佳",
        "hermes_note": "官方原版 7B 全精度需 ~17GB 显存（L4 24GB 稳跑 16K 上下文）；T4 15GB 建议使用 Ollama Qwen3 8B 对照预设。",
        "summary": "Qwen2.5 官方 7B 原版对照模型，用于与消融/无审查版本对比效果与拒绝行为。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "L4",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 16384,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "qwen25-7b-std",
        },
    },
    {
        "id": "vllm-deepseek-r1-14b-standard",
        "name": "DeepSeek-R1-Distill-Qwen 14B (原版对照)",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "family": "DeepSeek",
        "uncensored_type": "standard",
        "engine": "vllm",
        "recommended_gpu": "A100",
        "recommended_gpus": ["A100", "H100"],
        "vram_gb": 30,
        "capabilities": ["原版基准", "深度思考 <think>", "中文强", "推理"],
        "hermes_fit": "推荐",
        "hermes_note": "官方原版 14B 蒸馏基准，A100 40GB/80GB 原精度运行。",
        "summary": "DeepSeek 官方 14B 深度推理原版对照，便于与 Abliterated 消融版本做 A/B 对比。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "A100",
            "high_mem": False,
            "remote_port": 8000,
            "max_model_len": 32768,
            "dtype": "bfloat16",
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
            "extra_args": "",
            "session_prefix": "ds-r1-14b-std",
        },
    },
    {
        "id": "ollama-qwen3-8b-standard",
        "name": "Qwen3 8B (Ollama 原版对照)",
        "model_id": "qwen3:8b",
        "family": "Qwen",
        "uncensored_type": "standard",
        "engine": "ollama",
        "recommended_gpu": "T4",
        "recommended_gpus": ["T4", "L4"],
        "vram_gb": 5.5,
        "capabilities": ["原版基准", "中文强", "Tool Calling", "低显存秒启"],
        "hermes_fit": "推荐",
        "hermes_note": "Ollama 官方 Qwen3 8B 镜像，T4 快速冒烟测试与原版行为对照。",
        "summary": "Qwen3 8B Ollama 官方原版对照镜像，适合快速验证链路与对比去审查差异。",
        "requires_hf_token": False,
        "defaults": {
            "gpu": "T4",
            "high_mem": False,
            "remote_port": 11434,
            "max_model_len": None,
            "dtype": None,
            "quantization": None,
            "gpu_memory_utilization": 0.90,
            "enable_auto_tool_choice": False,
            "tool_call_parser": None,
            "extra_args": "",
            "session_prefix": "qwen3-8b-std",
        },
    },
]


# ----------------------------------------------------------------------
# Live HuggingFace Uncensored Model Search Helpers
# ----------------------------------------------------------------------


def build_hf_search_query(query: str, uncensored_only: bool = True) -> str:
    """Bias a HuggingFace search query toward uncensored/abliterated models when enabled."""
    cleaned = (query or "").strip()
    if not uncensored_only:
        return cleaned
    if not cleaned:
        return "abliterated"
    lowered = cleaned.lower()
    if any(kw in lowered for kw in UNCENSORED_SEARCH_KEYWORDS):
        return cleaned
    return f"{cleaned} abliterated"


def detect_hf_model_format(
    model_id: str,
    tags: Optional[List[str]] = None,
    siblings: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Detect whether a HuggingFace model repo is GGUF or Safetensors."""
    lower_id = (model_id or "").lower()
    lower_tags = {str(t).lower() for t in (tags or [])}
    if "gguf" in lower_tags or "gguf" in lower_id:
        return "gguf"
    if siblings:
        for sib in siblings:
            fname = str(sib.get("rfilename") or "").lower()
            if fname.endswith(".gguf"):
                return "gguf"
    if "safetensors" in lower_tags:
        return "safetensors"
    return "safetensors"


# Standard quantization schemes accepted by HuggingFace's Ollama OCI registry, in preference order.
_OLLAMA_STANDARD_QUANT_PRIORITY = (
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "Q3_K_M",
    "Q4_0",
    "Q2_K",
    "IQ4_XS",
    "IQ4_NL",
    "Q5_K_S",
    "Q3_K_L",
    "Q3_K_S",
    "Q5_0",
    "IQ3_M",
    "IQ3_XS",
    "IQ2_M",
    "IQ2_XS",
    "IQ2_XXS",
    "IQ1_M",
    "IQ1_S",
    "F16",
    "BF16",
)
_SHARDED_GGUF_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_AUX_GGUF_RE = re.compile(r"(^|/)(mmproj|.*lora|.*patch|.*refusal[-_]direction)", re.IGNORECASE)


def select_ollama_gguf_tag(
    siblings: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[str], bool]:
    """Select an actually-available single-file Ollama quantization tag from HF repo siblings.

    Returns ``(tag, sharded_only)``:
    - When ``siblings`` is ``None`` (metadata omitted), returns ``("Q4_K_M", False)``.
    - When single-file GGUFs match a standard Ollama quant scheme, returns ``(<TAG>, False)``.
    - When single-file GGUFs exist only under non-standard quant names (e.g. ``Q4_K``),
      returns ``("latest", False)`` so Ollama pulls HF's default manifest instead of 400.
    - When only sharded GGUFs exist (unsupported by Ollama registry), returns ``(None, True)``.
    """
    if siblings is None:
        return "Q4_K_M", False

    gguf_files = [
        str(sib.get("rfilename") or "")
        for sib in siblings
        if isinstance(sib, dict) and str(sib.get("rfilename") or "").lower().endswith(".gguf")
    ]
    model_ggufs = [f for f in gguf_files if not _AUX_GGUF_RE.search(f)]
    if not model_ggufs:
        return "Q4_K_M", False

    single_files = [f for f in model_ggufs if not _SHARDED_GGUF_RE.search(f)]
    if not single_files:
        return None, True

    for quant in _OLLAMA_STANDARD_QUANT_PRIORITY:
        # Match quant token at the end of the GGUF filename stem (e.g. `-Q4_K_M.gguf` or `.Q6_K.gguf`),
        # so base-model precision markers in the middle like `-BF16-abliterated-Q4_K.gguf` never falsely match.
        pat = re.compile(rf"(?:^|[-._/]){re.escape(quant)}\.gguf$", re.IGNORECASE)
        if any(pat.search(fname) for fname in single_files):
            return quant, False

    return "latest", False


def parse_hf_model_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a raw HuggingFace /api/models entry into a workbench card."""
    model_id = str(item.get("id") or item.get("modelId") or "").strip()
    raw_tags = item.get("tags") or []
    tags = [str(t) for t in raw_tags if isinstance(t, (str, int, float))]
    siblings = item.get("siblings") if isinstance(item.get("siblings"), list) else None

    detected_format = detect_hf_model_format(model_id, tags, siblings)
    suggested_engine = "ollama" if detected_format == "gguf" else "vllm"

    selected_quant: Optional[str] = None
    ollama_pull_warning: Optional[str] = None
    if detected_format == "gguf":
        selected_quant, sharded_only = select_ollama_gguf_tag(siblings)
        if sharded_only:
            deploy_target = f"hf.co/{model_id}"
            ollama_pull_warning = "该仓库仅有分片 GGUF，Ollama 注册表暂不支持直接拉取"
        elif selected_quant:
            deploy_target = f"hf.co/{model_id}:{selected_quant}"
        else:
            deploy_target = f"hf.co/{model_id}:latest"
    else:
        deploy_target = model_id

    # Estimate parameter count (in billions) when HF metadata exposes it
    estimated_params_b: Optional[float] = None
    size_warning: Optional[str] = None
    gguf_meta = item.get("gguf") if isinstance(item.get("gguf"), dict) else None
    st_meta = item.get("safetensors") if isinstance(item.get("safetensors"), dict) else None
    raw_total = None
    if detected_format == "gguf" and gguf_meta and isinstance(gguf_meta.get("total"), (int, float)):
        raw_total = float(gguf_meta["total"])
    elif st_meta and isinstance(st_meta.get("total"), (int, float)):
        raw_total = float(st_meta["total"])
    if raw_total and raw_total >= 1e8:
        estimated_params_b = round(raw_total / 1e9, 1)
        if (detected_format == "gguf" and estimated_params_b >= 110.0) or (
            detected_format == "safetensors" and estimated_params_b >= 45.0
        ):
            size_warning = f"约 {estimated_params_b:g}B 参数，可能超出 Colab 单卡显存上限（最高 80GB）"

    # Keep concise, informative tags (strip noisy license/arxiv/region prefixes if too many)
    priority_tags = [
        t
        for t in tags
        if not t.startswith(("arxiv:", "region:", "base_model:", "dataset:", "endpoints_compatible"))
    ]
    display_tags = priority_tags[:8] if priority_tags else tags[:8]

    return {
        "model_id": model_id,
        "deploy_target": deploy_target,
        "selected_quant": selected_quant,
        "ollama_pull_warning": ollama_pull_warning,
        "estimated_params_b": estimated_params_b,
        "size_warning": size_warning,
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "last_modified": str(item.get("lastModified") or item.get("createdAt") or ""),
        "detected_format": detected_format,
        "suggested_engine": suggested_engine,
        "tags": display_tags,
        "gated": bool(item.get("gated")),
    }


async def search_huggingface_models(
    http_client: httpx.AsyncClient,
    *,
    query: str = "",
    uncensored_only: bool = True,
    format_filter: str = "all",
    limit: int = 12,
    hf_token: Optional[str] = None,
    api_url: str = HF_API_MODELS_URL,
) -> Dict[str, Any]:
    """Search HuggingFace /api/models asynchronously and return structured cards."""
    fmt = (format_filter or "all").strip().lower()
    if fmt not in ("all", "gguf", "safetensors"):
        raise ValueError("format must be one of: all, gguf, safetensors")

    clamped_limit = max(1, min(int(limit), 50))
    effective_query = build_hf_search_query(query, uncensored_only=uncensored_only)

    # Fetch extra items when filtering by format so the returned slice stays full
    fetch_limit = clamped_limit if fmt == "all" else min(clamped_limit * 3, 60)
    params: Dict[str, Any] = {
        "sort": "downloads",
        "direction": "-1",
        "limit": fetch_limit,
        "expand[]": [
            "siblings",
            "gguf",
            "safetensors",
            "tags",
            "downloads",
            "likes",
            "lastModified",
            "gated",
        ],
    }
    if effective_query:
        params["search"] = effective_query
    if fmt == "gguf":
        params["filter"] = "gguf"

    headers: Dict[str, str] = {"Accept": "application/json"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    resp = await http_client.get(
        api_url,
        params=params,
        headers=headers,
        timeout=12.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise ValueError("Unexpected HuggingFace API response format")

    results: List[Dict[str, Any]] = []
    for raw_item in payload:
        if not isinstance(raw_item, dict):
            continue
        card = parse_hf_model_item(raw_item)
        if not card["model_id"]:
            continue
        if fmt != "all" and card["detected_format"] != fmt:
            continue
        results.append(card)
        if len(results) >= clamped_limit:
            break

    return {
        "query": query,
        "effective_query": effective_query,
        "uncensored_only": uncensored_only,
        "format": fmt,
        "count": len(results),
        "results": results,
    }


def normalize_gateway_base_url(base_url: str) -> str:
    """Normalize an origin or `/v1` base URL into a clean `<origin>/v1` endpoint URL."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return "http://127.0.0.1:8787/v1"
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def build_integration_snippets(
    *,
    base_url: Optional[str] = None,
    gateway_base_url: Optional[str] = None,
    model_id: str,
    engine: Optional[str] = None,
    api_key_required: bool = False,
) -> Dict[str, str]:
    """Generate accurate copyable snippets for Hermes, cURL, OpenAI Python SDK, and generic harnesses."""
    resolved_gateway_url = normalize_gateway_base_url(base_url or gateway_base_url or "")
    api_key_placeholder = "<YOUR_WORKBENCH_API_KEY>" if api_key_required else "colab-workbench-local"
    ollama_extra = (
        "\n  # Hermes Agent 要求上下文 >= 64,000（切勿设为 32768 会触发启动报错）；"
        "\n  # 工作台已为 Ollama 自动启用 Flash Attention + q8_0 KV Cache 与大上下文窗口\n"
        "  ollama_num_ctx: 65536"
        if engine == "ollama"
        else "\n  # 若后端为 Ollama 且需显式指定上下文，Hermes Agent 要求 >= 64,000:\n"
        "  # ollama_num_ctx: 65536"
    )

    hermes_config_yaml = f"""# 写入 ~/.hermes/config.yaml 的 model 段（会替换全局默认 provider；切换 Colab 模型无需改 base_url）
model:
  provider: "custom"
  base_url: "{resolved_gateway_url}"
  api_key: "{api_key_placeholder}"
  default: "{model_id}"{ollama_extra}
  # 若使用 vLLM + qwen3_xml 工具解析器且遇到流式工具调用泄露，可取消下一行注释:
  # streaming: false
"""

    hermes_alias_yaml = f"""# 推荐：添加到 ~/.hermes/config.yaml（保留原有默认模型，不修改 model.default）
# 1) 命名 provider：可直接运行 `hermes chat --provider colab`
providers:
  colab:
    base_url: "{resolved_gateway_url}"
    api_key: "{api_key_placeholder}"
    default_model: "{model_id}"

# 2) 模型别名：在 Hermes 对话内随时输入 `/model colab` 切换到当前 Colab 模型
model_aliases:
  colab:
    model: "{model_id}"
    provider: "custom"
    base_url: "{resolved_gateway_url}"
    api_key: "{api_key_placeholder}"
"""

    hermes_cli = f"""# 方式 1（单次启动，不改配置；Hermes --provider custom 必须通过 --base-url / --api-key 传参）
hermes chat --provider custom \\
  --base-url "{resolved_gateway_url}" \\
  --api-key "{api_key_placeholder}" \\
  --model "{model_id}"

# 方式 2（推荐：在 ~/.hermes/config.yaml 添加命名 provider providers.colab，保留原有默认模型）
# 将以下 YAML 加入 ~/.hermes/config.yaml：
#
# providers:
#   colab:
#     base_url: "{resolved_gateway_url}"
#     api_key: "{api_key_placeholder}"
#     default_model: "{model_id}"
#
# model_aliases:
#   colab:
#     model: "{model_id}"
#     provider: "custom"
#     base_url: "{resolved_gateway_url}"
#     api_key: "{api_key_placeholder}"
#
# 添加后即可直接启动，或在 Hermes 对话内输入 `/model colab` 随时切换：
hermes chat --provider colab

# 方式 3（注意：会替换全局默认 provider 与默认模型！使用 hermes config set 时以下 4 项必须全部同时设置）
# hermes config set model.provider custom
# hermes config set model.base_url "{resolved_gateway_url}"
# hermes config set model.api_key "{api_key_placeholder}"
# hermes config set model.default "{model_id}"
"""

    curl_snippet = f"""# 1. 查看当前活跃模型列表
curl -s {resolved_gateway_url}/models \\
  -H "Authorization: Bearer {api_key_placeholder}" | python3 -m json.tool

# 2. 流式对话测试 (SSE)
curl -N {resolved_gateway_url}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer {api_key_placeholder}" \\
  -d '{{
    "model": "{model_id}",
    "stream": true,
    "messages": [
      {{"role": "system", "content": "You are a helpful assistant."}},
      {{"role": "user", "content": "你好，请用一句话介绍你自己。"}}
    ]
  }}'
"""

    python_sdk = f"""from openai import OpenAI

client = OpenAI(
    base_url="{resolved_gateway_url}",
    api_key="{api_key_placeholder}",
)

stream = client.chat.completions.create(
    model="{model_id}",
    messages=[
        {{"role": "user", "content": "Hello from Colab LLM Workbench!"}},
    ],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
"""

    generic_env = f"""# 适用于任何 OpenAI 兼容 Agent Harness (Cline / Roo / OpenCode / LangChain / LiteLLM 等)
export OPENAI_BASE_URL="{resolved_gateway_url}"
export OPENAI_API_BASE="{resolved_gateway_url}"
export OPENAI_API_KEY="{api_key_placeholder}"
export OPENAI_MODEL="{model_id}"
"""

    return {
        "hermes_config_yaml": hermes_config_yaml,
        "hermes_alias_yaml": hermes_alias_yaml,
        "hermes_cli": hermes_cli,
        "curl": curl_snippet,
        "python_sdk": python_sdk,
        "generic_env": generic_env,
    }
