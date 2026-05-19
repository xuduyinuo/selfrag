from __future__ import annotations

from typing import Optional

import torch


class LocalQwenGenerator:
    """
    本地 Qwen 生成器封装。

    支持两种后端：
    - hf: 直接加载本地 HuggingFace 模型目录。
    - openai_api: 调用本地 OpenAI-compatible 服务。
    """

    def __init__(
        self,
        backend: str,
        model_path: Optional[str] = None,
        base_url: str = "http://localhost:8000/v1",
        model_name: str = "Qwen2.5-7B-Instruct",
        api_key: str = "EMPTY",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        torch_dtype: str = "auto",
    ) -> None:
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.model_name = model_name

        if backend == "hf":
            # HuggingFace 模式直接加载模型
            if not model_path:
                raise ValueError("--generator_model_path is required for --generator_backend hf")
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for --generator_backend hf. "
                    "Install transformers or use --generator_backend openai_api."
                ) from exc

            # auto 策略：有 CUDA 时用 bfloat16，CPU 时退回 float32
            if torch_dtype == "bfloat16":
                dtype = torch.bfloat16
            elif torch_dtype == "float16":
                dtype = torch.float16
            elif torch_dtype == "float32":
                dtype = torch.float32
            else:
                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
            )
            # 生成器固定，不训练。这里显式关闭梯度，避免误把 7B 模型纳入优化器或占用显存。
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False
            self.client = None
            return

        if backend == "openai_api":
            # OpenAI-compatible 模式需要把 Qwen 放在 vLLM/SGLang/LMDeploy 服务里，
            # 训练进程只发 HTTP 请求
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "openai is required for --generator_backend openai_api. "
                    "Install openai or use --generator_backend hf."
                ) from exc
            self.client = OpenAI(base_url=base_url, api_key=api_key)
            self.tokenizer = None
            self.model = None
            return

        raise ValueError(f"Unsupported generator backend: {backend}")

    @staticmethod
    def build_prompt(question: str, evidence: Optional[str] = None) -> str:
        """
        构造生成器 prompt。如果有 evidence，就让模型基于 evidence 回答；否则直接回答问题。
        """
        if evidence and evidence.strip():
            return (
                "Instruction: Answer the question based on the given reasoning paths. "
                "Return only the answer as simply as possible.\n"
                "Reasoning Paths:\n"
                f"{evidence.strip()}\n"
                f"Question: {question}\n"
                "Answer:"
            )
        return (
            "Instruction: Answer the question as simply as possible. "
            "Return only the answer.\n"
            f"Question: {question}\n"
            "Answer:"
        )

    @torch.inference_mode()
    def generate_answer(self, question: str, evidence: Optional[str] = None) -> str:
        """
        生成答案。
        """
        prompt = self.build_prompt(question, evidence)
        if self.backend == "hf":
            # HF generate 返回完整序列，需要把 prompt 部分切掉，只保留新生成的答案 token。
            inputs = self.tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None if self.temperature == 0 else self.temperature,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
            return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        # OpenAI-compatible 服务侧已经管理模型和设备，本地只拿返回文本。
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return response.choices[0].message.content.strip()
