import os
import sys
import re
from typing import List, Dict, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import logging

# =========================
# 环境配置
# =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
logging.set_verbosity_error()

MODEL_PATH = "/home/being/code/xudu/GraphRAG-R1/models/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "你是一个中文问答助手。\n"
    "请只回答用户本轮提出的问题。\n"
    "不要输出角色名，不要续写对话历史，不要模拟“你:”“用户:”“助手:”这样的多轮对话文本。\n"
    "不要自行补充下一轮提问，不要生成与当前问题无关的示例对话。\n"
    "回答尽量简洁、直接、准确。\n"
    "如果用户询问实时信息而你无法确定，请明确说明限制，不要编造。"
)

# =========================
# 可调参数
# =========================
MAX_HISTORY_TURNS = 6  # 保留最近 6 轮 user/assistant
GEN_CONFIG = {
    "max_new_tokens": 128,
    "do_sample": False,
    "repetition_penalty": 1.10,
    "no_repeat_ngram_size": 4,
    "use_cache": True,
}

EXIT_COMMANDS = {"exit", "quit", "退出"}
CLEAR_COMMANDS = {"clear", "清空"}


# =========================
# 工具函数
# =========================
def sanitize_response(text: str) -> str:
    if not text:
        return ""

    text = text.strip()

    # 去掉可能出现的特殊标记残留
    text = text.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

    # 截断明显的角色续写
    parts = re.split(
        r"\n\s*(?:你|用户|助手|User|USER|Assistant|assistant)\s*[:：]",
        text,
        maxsplit=1
    )
    text = parts[0].strip()

    # 压缩过多空行
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text


def get_model_input_device(model) -> torch.device:
    
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_terminators(tokenizer) -> Optional[List[int]]:
    """构造生成终止 token 列表。"""
    terminators = []

    if tokenizer.eos_token_id is not None:
        terminators.append(tokenizer.eos_token_id)

    try:
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0:
            terminators.append(im_end_id)
    except Exception:
        pass

    terminators = list(set(terminators))
    return terminators if terminators else None


def trim_history(history: List[Dict[str, str]], max_turns: int = MAX_HISTORY_TURNS) -> List[Dict[str, str]]:
    """
    保留 system + 最近若干轮 user/assistant。
    每轮通常是两条：user + assistant。
    """
    if not history:
        return history

    system_msg = history[0] if history[0].get("role") == "system" else None
    rest = history[1:] if system_msg else history

    # 最近 max_turns 轮，大约 2 * max_turns 条消息
    rest = rest[-(2 * max_turns):]

    return [system_msg] + rest if system_msg else rest


def ensure_system_prompt(history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    """确保历史中包含 system prompt。"""
    if history is None:
        history = []

    if not history or history[0].get("role") != "system":
        history = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    return history


# =========================
# 模型加载
# =========================
def load_model() -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    print("正在加载模型...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }

        # 某些环境可手动开启更快 attention，实现不兼容时会报错，所以默认不强开
        # model_kwargs["attn_implementation"] = "flash_attention_2"

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            **model_kwargs
        )

        model.eval()

        print("✓ 模型加载成功！")
        return model, tokenizer

    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)


# =========================
# 生成逻辑
# =========================
def _generate_from_messages(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
) -> str:
    """根据 messages 生成回复。"""
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    input_device = get_model_input_device(model)
    input_ids = input_ids.to(input_device)
    input_length = input_ids.shape[1]

    terminators = build_terminators(tokenizer)

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=terminators,
            **GEN_CONFIG
        )

    output_ids = generated_ids[0][input_length:]
    generated_text = tokenizer.decode(
        output_ids,
        skip_special_tokens=True
    ).strip()

    generated_text = sanitize_response(generated_text)

    if not generated_text:
        generated_text = "我没有生成有效回复，请换个问法再试一次。"

    return generated_text


def chat_single_turn(model, tokenizer, user_message: str) -> str:
    """单轮对话：不保留历史。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    return _generate_from_messages(model, tokenizer, messages)


def chat_with_history(
    model,
    tokenizer,
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None
) -> Tuple[str, List[Dict[str, str]]]:
    """多轮对话：保留并返回历史。"""
    history = ensure_system_prompt(history)
    history = trim_history(history)

    history.append({"role": "user", "content": user_message})
    response = _generate_from_messages(model, tokenizer, history)
    history.append({"role": "assistant", "content": response})

    history = trim_history(history)
    return response, history


def chat(model, tokenizer, user_message: str, history=None):
    """兼容旧调用：等价于 chat_with_history。"""
    return chat_with_history(model, tokenizer, user_message, history)


# =========================
# 主程序
# =========================
def main():
    model, tokenizer = load_model()

    print("\n" + "=" * 50)
    print("Qwen2.5-7B 本地对话助手（优化版）")
    print("=" * 50)
    print("输入 'exit' 或 'quit' 退出对话")
    print("输入 'clear' 清空对话历史")
    print("=" * 50 + "\n")

    history: List[Dict[str, str]] = []

    while True:
        try:
            user_input = input("你: ").strip()

            if not user_input:
                continue

            if user_input.lower() in EXIT_COMMANDS:
                print("再见！")
                break

            if user_input.lower() in CLEAR_COMMANDS:
                history = []
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                print("✓ 对话历史已清空\n")
                continue

            print("\n助手: ", end="", flush=True)
            response, history = chat(model, tokenizer, user_input, history)
            print(response)
            print()

        except KeyboardInterrupt:
            print("\n\n再见！")
            break

        except torch.cuda.OutOfMemoryError:
            print("\n✗ 显存不足：请尝试清空历史、减小 max_new_tokens，或使用更小模型。\n")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"\n✗ 出错: {e}\n")


if __name__ == "__main__":
    main()