import argparse
import io
import os
import sys
import threading
import time
from ctypes import c_int64, c_size_t
from typing import Dict, List

from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
import torch
from huggingface_hub import snapshot_download

import llaisys
from test_utils import llaisys_device

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


RESET = "\x1b[0m"
COLORS = {
    "light_green": "\x1b[92m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "bright_yellow": "\x1b[93m",
    "cyan": "\x1b[36m",
    "light_cyan": "\x1b[96m",
    "magenta": "\x1b[35m",
    "light_magenta": "\x1b[95m",
    "blue": "\x1b[34m",
    "light_blue": "\x1b[94m",
    "red": "\x1b[31m",
    "light_red": "\x1b[91m",
    "white": "\x1b[37m",
    "light_gray": "\x1b[90m",
}


def color_text(text: str, color: str) -> str:
    code = COLORS.get(color)
    if not code:
        return text
    return f"{code}{text}{RESET}"


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_model_path(model_path: str | None):
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    if model_path and os.path.isdir(model_path):
        print(f"Loading model from local path: {model_path}")
        return model_path
    print(f"Loading model from Hugging Face: {model_id}")
    return snapshot_download(model_id)


def _torch_device(torch_device_name: str):
    if torch_device_name in ("cuda", "cpu"):
        return torch.device(torch_device_name)
    if torch_device_name == "nvidia":
        return torch.device("cuda")
    return torch.device("cpu")


def load_hf_model(model_path: str, torch_device_name: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=_torch_device(torch_device_name),
        trust_remote_code=True,
    )
    return model


def load_llaisys_model(model_path: str, device_name: str):
    return llaisys.models.Qwen2(model_path, llaisys_device(device_name))


def format_prompt(messages: List[Dict[str, str]], tokenizer):
    return tokenizer.apply_chat_template(
        conversation=messages,
        add_generation_prompt=True,
        tokenize=False,
    )


def torch_stream_generate(messages, tokenizer, model, max_new_tokens, top_p, top_k, temperature):
    prompt = format_prompt(messages, tokenizer)
    tokenized = tokenizer(prompt, return_tensors="pt")
    inputs = tokenized["input_ids"].to(model.device)
    attention_mask = tokenized.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(inputs)
    else:
        attention_mask = attention_mask.to(model.device)
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    result = {}

    def _run_generate():
        result["output"] = model.generate(
            inputs,
            attention_mask=attention_mask,
            pad_token_id=pad_token_id,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            streamer=streamer,
            return_dict_in_generate=True,
        )

    start_time = time.time()
    thread = threading.Thread(target=_run_generate, daemon=True)
    thread.start()

    first_token_time = None
    output_text = ""
    for text in streamer:
        if first_token_time is None:
            first_token_time = time.time()
        sys.stdout.write(text)
        sys.stdout.flush()
        output_text += text

    thread.join()
    end_time = time.time()

    if first_token_time is None:
        first_token_time = end_time

    sequences = result["output"].sequences
    gen_tokens = sequences[0].tolist()
    num_generated = len(gen_tokens) - inputs.shape[-1]

    ttft = first_token_time - start_time
    tps = num_generated / max(end_time - first_token_time, 1e-9)
    return output_text, ttft, tps


def _llaisys_forward_stream(messages, tokenizer, model, max_new_tokens):
    prompt = format_prompt(messages, tokenizer)
    input_tokens = tokenizer.encode(prompt)

    start_time = time.time()
    cache_len = 0
    logits = model._forward(input_tokens, cache_len)
    next_token = model._argmax(logits)
    first_token_time = time.time()

    generated = []
    output_text = ""

    def _emit(tok):
        nonlocal output_text
        piece = tokenizer.decode([tok], skip_special_tokens=True)
        if piece:
            sys.stdout.write(piece)
            sys.stdout.flush()
            output_text += piece

    generated.append(next_token)
    _emit(next_token)

    if next_token == model._meta.end_token:
        end_time = time.time()
        ttft = first_token_time - start_time
        tps = len(generated) / max(end_time - first_token_time, 1e-9)
        return output_text, ttft, tps

    cache_len = len(input_tokens)
    for _ in range(max_new_tokens - 1):
        logits = model._forward([next_token], cache_len)
        next_token = model._argmax(logits)
        generated.append(next_token)
        cache_len += 1
        _emit(next_token)
        if next_token == model._meta.end_token:
            break

    end_time = time.time()
    ttft = first_token_time - start_time
    tps = len(generated) / max(end_time - first_token_time, 1e-9)
    return output_text, ttft, tps


def _zebra_stream_generate(messages, tokenizer, model, max_new_tokens):
    prompt = format_prompt(messages, tokenizer)
    input_tokens = tokenizer.encode(prompt)

    lib = getattr(llaisys, "LIB_LLAISYS", None)
    if lib is None:
        from llaisys import libllaisys as _libllaisys
        lib = _libllaisys.LIB_LLAISYS
    max_len = len(input_tokens) + max_new_tokens
    kvcache = lib.llaisysQwen2KVCacheCreate(model.model, c_size_t(max_len))

    start_time = time.time()
    ntoken = len(input_tokens)
    token_ids = (c_int64 * ntoken)(*input_tokens)
    next_token = lib.llaisysQwen2ModelInfer(
        model.model, token_ids, c_size_t(ntoken), kvcache, c_size_t(0)
    )
    first_token_time = time.time()

    generated = []
    output_text = ""

    def _emit(tok):
        nonlocal output_text
        piece = tokenizer.decode([int(tok)], skip_special_tokens=True)
        if piece:
            sys.stdout.write(piece)
            sys.stdout.flush()
            output_text += piece

    generated.append(int(next_token))
    _emit(next_token)

    if int(next_token) == int(model.meta.end_token):
        end_time = time.time()
        ttft = first_token_time - start_time
        tps = len(generated) / max(end_time - first_token_time, 1e-9)
        lib.llaisysQwen2KVCacheDestroy(kvcache, c_size_t(model.meta.nlayer))
        return output_text, ttft, tps

    past_len = len(input_tokens)
    for _ in range(max_new_tokens - 1):
        token_ids = (c_int64 * 1)(int(next_token))
        next_token = lib.llaisysQwen2ModelInfer(
            model.model, token_ids, c_size_t(1), kvcache, c_size_t(past_len)
        )
        past_len += 1
        generated.append(int(next_token))
        _emit(next_token)
        if int(next_token) == int(model.meta.end_token):
            break

    end_time = time.time()
    ttft = first_token_time - start_time
    tps = len(generated) / max(end_time - first_token_time, 1e-9)
    lib.llaisysQwen2KVCacheDestroy(kvcache, c_size_t(model.meta.nlayer))
    return output_text, ttft, tps


def llaisys_stream_generate(messages, tokenizer, model, max_new_tokens):
    if hasattr(model, "_forward") and hasattr(model, "_argmax"):
        return _llaisys_forward_stream(messages, tokenizer, model, max_new_tokens)
    return _zebra_stream_generate(messages, tokenizer, model, max_new_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia"])
    parser.add_argument("--backend", default="llaisys", choices=["llaisys", "torch"])
    parser.add_argument("--model", default=None, type=str)
    parser.add_argument("--max_steps", default=128, type=int)
    parser.add_argument("--top_p", default=0.8, type=float)
    parser.add_argument("--top_k", default=50, type=int)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--system", default=None, type=str)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    
    top_p, top_k, temperature = args.top_p, args.top_k, args.temperature
    if args.test:
        top_p, top_k, temperature = 1.0, 1, 1.0

    backend = args.backend
    llaisys_device_name = args.device
    torch_device_name = "cuda" if args.device == "nvidia" else "cpu"

    model_path = resolve_model_path(args.model)
    tokenizer = load_tokenizer(model_path)

    if backend == "torch":
        print(f"Using transformers+torch backend on {torch_device_name}")
        model = load_hf_model(model_path, torch_device_name)
    else:
        print(f"Using llaisys backend on {llaisys_device_name}")
        model = load_llaisys_model(model_path, llaisys_device_name)

    messages: List[Dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print("Enter your prompt (type 'exit' to quit).")
    while True:
        try:
            user_input = input(f"\n{color_text('User>', 'light_green')} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        messages.append({"role": "user", "content": user_input})

        print(color_text("Assistant> ", "light_blue"), end="")
        if backend == "torch":
            reply, ttft, tps = torch_stream_generate(
                messages,
                tokenizer,
                model,
                args.max_steps,
                top_p,
                top_k,
                temperature,
            )
        else:
            reply, ttft, tps = llaisys_stream_generate(
                messages,
                tokenizer,
                model,
                args.max_steps,
            )
        stats = f"[TTFT {ttft:.3f}s | TPS {tps:.2f} tok/s]"
        print(f"\n{color_text(stats, 'yellow')}")
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
