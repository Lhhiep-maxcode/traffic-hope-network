"""Run the baselines' completion calls locally with Transformers."""

from types import SimpleNamespace

import torch
from transformers import GenerationConfig

from RIGOR.rigor.generation.core import model_device


def split_thinking(tokenizer, ids, prompt):
    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=True)

    def tag_index(tag):
        token_id = tokenizer.convert_tokens_to_ids(tag)
        if token_id is not None and tokenizer.convert_ids_to_tokens(token_id) == tag:
            if token_id in ids:
                return ids.index(token_id)
        return None

    opened = tag_index("<think>")
    closed = tag_index("</think>")
    if closed is not None:
        start = opened + 1 if opened is not None and opened < closed else 0
        return decode(ids[closed + 1 :]), decode(ids[start:closed]).strip() or None

    text = decode(ids)
    if "</think>" in text:
        reasoning, content = text.split("</think>", 1)
        return content, reasoning.removeprefix("<think>").strip() or None
    if opened is not None:
        return "", decode(ids[opened + 1 :]).strip() or None
    if "<think>" in text or prompt.rstrip().endswith("<think>"):
        return "", text.split("<think>", 1)[-1].strip() or None
    return text, None


class TransformersCompletion:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
        self.completions = SimpleNamespace(create=self.completion_create)

    async def chat_create(self, *, model, messages, max_tokens, temperature, top_p=1.0, top_k=0, extra_body=None):
        extra = extra_body or {}
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **extra.get("chat_template_kwargs", {}),
        )
        ids, reason = self.generate(prompt, max_tokens, temperature, top_p, extra.get("top_k", top_k))
        content, reasoning = split_thinking(self.tokenizer, ids, prompt)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, reasoning=reasoning), finish_reason=reason,
        )])

    async def completion_create(self, *, model, prompt, max_tokens, temperature, top_p, extra_body=None):
        ids, reason = self.generate(prompt, max_tokens, temperature, top_p, (extra_body or {}).get("top_k", 0))
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return SimpleNamespace(choices=[SimpleNamespace(text=text, finish_reason=reason)])

    @torch.inference_mode()
    def generate(self, prompt, max_tokens, temperature, top_p, top_k):
        info = {}
        self.calls.append(info)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        device = model_device(self.model)
        inputs = {name: encoded[name].to(device) for name in ("input_ids", "attention_mask") if name in encoded}
        prompt_length = inputs["input_ids"].shape[-1]
        info["prompt_tokens"] = prompt_length
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            eos_id = self.model.generation_config.eos_token_id
        eos_ids = [eos_id] if isinstance(eos_id, int) else (eos_id or [])
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None and eos_ids:
            pad_id = eos_ids[0]
        config = GenerationConfig(
            max_new_tokens=max_tokens, use_cache=True, do_sample=temperature > 0,
            eos_token_id=eos_id, pad_token_id=pad_id,
        )
        if config.do_sample:
            config.temperature, config.top_p, config.top_k = temperature, top_p, top_k
        output = self.model.generate(**inputs, generation_config=config)
        ids = output[0, prompt_length:].tolist()
        reason = "stop" if ids and ids[-1] in eos_ids else "length"
        info.update(completion_tokens=len(ids), finish_reason=reason)
        return ids, reason
