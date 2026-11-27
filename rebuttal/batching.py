"""Batched Qwen3 decoding for the permanent answer-blind switch baseline."""

from dataclasses import dataclass, field

import torch

from RIGOR.rigor.generation.core import (
    DecodeBranch,
    model_device,
    sample_from_logits,
    substring_token_indices,
)


PREFILL_CHUNK_TOKENS = 512


@dataclass
class _Sample:
    prompt: dict
    ids: list[int] = field(default_factory=list)
    rng: torch.Generator | None = None
    repair_event: dict | None = None


def _prefill(model, device, prefixes, pad_id, mask, logit_kwargs):
    width = max(map(len, prefixes))
    tokens = torch.tensor(
        [[pad_id] * (width - len(prefix)) + prefix for prefix in prefixes],
        device=device,
    )
    for row, prefix in enumerate(prefixes):
        mask[row, :width - len(prefix)] = 0
    positions = mask[:, :width].cumsum(-1).sub_(1).clamp_min_(0)
    cache = None
    for start in range(0, width, PREFILL_CHUNK_TOKENS):
        end = min(start + PREFILL_CHUNK_TOKENS, width)
        outputs = model(
            input_ids=tokens[:, start:end],
            attention_mask=mask[:, :end],
            position_ids=positions[:, start:end],
            past_key_values=cache,
            use_cache=True,
            output_attentions=False,
            return_dict=True,
            **logit_kwargs,
        )
        cache = outputs.past_key_values
    return outputs.logits[:, -1, :], cache


def _decode_stage(generator, samples, *, privileged):
    if not samples or generator.decode.max_new_tokens <= 0:
        return
    settings = generator.decode
    model, tokenizer = generator.model, generator.tokenizer
    device = torch.device(model_device(model))
    prompt_key = "privileged_prompt" if privileged else "clean_prompt"
    branches = [
        DecodeBranch(model=model, tokenizer=tokenizer, user_prompt=sample.prompt[prompt_key], settings=settings)
        for sample in samples
    ]
    prefixes = [branch.prompt_ids().tolist() + sample.ids for branch, sample in zip(branches, samples)]
    width = max(map(len, prefixes))
    detectors = []
    if privileged:
        for branch, sample, prefix in zip(branches, samples, prefixes):
            sample.rng = branch.make_rng()
            indices = substring_token_indices(tokenizer, branch.rendered_prompt, sample.prompt["privileged_context"])
            detectors.append(generator.detector.with_context([width - len(prefix) + i for i in indices]))

    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    pad = pad if pad is not None else (eos if eos is not None else 0)
    logit_kwargs = branches[0].last_logit_kwargs()
    mask = torch.ones((len(samples), width + settings.max_new_tokens), dtype=torch.long, device=device)
    positions = torch.tensor([len(prefix) for prefix in prefixes], device=device)
    logits, cache = _prefill(model, device, prefixes, pad, mask, logit_kwargs)

    while samples:
        token_ids = torch.cat([
            sample_from_logits(
                logits[row:row + 1], rng=sample.rng, do_sample=settings.do_sample,
                temperature=settings.temperature, top_k=settings.top_k, top_p=settings.top_p,
                return_tensor=True,
            )
            for row, sample in enumerate(samples)
        ])
        width += 1
        outputs = model(
            input_ids=token_ids,
            attention_mask=mask[:, :width],
            position_ids=positions[:, None],
            past_key_values=cache,
            use_cache=True,
            output_attentions=privileged,
            return_dict=True,
            **logit_kwargs,
        )
        keep = []
        for row, (sample, token) in enumerate(zip(samples, token_ids.flatten().tolist())):
            if privileged:
                score = detectors[row].score(outputs.attentions, batch_index=row)
                if generator.detected_leakage(score):
                    detected = len(sample.ids)
                    # Before the first trigger, only the trailing rollback window is provisional.
                    start = max(0, detected - generator.backtrack_tokens)
                    sample.repair_event = generator._repair_event(detected, start, score, sample.ids[start:] + [token])
                    del sample.ids[start:]
                    continue

            if not privileged and not sample.repair_event["replacement_token_ids"]:
                generator._record_replacement(sample.repair_event, token, len(sample.ids))
            sample.ids.append(token)
            if token != eos and len(sample.ids) < settings.max_new_tokens:
                keep.append(row)

        if not keep:
            break
        logits, cache = outputs.logits[:, -1, :], outputs.past_key_values
        del outputs
        positions.add_(1)
        if len(keep) != len(samples):
            rows = torch.tensor(keep, device=device)
            cache.batch_select_indices(rows)
            logits = logits.index_select(0, rows)
            mask = mask.index_select(0, rows)
            positions = positions.index_select(0, rows)
            samples = [samples[row] for row in keep]
            if privileged:
                detectors = [detectors[row] for row in keep]


def validate_batch_model(generator):
    model = generator.model
    if model.config.model_type != "qwen3" or getattr(model.config, "use_sliding_window", False):
        raise ValueError("Batched decoding requires a full-attention Qwen3 model. Use --batch-size 1 for other models.")
    device = torch.device(model_device(model))
    if any(param.device != device for param in model.parameters()):
        raise ValueError("Batched decoding needs one device per model. Use --workers or set --device cuda:0.")


@torch.inference_mode()
def generate_answer_blind_batch(generator, prompts, *, include_unfixed=False):
    validate_batch_model(generator)
    model = generator.model
    samples = [_Sample(prompt) for prompt in prompts]
    _decode_stage(generator, samples, privileged=True)
    _decode_stage(generator, [sample for sample in samples if sample.repair_event], privileged=False)

    results = []
    for sample in samples:
        fixed = {"text": generator.tokenizer.decode(sample.ids, skip_special_tokens=True), "token_ids": sample.ids}
        unfixed = None
        if include_unfixed:
            unfixed = DecodeBranch(
                model=model, tokenizer=generator.tokenizer, user_prompt=sample.prompt["privileged_prompt"],
                settings=generator.decode,
            ).generate()
        results.append({
            **fixed, "fixed": fixed, "unfixed": unfixed,
            "repair_events": [sample.repair_event] if sample.repair_event else [],
        })
    return results
