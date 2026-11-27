"""Batch privileged Qwen3 forwards while repairing each lexical hit independently."""

from dataclasses import dataclass, field

import torch

from RIGOR.rigor.generation.core import DecodeBranch, model_device, sample_from_logits

from .batching import _prefill, validate_batch_model


MAX_EXTRA_CACHE_COLUMNS = 512


@dataclass
class _Row:
    privileged: DecodeBranch
    clean: DecodeBranch
    ids: list[int] = field(default_factory=list)
    columns: list[int] = field(default_factory=list)
    repairs: list[dict] = field(default_factory=list)

    @property
    def logical_length(self):
        return self.privileged.prompt_ids().numel() + len(self.ids)


def _prefill_rows(generator, rows, device, pad_id, logit_kwargs):
    prefixes = [row.privileged.prompt_ids().tolist() + row.ids for row in rows]
    width = max(map(len, prefixes))
    capacity = width + generator.decode.max_new_tokens + MAX_EXTRA_CACHE_COLUMNS
    mask = torch.ones((len(rows), capacity), dtype=torch.long, device=device)
    logits, cache = _prefill(generator.model, device, prefixes, pad_id, mask, logit_kwargs)
    for row in rows:
        row.columns = list(range(width - len(row.ids), width))
    return logits, cache, mask, width


def _repair_candidate(generator, row, candidate, match, mask_row, width):
    start = generator._lexical_rollback_start(match, row.clean)
    event = generator._repair_event(len(row.ids), start, 1.0, row.ids[start:] + [candidate])
    event["lexical_match"] = match.text
    if start < len(row.ids):
        # The physical cache retains these keys, but this row can no longer attend to them.
        mask_row[row.columns[start]:width] = 0
        del row.ids[start:]
        del row.columns[start:]
    row.clean.restore_prefix(row.ids, require_logits=True)
    replacement = row.clean.step()
    generator._record_replacement(event, replacement, start)
    row.repairs.append(event)
    return replacement


def _decode(generator, rows):
    settings = generator.decode
    model = generator.model
    tokenizer = generator.tokenizer
    device = torch.device(model_device(model))
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    pad = pad if pad is not None else (eos if eos is not None else 0)
    logit_kwargs = rows[0].privileged.last_logit_kwargs()
    logits, cache, mask, width = _prefill_rows(generator, rows, device, pad, logit_kwargs)

    while rows:
        candidates = torch.cat([
            sample_from_logits(
                logits[i:i + 1], rng=row.clean.rng, do_sample=settings.do_sample,
                temperature=settings.temperature, top_k=settings.top_k, top_p=settings.top_p,
                return_tensor=True,
            )
            for i, row in enumerate(rows)
        ]).flatten().tolist()

        keep, next_tokens = [], []
        for i, (row, candidate) in enumerate(zip(rows, candidates, strict=True)):
            match = generator.detector.match_candidate(tokenizer, row.ids, candidate)
            if match is not None:
                candidate = _repair_candidate(generator, row, candidate, match, mask[i], width)
            row.ids.append(candidate)
            row.columns.append(width)
            if candidate != eos and len(row.ids) < settings.max_new_tokens:
                keep.append(i)
                next_tokens.append(candidate)
            else:
                row.clean.past_key_values = None
                row.clean.next_logits = None

        if not keep:
            break
        longest_live = max(rows[i].logical_length for i in keep)
        if width + 1 - longest_live >= MAX_EXTRA_CACHE_COLUMNS:
            rows = [rows[i] for i in keep]
            del cache, logits, mask
            logits, cache, mask, width = _prefill_rows(generator, rows, device, pad, logit_kwargs)
            continue

        if len(keep) != len(rows):
            rows = [rows[i] for i in keep]
            indices = torch.tensor(keep, device=device)
            cache.batch_select_indices(indices)
            mask = mask.index_select(0, indices)
        width += 1
        # Rotary positions count accepted tokens; cache slots also include the masked holes.
        positions = [row.logical_length - 1 for row in rows]
        outputs = model(
            input_ids=torch.tensor(next_tokens, device=device)[:, None],
            attention_mask=mask[:, :width],
            position_ids=torch.tensor(positions, device=device)[:, None],
            past_key_values=cache,
            use_cache=True,
            output_attentions=False,
            return_dict=True,
            **logit_kwargs,
        )
        logits, cache = outputs.logits[:, -1, :], outputs.past_key_values
        del outputs


@torch.inference_mode()
def generate_lexical_batch(generator, prompts, *, include_unfixed=False):
    validate_batch_model(generator)
    rows = []
    for prompt in prompts:
        privileged = DecodeBranch(
            model=generator.model, tokenizer=generator.tokenizer,
            user_prompt=prompt["privileged_prompt"], settings=generator.decode,
        )
        clean = DecodeBranch(
            model=generator.model, tokenizer=generator.tokenizer,
            user_prompt=prompt["clean_prompt"], settings=generator.decode,
            rng=privileged.make_rng(),
        )
        rows.append(_Row(privileged, clean))

    if rows and generator.decode.max_new_tokens > 0:
        _decode(generator, rows)

    results = []
    for row in rows:
        fixed = {"text": generator.tokenizer.decode(row.ids, skip_special_tokens=True), "token_ids": row.ids}
        unfixed = row.privileged.generate() if include_unfixed else None
        results.append({**fixed, "fixed": fixed, "unfixed": unfixed, "repair_events": row.repairs})
    return results
