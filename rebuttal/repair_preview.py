"""Collect paired excerpts at the points where RIGOR rolls back generation."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from os.path import commonprefix

from torch import Tensor
from tqdm.auto import tqdm

from RIGOR.rigor.generation.core import DecodeBranch, LeakageSafeGenerator


@dataclass
class RepairSnapshot:
    prefix_ids: list[int]
    event: dict
    rng_state: Tensor | None


class PreviewGenerator(LeakageSafeGenerator):
    def __init__(self, *, max_events=None, **kwargs):
        super().__init__(**kwargs)
        self.max_events = max_events

    def begin(self):
        super().begin()
        self.snapshots: list[RepairSnapshot] = []

    def start_repair(self, candidate_id, detector_score):
        capture = self.max_events is None or len(self.snapshots) < self.max_events
        if capture:
            start_index = self._repair_start_index(len(self.output_ids()))
            prefix_ids = self.output_ids()[:start_index]
            rng_state = self.privileged.rng.get_state() if self.decode.do_sample else None
        super().start_repair(candidate_id, detector_score)
        if capture:
            self.snapshots.append(RepairSnapshot(prefix_ids, self.repair_events[-1], rng_state))


def _continue_before(model, tokenizer, privileged_prompt, decode, snapshot, extra_tokens):
    prefix_ids = snapshot.prefix_ids + snapshot.event["removed_token_ids"]
    if not extra_tokens or prefix_ids[-1] == tokenizer.eos_token_id:
        return []
    branch = DecodeBranch(model=model, tokenizer=tokenizer, user_prompt=privileged_prompt, settings=decode)
    branch.rng = branch.make_rng()
    if snapshot.rng_state is not None:
        branch.rng.set_state(snapshot.rng_state)
    branch.start(prefix_ids)
    for _ in range(extra_tokens):
        if branch.finished:
            break
        branch.step()
    return branch.generated_ids[len(prefix_ids):]


def collect_repair_previews(
    model, tokenizer, detector, decode, *, clean_prompt, privileged_prompt, privileged_context,
    extra_tokens=None, prefix_tokens=40, max_events=None, show_progress=True,
):
    """Return the actual RIGOR result and short continuations for captured repairs."""
    if extra_tokens is None:
        extra_tokens = detector.window_size + 10
    if min(extra_tokens, prefix_tokens) < 0 or (max_events is not None and max_events < 0):
        raise ValueError("Preview sizes must be nonnegative.")

    generator = PreviewGenerator(
        model=model, tokenizer=tokenizer, detector=detector, decode=decode, max_events=max_events,
    )
    result = generator.generate(clean_prompt, privileged_prompt, privileged_context, show_progress=show_progress)
    snapshots = generator.snapshots
    del generator

    fixed_ids = result["token_ids"]
    previews = []
    for index, snapshot in enumerate(tqdm(snapshots, desc="Generating before previews", disable=not show_progress), 1):
        event = snapshot.event
        start = event["start_index"]
        end = event["detected_index"] + 1
        replacement = event["replacement_token_ids"]
        if fixed_ids[:start + len(replacement)] != snapshot.prefix_ids + replacement:
            raise RuntimeError(f"Repair {index} did not survive in the final output.")

        previews.append({
            "number": index,
            "event": event,
            "prefix_ids": snapshot.prefix_ids[max(0, start - prefix_tokens):],
            "before_ids": event["removed_token_ids"],
            "before_context_ids": _continue_before(model, tokenizer, privileged_prompt, decode, snapshot, extra_tokens),
            "after_ids": fixed_ids[start:end],
            "after_context_ids": fixed_ids[end:end + extra_tokens],
            "extra_tokens": extra_tokens,
        })
    return result, previews


def _highlight(tokenizer, prefix_ids, span_ids, context_ids, color, background):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    text = decode(prefix_ids + span_ids + context_ids)
    start = len(commonprefix((decode(prefix_ids), text)))
    if not span_ids:
        return escape(text)
    # Compare decoded boundaries in context so a split byte token stays readable.
    through_span = decode(prefix_ids + span_ids)
    end = len(commonprefix((through_span, text)))
    if end < len(text) and end < len(through_span):
        end = max(start, len(text) - len(commonprefix((decode(context_ids)[::-1], text[::-1]))))
    highlight = escape(text[start:end]) or "(special token)"
    return (
        escape(text[:start])
        + f'<mark style="color:{color};background:{background};font-weight:600">{highlight}</mark>'
        + escape(text[end:])
    )


def repair_preview_html(preview, tokenizer):
    """Render one repair with the modified region colored and extra context uncolored."""
    event = preview["event"]
    count = preview["extra_tokens"]
    panels = []
    for side, title, color, background in (
        ("before", "Before repair: rejected privileged proposal", "#9b1c1c", "#fde8e8"),
        ("after", "After repair: actual RIGOR output", "#14532d", "#dcfce7"),
    ):
        context = preview[f"{side}_context_ids"]
        rendered = _highlight(tokenizer, preview["prefix_ids"], preview[f"{side}_ids"], context, color, background)
        panels.append(
            f"<h4>{title}</h4>"
            f'<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65">{rendered}</div>'
            f"<small>{len(context)}/{count} extra tokens after the original detection index</small>"
        )
    return (
        f'<section style="margin:18px 0;padding:12px 16px;border:1px solid #9ca3af">'
        f'<h3>Repair {preview["number"]}</h3>'
        f'<p>Detected token {event["detected_index"]} &middot; Rollback token {event["start_index"]} &middot; '
        f'Score {event["detector_score"]:.4f}</p>{"".join(panels)}</section>'
    )
