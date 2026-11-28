from types import SimpleNamespace

import torch

from RIGOR.rigor.generation import core
from rebuttal import repair_preview


class ScriptedBranch:
    draws = []

    def __init__(self, *, user_prompt, settings, **kwargs):
        self.is_clean = user_prompt == "question"
        self.rendered_prompt = user_prompt
        self.settings = settings
        self.generated_ids = []
        self.finished = False

    def make_rng(self):
        return torch.Generator().manual_seed(self.settings.seed)

    def start(self, prefix_ids=None):
        self.generated_ids = list(prefix_ids or [])
        self.finished = False

    def restore_prefix(self, prefix, *, require_logits):
        self.start(prefix)

    def sample(self):
        draw = int(torch.randint(65536, (1,), generator=self.rng).item())
        self.draws.append((self.is_clean, tuple(self.generated_ids), draw))
        return ord("x") if self.is_clean else ord("A") + len(self.generated_ids)

    def forward_token(self, token_id, *, output_attentions=False):
        prior_repairs = self.generated_ids.count(ord("x"))
        trigger = (token_id, prior_repairs) in {(ord("F"), 0), (ord("J"), 1)}
        return SimpleNamespace(attentions=float(trigger))

    def accept(self, token_id, outputs):
        self.generated_ids.append(token_id)

    def step(self):
        token = self.sample()
        self.accept(token, self.forward_token(token))
        return token


def test_previews_use_exact_event_prefix_and_keep_the_rigor_output(monkeypatch):
    tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **kwargs: "".join(map(chr, ids)))
    detector = SimpleNamespace(window_size=3, threshold=0.5, score=lambda scores: scores)
    detector.with_context = lambda indices: detector
    decode = core.DecodeSettings(max_new_tokens=24, seed=42)
    prompts = dict(clean_prompt="question", privileged_prompt="question privileged", privileged_context="privileged")
    monkeypatch.setattr(core, "DecodeBranch", ScriptedBranch)
    monkeypatch.setattr(repair_preview, "DecodeBranch", ScriptedBranch)
    monkeypatch.setattr(core, "substring_token_indices", lambda *args: [0])
    baseline = core.LeakageSafeGenerator(model=None, tokenizer=tokenizer, detector=detector, decode=decode)
    expected = baseline.generate(**prompts, show_progress=False)
    ScriptedBranch.draws.clear()

    result, previews = repair_preview.collect_repair_previews(
        None, tokenizer, detector, decode, **prompts, show_progress=False,
    )

    assert result == expected
    assert [tokenizer.decode(p["before_ids"]) for p in previews] == ["EF", "IJ"]
    assert [tokenizer.decode(p["after_ids"]) for p in previews] == ["xF", "xJ"]
    assert [p["extra_tokens"] for p in previews] == [13, 13]
    assert all(len(p["before_context_ids"]) == len(p["after_context_ids"]) == 13 for p in previews)
    for preview in previews:
        prefix = tuple(preview["prefix_ids"])
        before = prefix + tuple(preview["before_ids"])
        clean_draw = next(draw for clean, ids, draw in ScriptedBranch.draws if clean and ids == prefix)
        before_draw = next(draw for clean, ids, draw in ScriptedBranch.draws if not clean and ids == before)
        assert before_draw == clean_draw
    html = repair_preview.repair_preview_html(previews[0], tokenizer)
    assert "#9b1c1c" in html and "#14532d" in html and "13/13 extra tokens" in html
