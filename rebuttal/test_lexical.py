import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from RIGOR.rigor.generation import core
from rebuttal.generate_lexical import LexicalRepairGenerator
from rebuttal.lexical_detector import LexicalLeakageDetector, learn_rules


@pytest.mark.parametrize(
    "file_domain,key_domain,text,expected",
    [
        ("math", "math", "Then THE GIVEN ANSWER IS", "THE GIVEN ANSWER IS"),
        ("math", "math", "The answer is supposed to be", "The answer is supposed to be"),
        ("math", "math", "The answer is 27.8, as given", "The answer is 27.8, as given"),
        ("multihop", "multihop-reasoning", "The user mentioned that the answer is", "The user mentioned that the answer is"),
        ("multihop", "multihop-reasoning", "This also aligns with the ground-truth answer", "aligns with the ground-truth answer"),
    ],
)
def test_regex_matches_the_attribution_online(file_domain, key_domain, text, expected):
    config = Path(__file__).parent / "examples" / f"lexical_regex_qwen3_14b_{file_domain}.json"
    detector = LexicalLeakageDetector.from_file(config, f"Qwen3-14B-{key_domain}")
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(chr, ids)))
    match = detector.match_candidate(tokenizer, list(map(ord, text[:-1])), ord(text[-1]))
    assert (match.start_token, match.text) == (text.index(expected), expected)

    for normal in ("To verify this", "The answer is 72", "The question says the age is 14"):
        assert detector.pattern.search(normal) is None


def test_learns_answer_cues_and_filters_generic_phrases(tmp_path):
    rows = [
        {"response": "The given answer is 77. Verify this.", "leakage_spans": ["The given answer is 77", "Verify this"]},
        {"response": "Verify this by a direct calculation. Verify this again.", "leakage_spans": []},
    ]
    path = tmp_path / "calibrate.jsonl"
    path.write_text("\n".join(json.dumps({**row, "domain": "math", "generation_model": "toy"}) for row in rows))
    rules = learn_rules(path, min_precision=0.5)["toy-math"]["rules"]
    phrases = {rule["phrase"] for rule in rules}
    assert "the given answer is" in phrases
    assert "verify this" not in phrases

    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(chr, ids)))
    detector = LexicalLeakageDetector(phrases)
    text = "We check. THE  GIVEN ANSWER IS"
    match = detector.match_candidate(tokenizer, list(map(ord, text[:-1])), ord(text[-1]))
    assert (match.start_token, match.text) == (10, "THE  GIVEN ANSWER IS")
    assert detector.match_candidate(tokenizer, list(map(ord, text)), ord(" ")) is None


def test_repeated_lexical_repair_returns_to_privileged(monkeypatch):
    tokens = {
        0: "", 1: "Intro. ", 2: "The", 3: " given", 4: " answer",
        5: " calculation", 6: ". The", 7: "We", 8: " finish.",
    }
    privileged_tokens = {
        (): 1, (1,): 2, (1, 2): 3, (1, 2, 3): 4,
        (1, 2, 5): 6, (1, 2, 5, 6): 3, (1, 2, 5, 6, 3): 4,
        (1, 2, 5, 7): 8, (1, 2, 5, 7, 8): 0,
    }
    clean_tokens = {(1,): 2, (1, 2): 5, (1, 2, 5): 7}
    sampled_from = []

    class Branch:
        def __init__(self, *, user_prompt, **kwargs):
            self.is_clean = user_prompt == "question"
            self.generated_ids = []
            self.finished = False

        def make_rng(self):
            return None

        def start(self):
            pass

        def restore_prefix(self, prefix, *, require_logits):
            self.generated_ids = list(prefix)

        def sample(self):
            sampled_from.append("clean" if self.is_clean else "privileged")
            script = clean_tokens if self.is_clean else privileged_tokens
            return script[tuple(self.generated_ids)]

        def forward_token(self, token_id, *, output_attentions=False):
            assert not output_attentions

        def accept(self, token_id, outputs):
            self.generated_ids.append(token_id)
            self.finished = token_id == 0

    monkeypatch.setattr(core, "DecodeBranch", Branch)
    generator = LexicalRepairGenerator(
        model=None, tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: "".join(tokens[i] for i in ids)),
        detector=LexicalLeakageDetector(["the given answer"]),
    )
    result = generator.generate("question", "question with answer", "with answer", show_progress=False)
    assert result["token_ids"] == [1, 2, 5, 7, 8, 0]
    assert [event["start_index"] for event in result["repair_events"]] == [1, 2, 3]
    assert all(event["lexical_match"] == "The given answer" for event in result["repair_events"])
    clean_steps = [i for i, branch in enumerate(sampled_from) if branch == "clean"]
    assert len(clean_steps) == 3
    assert all(sampled_from[i + 1] == "privileged" for i in clean_steps)
