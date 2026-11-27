from types import SimpleNamespace

import pytest
import torch

from RIGOR.rigor.generation.core import AttentionLeakageDetector, DecodeSettings
from RIGOR.rigor.generation.generate import generate_rows, read_jsonl, write_jsonl
from rebuttal import batching, lexical_batching
from rebuttal.generate_answer_blind import AnswerBlindSwitchGenerator
from rebuttal.generate_lexical import LexicalRepairGenerator
from rebuttal.lexical_detector import LexicalLeakageDetector, LexicalMatch


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 200

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "|"

    def __call__(self, text, *, return_tensors=None, return_offsets_mapping=False, **kwargs):
        if return_offsets_mapping:
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}
        return {"input_ids": torch.tensor([[ord(char) for char in text]])}

    def decode(self, ids, **kwargs):
        return "".join(chr(token) for token in ids)


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128,
    )
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config).eval()


def test_qwen3_batches_preserve_independent_switches(monkeypatch):
    generator = AnswerBlindSwitchGenerator(
        model=tiny_qwen3(), tokenizer=CharacterTokenizer(),
        decode=DecodeSettings(max_new_tokens=7, seed=42, top_k=5, top_p=0.9),
        detector=AttentionLeakageDetector.from_config({
            "heads": [{"layer": 1, "head": 0}], "threshold": 0.5, "window_size": 3,
        }),
    )
    monkeypatch.setattr(batching, "PREFILL_CHUNK_TOKENS", 4)
    original_score = AttentionLeakageDetector.score
    scores = {}

    def scripted_score(self, attentions, batch_index=0):
        after_context = attentions[0].shape[-1] - self.context_token_indices[-1] - 1
        scores[len(self.context_token_indices), after_context] = original_score(self, attentions, batch_index)
        onset = {1: 3, 2: 5, 3: 100}
        return float(after_context == onset[len(self.context_token_indices)])

    monkeypatch.setattr(AttentionLeakageDetector, "score", scripted_score)
    prompts = [
        {"clean_prompt": question, "privileged_prompt": question + context, "privileged_context": context}
        for question, context in [("Q", "!"), ("Much longer question", "??"), ("Third question", "###")]
    ]
    serial = [generator.generate(**prompt, show_progress=False, include_unfixed=True) for prompt in prompts]
    serial_scores, scores = scores, {}
    batched = generator.generate_batch(prompts, include_unfixed=True)

    assert batched == serial
    assert scores.keys() == serial_scores.keys()
    torch.testing.assert_close(
        torch.tensor(list(scores.values())), torch.tensor([serial_scores[key] for key in scores]),
    )
    assert [row["repair_events"][0]["start_index"] for row in batched[:2]] == [0, 2]
    assert batched[2]["repair_events"] == []


@pytest.mark.parametrize("cache_slack", [512, 2])
def test_lexical_batch_repeated_rollback_matches_serial(monkeypatch, cache_slack):
    model = tiny_qwen3()
    detector = LexicalLeakageDetector(["unused marker"])
    generator = LexicalRepairGenerator(
        model=model, tokenizer=CharacterTokenizer(), detector=detector,
        decode=DecodeSettings(max_new_tokens=1, seed=42, top_k=5, top_p=0.9),
    )
    options = [
        {"clean_prompt": q, "privileged_prompt": q + "!", "privileged_context": "!"}
        for q in ("Q", "Much longer question", "Third prompt", "Other?")
    ]
    first_tokens = [generator.generate(**prompt, show_progress=False)["token_ids"][0] for prompt in options]
    trigger_token = first_tokens[0]
    stable_index = next(i for i, token in enumerate(first_tokens) if token != trigger_token)
    prompts = [options[0], options[stable_index]]

    def scripted_match(tokenizer, ids, candidate):
        if len(ids) in {4, 6} and ids[0] == trigger_token:
            return LexicalMatch(len(ids) - 2, "scripted lexical hit")
        return None

    monkeypatch.setattr(detector, "match_candidate", scripted_match)
    monkeypatch.setattr(lexical_batching, "MAX_EXTRA_CACHE_COLUMNS", cache_slack)
    generator.decode.max_new_tokens = 8
    serial = [generator.generate(**prompt, include_unfixed=True, show_progress=False) for prompt in prompts]

    prefills = []
    prefill_rows = lexical_batching._prefill_rows

    def record_prefill(generator, rows, *args):
        prefills.append(len(rows))
        return prefill_rows(generator, rows, *args)

    monkeypatch.setattr(lexical_batching, "_prefill_rows", record_prefill)
    forwards = []

    def record_forward(module, args, kwargs):
        forwards.append((kwargs["input_ids"].shape, kwargs["attention_mask"].clone()))

    handle = model.register_forward_pre_hook(record_forward, with_kwargs=True)
    try:
        batched = generator.generate_batch(prompts, include_unfixed=True)
    finally:
        handle.remove()

    assert batched == serial
    assert len(batched[0]["repair_events"]) > 1
    assert batched[1]["repair_events"] == []
    assert any(shape == (2, 1) for shape, _ in forwards)
    if cache_slack == 512:
        assert prefills == [2]
        assert any((mask[:, 1:].diff(dim=1) < 0).any() for _, mask in forwards)
    else:
        assert len(prefills) > 1


@pytest.mark.parametrize("batch_size", [1, 2])
def test_baselines_write_generated_trace_in_text(tmp_path, batch_size):
    model = tiny_qwen3()
    tokenizer = CharacterTokenizer()
    settings = DecodeSettings(max_new_tokens=4, do_sample=False)
    args = SimpleNamespace(input_format="auto", question_field="question", answer_field="ground_truth", include_unfixed=False)
    jobs = [(i, {"question": f"Question {i}", "ground_truth": "4", "text": "old trace"}) for i in range(batch_size)]
    generators = [
        LexicalRepairGenerator(
            model=model, tokenizer=tokenizer, decode=settings,
            detector=LexicalLeakageDetector(["unused marker"]),
        ),
        AnswerBlindSwitchGenerator(
            model=model, tokenizer=tokenizer, decode=settings,
            detector=AttentionLeakageDetector.from_config({
                "heads": [{"layer": 0, "head": 0}], "threshold": 2.0, "window_size": 1,
            }),
        ),
    ]

    output_keys = []
    for generator in generators:
        output = tmp_path / f"{type(generator).__name__}.jsonl"
        for row in generate_rows(generator, args, jobs):
            write_jsonl(output, row)
        rows = list(read_jsonl(output))
        assert len(rows) == batch_size
        for row in rows:
            assert row["text"] == row["fixed"]["text"] == tokenizer.decode(row["token_ids"])
            assert row["text"] != "old trace"
        output_keys.append([row.keys() for row in rows])
    assert output_keys[0] == output_keys[1]
