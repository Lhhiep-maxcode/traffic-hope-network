import torch

from RIGOR.rigor.generation.core import AttentionLeakageDetector, DecodeSettings
from rebuttal import batching
from rebuttal.generate_answer_blind import AnswerBlindSwitchGenerator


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


def test_qwen3_batches_preserve_independent_switches(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128,
    )
    config._attn_implementation = "eager"
    generator = AnswerBlindSwitchGenerator(
        model=Qwen3ForCausalLM(config).eval(), tokenizer=CharacterTokenizer(),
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
