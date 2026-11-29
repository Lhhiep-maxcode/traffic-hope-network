import asyncio
import csv
import json
import sys
from types import SimpleNamespace

import torch

from rebuttal import measure_generation_cost as cost
from rebuttal.gpu_memory import GIB, MemoryWindow
from rebuttal.transformers_completion import split_thinking


def test_reported_gpu_peak_is_a_simultaneous_sum():
    readings = iter(([8 * GIB, 0], [0, 9 * GIB]))
    window = MemoryWindow(lambda: next(readings), 0.02)
    window.initial = [GIB, 2 * GIB]
    window.per_gpu = list(window.initial)
    window.total = sum(window.initial)
    window._record()
    window._record()
    assert window.metrics() == {
        "pre_sample_vram_gib": 3.0,
        "peak_vram_gib": 9.0,
        "peak_vram_above_pre_sample_gib": 6.0,
        "peak_vram_per_gpu_gib": [8.0, 9.0],
    }


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0
    tokens = {0: "", 1: "<think>", 2: "</think>", 3: "2 + 2", 4: "4"}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=True):
        assert not tokenize and add_generation_prompt
        self.messages, self.enable_thinking = messages, enable_thinking
        return "prompt\n"

    def __call__(self, prompt, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt" and not add_special_tokens
        self.prompt = prompt
        return {"input_ids": torch.tensor([[10, 11]]), "token_type_ids": torch.tensor([[0, 0]])}

    def decode(self, ids, *, skip_special_tokens):
        return "".join(self.tokens[i] for i in ids if not skip_special_tokens or i > 2)

    def convert_tokens_to_ids(self, token):
        return next((i for i, value in self.tokens.items() if value == token), None)

    def convert_ids_to_tokens(self, i):
        return self.tokens[i]


def test_split_thinking_handles_special_tokens_and_truncation():
    tokenizer = Tokenizer()
    assert split_thinking(tokenizer, [1, 3, 2, 4, 0], "prompt") == ("4", "2 + 2")
    assert split_thinking(tokenizer, [3, 2, 4, 0], "prompt<think>") == ("4", "2 + 2")
    assert split_thinking(tokenizer, [1, 3], "prompt") == ("", "2 + 2")
    assert split_thinking(tokenizer, [3], "prompt<think>") == ("", "2 + 2")
    assert split_thinking(tokenizer, [4, 0], "prompt<think>\n</think>\n") == ("4", None)


def test_all_methods_share_one_transformers_model(tmp_path, monkeypatch):
    tokenizer = Tokenizer()
    tokenizer.tokens = dict(tokenizer.tokens)
    plain_prompts = []

    class Model:
        device = torch.device("cpu")

        def eval(self):
            return self

        def parameters(self):
            return iter([SimpleNamespace(device=torch.device("cuda:0"))])

        def generate(self, input_ids, generation_config):
            assert generation_config.use_cache
            messages = tokenizer.messages
            system = messages[0]["content"]
            if "</think>" in tokenizer.prompt:
                assert not generation_config.do_sample and not tokenizer.enable_thinking
                suffix = [4, 0]
            elif system == cost.rephrase.REPHRASE_SYSTEM_PROMPT:
                assert not generation_config.do_sample and not tokenizer.enable_thinking
                assert generation_config.max_new_tokens == 32
                tokenizer.tokens[5] = "<REWRITTEN_TEXT>rewritten trace</REWRITTEN_TEXT>"
                suffix = [5, 0]
            else:
                assert generation_config.do_sample and generation_config.top_k == 4
                assert generation_config.max_new_tokens == 64
                if system == cost.aug_sup.AUG_SUP_SYSTEM_PROMPT:
                    assert not tokenizer.enable_thinking
                    tokenizer.tokens[5] = "retry" if len(messages) == 2 else (
                        "<|begin_of_solution|>4<|end_of_solution|><|begin_of_explanation|>derive<|end_of_explanation|>"
                    )
                    suffix = [5, 0]
                elif system == cost.ssr_d.SSR_SYSTEM_PROMPT:
                    assert not tokenizer.enable_thinking
                    tokenizer.tokens[5] = "<skeleton>setup</skeleton><reason>derive</reason>"
                    suffix = [5, 0]
                else:
                    assert tokenizer.enable_thinking
                    plain_prompts.append(messages[0]["content"])
                    suffix = [1, 3, 2, 4, 0]
            return torch.cat((input_ids, torch.tensor([suffix])), dim=1)

    model = Model()
    loads = []

    def load(*args, **kwargs):
        loads.append(kwargs["attn_implementation"])
        return model, tokenizer

    class Memory:
        devices = [{"id": "0", "uuid": "GPU-fake"}]

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def observe(self):
            return MemoryWindow(lambda: [GIB], 0.02)

    class Generator:
        @staticmethod
        def load_detector(path, key):
            assert key == "toy-math"
            return "detector"

        def __init__(self, **kwargs):
            assert kwargs["model"] is model and kwargs["tokenizer"] is tokenizer
            assert kwargs["detector"] == "detector"

        def generate(self, **kwargs):
            assert kwargs["include_unfixed"] is False
            return {"token_ids": [42, 0], "repair_events": [{"removed_token_ids": [8, 9]}]}

    source = tmp_path / "samples.jsonl"
    source.write_text(json.dumps({"question": "Two plus two?", "ground_truth": "4", "sample_index": 23}) + "\n")
    monkeypatch.setattr(cost, "GpuMemory", Memory)
    monkeypatch.setattr(cost, "LeakageSafeGenerator", Generator)
    monkeypatch.setattr(cost, "load_model_and_tokenizer", load)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: GIB // 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = SimpleNamespace(
        input=source, output_dir=tmp_path / "results", model="toy", tokenizer=None, model_key="toy-math",
        detector_config=tmp_path / "detector.json", gpu_ids=["0"], memory_poll_ms=20, dtype="bfloat16",
        device="cuda:0", revision="main",
        trust_remote_code=True, local_files_only=True, input_format="deepmath", start_index=0,
        limit=10, warmup=1, overwrite=False, max_new_tokens=64, rewrite_max_tokens=32,
        parse_retries=1, temperature=0.7, top_p=0.9, top_k=4, seed=42,
        disable_thinking=False, structured_thinking=False,
    )
    args.methods = cost.METHODS
    assert asyncio.run(cost.run(args))
    assert loads == ["eager"]

    for method, requests in {"neu": 1, "aug-sup": 3, "ssr": 2, "rephrase": 3, "rigor": 0, "standard": 1}.items():
        result = json.loads((args.output_dir / f"{method}_samples.jsonl").read_text())
        assert result["sample_index"] == 23
        assert result["error"] is None and result["peak_vram_gib"] == 1
        assert result["peak_torch_allocated_per_gpu_gib"] == [0.5]
        assert len(result.get("generation_calls", [])) == requests

    with (args.output_dir / "comparison.csv").open(newline="") as output:
        rows = list(csv.DictReader(output))
    assert [row["method"] for row in rows] == list(cost.METHODS)
    assert all(row["backend"] == "transformers/eager" for row in rows)
    assert [float(row["mean_generated_tokens"]) for row in rows] == [5, 6, 4, 9, 4, 5]
    assert [row["mean_accepted_tokens"] for row in rows] == ["5", "", "", "", "2", "5"]
    assert plain_prompts[1] == "Two plus two? Given the ground truth answer is 4."
    assert plain_prompts[-1] == "Two plus two?"


def test_method_alias_selects_rigor_and_standard(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--method", "rigor", "standard", "--detector-config", "config.json",
        "--input", "data.jsonl", "--output-dir", "results", "--model", "toy", "--gpu-ids", "0",
    ])
    assert cost.parse_args().methods == ["rigor", "standard"]


def test_token_averages_exclude_failed_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(cost, "write_comparison", lambda *args: None)
    base = {
        "wall_seconds": 1, "peak_vram_gib": 1, "peak_vram_above_pre_sample_gib": 0,
        "peak_torch_allocated_per_gpu_gib": [1],
    }
    rows = [
        {**base, "error": None, "accepted_tokens": 3, "generated_tokens": 6},
        {**base, "error": None, "accepted_tokens": 4, "generated_tokens": 9},
        {**base, "error": "failed", "accepted_tokens": 0, "generated_tokens": 0},
    ]
    cost.write_summary(tmp_path, "rigor", rows, {})
    result = json.loads((tmp_path / "rigor_summary.json").read_text())
    assert result["mean_accepted_tokens"] == 3.5
    assert result["mean_generated_tokens"] == 7.5
