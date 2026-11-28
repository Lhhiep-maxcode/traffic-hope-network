import asyncio
import csv
import json
from types import SimpleNamespace

from rebuttal import measure_generation_cost as cost
from rebuttal.gpu_memory import GIB, MemoryWindow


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


def test_all_methods_measure_the_same_rows(tmp_path, monkeypatch):
    import openai
    import torch
    from transformers import AutoTokenizer

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "prompt\n"

    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
            self.completions = SimpleNamespace(create=self.completion_create)

        async def chat_create(self, **request):
            assert request["seed"] == 42
            messages = request["messages"]
            system = messages[0]["content"]
            if system == cost.rephrase.REPHRASE_SYSTEM_PROMPT:
                assert request["temperature"] == 0.0
            else:
                assert request["extra_body"]["top_k"] == 4
            reasoning = None
            if system == cost.aug_sup.AUG_SUP_SYSTEM_PROMPT:
                content = "retry" if len(messages) == 2 else (
                    "<|begin_of_solution|>4<|end_of_solution|><|begin_of_explanation|>derive<|end_of_explanation|>"
                )
            elif system == cost.ssr_d.SSR_SYSTEM_PROMPT:
                content = "<skeleton>setup</skeleton><reason>derive</reason>"
            elif system == cost.rephrase.REPHRASE_SYSTEM_PROMPT:
                content = "<REWRITTEN_TEXT>rewritten trace</REWRITTEN_TEXT>"
            else:
                content, reasoning = "4", "2 + 2"
            choice = SimpleNamespace(message=SimpleNamespace(content=content, reasoning=reasoning), finish_reason="stop")
            return self.reply(choice)

        async def completion_create(self, **request):
            assert request["temperature"] == 0.0
            assert request["seed"] == 42
            return self.reply(SimpleNamespace(text="4", finish_reason="stop"))

        @staticmethod
        def reply(choice):
            return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=15, completion_tokens=5))

        async def close(self):
            pass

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
        def __init__(self, **kwargs):
            pass

        def generate(self, **kwargs):
            assert kwargs["include_unfixed"] is False
            return {"token_ids": [42, 0], "repair_events": [{}]}

    source = tmp_path / "samples.jsonl"
    source.write_text(json.dumps({"question": "Two plus two?", "ground_truth": "4", "sample_index": 23}) + "\n")
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(is_cuda=True, device="cuda:0")]))
    monkeypatch.setattr(openai, "AsyncOpenAI", Client)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(cost, "GpuMemory", Memory)
    monkeypatch.setattr(cost, "LeakageSafeGenerator", Generator)
    monkeypatch.setattr(cost, "load_generator", lambda *a: SimpleNamespace(model=model, tokenizer=Tokenizer(), detector=None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    args = SimpleNamespace(
        input=source, output_dir=tmp_path / "results", model="toy", tokenizer=None, model_key="toy-math",
        detector_config=tmp_path / "detector.json", gpu_ids=["0"], memory_poll_ms=20, dtype="bfloat16",
        base_url="http://localhost:8000/v1", served_model="toy-served", revision="main",
        trust_remote_code=True, local_files_only=True, input_format="deepmath", start_index=0,
        limit=10, warmup=0, overwrite=False, max_new_tokens=64, rewrite_max_tokens=32,
        parse_retries=1, temperature=0.7, top_p=0.9, top_k=4, seed=42,
        disable_thinking=False, structured_thinking=False,
    )
    args.methods = cost.METHODS[:-1]
    assert asyncio.run(cost.run(args))
    args.methods = ["rigor"]
    assert asyncio.run(cost.run(args))

    for method, requests in {"neu": 1, "aug-sup": 3, "ssr": 2, "rephrase": 3, "rigor": 0}.items():
        result = json.loads((args.output_dir / f"{method}_samples.jsonl").read_text())
        assert result["sample_index"] == 23
        assert result["error"] is None and result["peak_vram_gib"] == 1
        assert len(result.get("api_requests", [])) == requests

    with (args.output_dir / "comparison.csv").open(newline="") as output:
        rows = list(csv.DictReader(output))
    assert [row["method"] for row in rows] == list(cost.METHODS)
