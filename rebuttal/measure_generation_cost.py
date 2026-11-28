"""Measure warmed generation latency and peak device VRAM on paired JSONL samples."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter
from types import SimpleNamespace

from tqdm.auto import tqdm

from baseline import aug_sup, rephrase, ssr_d
from RIGOR.rigor.generation.core import DecodeSettings, LeakageSafeGenerator
from RIGOR.rigor.generation.generate import load_generator, prepare_prompt

from .gpu_memory import GpuMemory


METHODS = ("neu", "aug-sup", "ssr", "rephrase", "rigor")
WARMUP = {"question": "Explain why the sum of 11 and 6 is odd.", "ground_truth": "17"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    parser.add_argument("--model", required=True, help="Local checkpoint or HF model ID used for this comparison.")
    parser.add_argument("--tokenizer", help="Defaults to --model.")
    parser.add_argument("--model-key")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", help="Model name exposed by the local vLLM server.")
    parser.add_argument("--gpu-ids", required=True, help="Comma-separated physical NVIDIA GPU indices or UUIDs.")
    parser.add_argument("--memory-poll-ms", type=float, default=20.0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1, help="Excluded warm-up samples per method.")
    parser.add_argument("--input-format", choices=["deepmath", "auto"], default="deepmath")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="Token cap per generation call.")
    parser.add_argument("--rewrite-max-tokens", type=int, default=2048)
    parser.add_argument("--parse-retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-thinking", action="store_true", help="Disable native thinking for NEU, Rephrase, and RIGOR.")
    parser.add_argument("--structured-thinking", action="store_true", help="Enable native thinking for AUG-SUP and SSR.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Each method must appear once.")
    if "rigor" in args.methods and (len(args.methods) != 1 or not args.detector_config):
        parser.error("Benchmark RIGOR in a separate invocation with --detector-config, after stopping vLLM on the measured GPUs.")
    args.gpu_ids = [item.strip() for item in args.gpu_ids.split(",") if item.strip()]
    if not args.gpu_ids or args.memory_poll_ms <= 0:
        parser.error("Provide GPU IDs and a positive polling interval.")
    if min(args.start_index, args.warmup, args.parse_retries, args.top_k) < 0 or min(args.limit, args.max_new_tokens, args.rewrite_max_tokens) < 1:
        parser.error("Input, generation, and warm-up limits must be valid.")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Use temperature >= 0 and 0 < top-p <= 1.")
    return args


def prepare_sample(row, index, args):
    row = dict(row)
    if "question" not in row and "messages" in row:
        row["question"] = next((m["content"] for m in reversed(row["messages"]) if m.get("role") == "user"), None)
    question = row.get("question")
    answer = row.get("ground_truth")
    if args.input_format == "auto" and "privileged_context" in row:
        prompts = prepare_prompt(row, args, input_format="auto")
        question = question or prompts["clean_prompt"]
        if answer is None:
            answer = rephrase.ground_truth_from_context(prompts["privileged_context"])
        index = row.get("sample_index", index)
    else:
        prompts = prepare_prompt({"question": question, "ground_truth": answer}, args, input_format=args.input_format)
        index = row.get("sample_index", index)
    if not isinstance(question, str) or not question.strip() or answer is None or not str(answer).strip():
        raise ValueError(f"Sample {index!r} needs a question and a ground-truth answer.")
    return {
        "sample_index": index,
        "row": {"question": question, "ground_truth": answer, "domain": row.get("domain")},
        "prompts": prompts,
    }


def load_samples(args):
    with args.input.open(encoding="utf-8-sig") as source:
        rows = (json.loads(line) for line in source if line.strip())
        selected = islice(rows, args.start_index, args.start_index + args.limit)
        samples = [prepare_sample(row, i, args) for i, row in enumerate(selected, args.start_index)]
    if not samples:
        raise ValueError("The selected input range is empty.")
    return samples


class CountedClient:
    """Forward requests to the real client and record usage across all stages."""

    def __init__(self, client, seed):
        self.client = client
        self.seed = seed
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
        self.completions = SimpleNamespace(create=self.completion_create)

    async def chat_create(self, **kwargs):
        return await self._request(self.client.chat.completions.create, **kwargs)

    async def completion_create(self, **kwargs):
        return await self._request(self.client.completions.create, **kwargs)

    async def _request(self, create, **kwargs):
        kwargs.setdefault("seed", self.seed)
        if "top_k" in kwargs:
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), "top_k": kwargs.pop("top_k")}
        request = {}
        self.calls.append(request)
        response = await create(**kwargs)
        usage = getattr(response, "usage", None)
        request.update(
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=response.choices[0].finish_reason,
        )
        return response


async def generate_vllm(method, client, args, tokenizer, sample):
    semaphore = asyncio.Semaphore(1)
    api_args = SimpleNamespace(**vars(args))
    api_args.model = args.served_model or args.model
    api_args.enable_thinking = args.structured_thinking
    if method in ("neu", "rephrase"):
        rephrase.semaphore = semaphore
    if method == "neu":
        return await rephrase.complete(
            client, api_args, [{"role": "user", "content": sample["prompts"]["privileged_prompt"]}],
            args.max_new_tokens, args.temperature, enable_thinking=not args.disable_thinking,
            sampling=args.temperature > 0,
        )
    if method == "rephrase":
        return await rephrase.process_row(client, api_args, sample["row"])
    baseline = aug_sup if method == "aug-sup" else ssr_d
    return await baseline.process_row(client, api_args, semaphore, tokenizer, sample["row"])


async def measure_sample(generate, synchronize, memory, sample):
    with memory.observe() as window:
        synchronize()
        started = perf_counter()
        error = None
        try:
            details = await generate(sample)
        except Exception as exc:
            details, error = {}, f"{type(exc).__name__}: {exc}"
        synchronize()
        elapsed = perf_counter() - started
    return {"sample_index": sample["sample_index"], "wall_seconds": elapsed, "error": error,
            **window.metrics(), **details}


def write_summary(output_dir, method, rows, metadata):
    ok = [row for row in rows if row["error"] is None]
    times = [row["wall_seconds"] for row in ok]
    summary = {
        **metadata, "method": method, "requested_n": len(rows), "completed_n": len(ok),
        "mean_seconds": mean(times) if times else None,
        "median_seconds": median(times) if times else None,
        "std_seconds": stdev(times) if len(times) > 1 else None,
        "peak_vram_gib": max(row["peak_vram_gib"] for row in rows),
        "peak_above_pre_sample_gib": max(row["peak_vram_above_pre_sample_gib"] for row in rows),
    }
    path = output_dir / f"{method}_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    latency = f"{summary['mean_seconds']:.2f} s/sample" if times else "no successful samples"
    print(f"{method}: {latency}, {summary['peak_vram_gib']:.2f} GiB peak, {len(ok)}/{len(rows)} succeeded")
    write_comparison(output_dir, summary)


def write_comparison(output_dir, reference):
    shared = ("cohort_id", "model", "revision", "dtype", "gpus", "batch_size", "memory_poll_ms",
              "max_new_tokens_per_call", "temperature", "top_p", "top_k", "seed", "warmup_n")
    columns = ("method", "backend", "requested_n", "completed_n", "mean_seconds", "median_seconds",
               "std_seconds", "peak_vram_gib", "peak_above_pre_sample_gib")
    with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for method in METHODS:
            path = output_dir / f"{method}_summary.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                if all(row.get(key) == reference[key] for key in shared):
                    writer.writerow(row)


async def run_method(method, args, memory, client, tokenizer, samples, cohort_id):
    def synchronize():
        if method == "rigor":
            for device in devices:
                torch.cuda.synchronize(device)

    if method == "rigor":
        import torch

        started = perf_counter()
        runtime = load_generator(args, LeakageSafeGenerator)
        devices = {parameter.device for parameter in runtime.model.parameters() if parameter.is_cuda}
        if len(devices) != len(memory.devices):
            raise RuntimeError("Use --gpu-ids for exactly the physical GPUs on which RIGOR is loaded.")
        synchronize()
        startup_seconds = perf_counter() - started

        async def generate(sample):
            generator = LeakageSafeGenerator(
                model=runtime.model, tokenizer=runtime.tokenizer, detector=runtime.detector,
                decode=DecodeSettings(
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                    top_k=args.top_k, do_sample=args.temperature > 0, enable_thinking=not args.disable_thinking,
                    seed=args.seed,
                ),
            )
            result = generator.generate(**sample["prompts"], include_unfixed=False, show_progress=False)
            return {"accepted_tokens": len(result["token_ids"]), "repair_events": len(result["repair_events"])}
    else:
        startup_seconds = None

        async def generate(sample):
            counted = CountedClient(client, args.seed)
            try:
                result = await generate_vllm(method, counted, args, tokenizer, sample)
                if result is None:
                    raise ValueError("The baseline returned no usable output.")
            except Exception as exc:
                return {"error": f"{type(exc).__name__}: {exc}", "api_requests": counted.calls}
            return {"api_requests": counted.calls}

    for i in range(args.warmup):
        warmup = prepare_sample({**WARMUP, "question": f"{WARMUP['question']} (Warm-up {i + 1})"}, -1, args)
        record = await measure_sample(generate, synchronize, memory, warmup)
        if record["error"]:
            tqdm.write(f"{method} warm-up failed: {record['error']}")

    rows = []
    path = args.output_dir / f"{method}_samples.jsonl"
    with path.open("w" if args.overwrite else "x", encoding="utf-8") as output:
        for sample in tqdm(samples, desc=method, unit="sample"):
            row = await measure_sample(generate, synchronize, memory, sample)
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if row["error"]:
                tqdm.write(f"{method} sample {row['sample_index']}: {row['error']}")
    write_summary(args.output_dir, method, rows, {
        "cohort_id": cohort_id, "model": args.model, "revision": args.revision, "dtype": args.dtype,
        "backend": "transformers/eager" if method == "rigor" else "vllm",
        "served_model": (args.served_model or args.model) if method != "rigor" else None,
        "model_key": args.model_key if method == "rigor" else None,
        "detector_config": str(args.detector_config) if method == "rigor" else None,
        "sample_indices": [sample["sample_index"] for sample in samples], "warmup_n": args.warmup,
        "batch_size": 1, "startup_seconds": startup_seconds, "gpus": memory.devices,
        "memory_poll_ms": args.memory_poll_ms, "max_new_tokens_per_call": args.max_new_tokens,
        "rewrite_max_tokens": args.rewrite_max_tokens if method == "rephrase" else None,
        "parse_retries": args.parse_retries if method in ("aug-sup", "ssr") else None,
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed,
        "enable_thinking": args.structured_thinking if method in ("aug-sup", "ssr") else not args.disable_thinking,
    })
    return len(rows) == sum(row["error"] is None for row in rows)


async def run(args):
    args.question_field = "question"
    args.answer_field = "ground_truth"
    args.enable_thinking = not args.disable_thinking
    args.do_sample = args.temperature > 0
    samples = load_samples(args)
    cohort_id = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()[:16]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        for suffix in ("samples.jsonl", "summary.json"):
            path = args.output_dir / f"{method}_{suffix}"
            if path.resolve() == args.input.resolve() or (path.exists() and path.samefile(args.input)):
                raise ValueError("The input must be separate from the benchmark reports.")
            if path.exists() and not args.overwrite:
                raise FileExistsError(f"{path} already exists. Choose another output directory or use --overwrite.")
    client = tokenizer = None
    succeeded = True
    with GpuMemory(args.gpu_ids, args.memory_poll_ms / 1000) as memory:
        try:
            if "rigor" not in args.methods:
                from openai import AsyncOpenAI
                from transformers import AutoTokenizer

                if any(method in args.methods for method in ("aug-sup", "ssr")):
                    tokenizer = AutoTokenizer.from_pretrained(
                        args.tokenizer or args.model, revision=args.revision, trust_remote_code=args.trust_remote_code,
                        local_files_only=args.local_files_only,
                    )
                client = AsyncOpenAI(base_url=args.base_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"), timeout=1500)
            for method in args.methods:
                complete = await run_method(method, args, memory, client, tokenizer, samples, cohort_id)
                succeeded = succeeded and complete
        finally:
            if client is not None:
                await client.close()
    return succeeded


def main():
    if not asyncio.run(run(parse_args())):
        raise SystemExit("Some samples failed. See the per-sample JSONL reports.")


if __name__ == "__main__":
    main()
