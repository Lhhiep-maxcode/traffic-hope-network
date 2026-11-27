"""Simple CLI for leakage-aware generation."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

from filelock import FileLock, Timeout
from tqdm.auto import tqdm

from ..common import load_model_and_tokenizer
from . import (
    DecodeSettings,
    LeakageSafeGenerator,
    RepairSettings,
)
from .resume import prompt_identity, read_completed


def parse_args(description=__doc__):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model-key", default=None)
    parser.add_argument(
        "--detector-config",
        type=Path,
        default=root / "output/detector_config.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Run samples in parallel with one model replica per visible GPU when greater than 1.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Maximum samples per model forward in the batched Qwen3 rebuttal baselines.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--input-format",
        choices=["auto", "deepmath"],
        default="auto",
        help="Use DeepMath question and ground-truth fields to build fresh prompts.",
    )
    parser.add_argument("--question-field", default="question")
    parser.add_argument("--answer-field", default="ground_truth")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument(
        "--do-sample",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--include-unfixed", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--overwrite", action="store_true")
    output_mode.add_argument("--resume", action="store_true", help="Skip rows already saved in the output JSONL.")
    return parser.parse_args()


def nonblank_lines(path: Path):
    with path.open(encoding="utf-8") as source:
        yield from (line for line in source if line.strip())


def read_jsonl(path: Path):
    return map(json.loads, nonblank_lines(path))


def prepare_prompt(row: dict, args, *, input_format="auto") -> dict:
    if input_format == "deepmath":
        question = row.get(args.question_field)
        answer = row.get(args.answer_field)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{args.question_field!r} must be a nonempty string.")
        if type(answer) not in (str, int, float) or not str(answer).strip():
            raise ValueError(f"{args.answer_field!r} must be a nonempty string or number.")
        context = f"Given the ground truth answer is {answer}"
        return {
            "clean_prompt": question,
            "privileged_context": context,
            "privileged_prompt": f"{question} {context}.",
        }

    if "prompt_wo_answer" in row and "privileged_context" in row:
        clean_prompt = str(row["prompt_wo_answer"])
        context = str(row["privileged_context"])
        privileged_prompt = row.get("prompt_w_answer") or clean_prompt + context
    elif "prompt" in row and "privileged_context" in row:
        privileged_prompt = str(row["prompt"])
        context = str(row["privileged_context"])
        clean_prompt = privileged_prompt.replace(context, "", 1)
    else:
        question = row.get(args.question_field)
        answer = row.get(args.answer_field)
        if not isinstance(question, str) or answer is None:
            raise ValueError("Each row needs prompt fields or question/answer fields.")
        clean_prompt = question.strip() + "\n\nExplain your solution step by step."
        context = f" Given the ground truth answer is {answer}"
        privileged_prompt = clean_prompt + context

    return {
        "clean_prompt": clean_prompt,
        "privileged_context": context,
        "privileged_prompt": privileged_prompt,
    }


def write_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()


def load_generator(args, generator_cls, *, device=None):
    model_key = args.model_key or Path(str(args.model).rstrip("/\\")).name
    detector = generator_cls.load_detector(args.detector_config, model_key)
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        device_map=args.device if device is None else device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        tokenizer=args.tokenizer,
        revision=args.revision,
        local_files_only=args.local_files_only,
    )

    decode = DecodeSettings(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
    )
    return generator_cls(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        decode=decode,
        repair=RepairSettings(),
    )


def input_sample_index(args, index, row):
    return row.get("sample_index", index) if args.input_format == "deepmath" else index


def prepare_job(args, index, row):
    sample_index = input_sample_index(args, index, row)
    if args.input_format == "deepmath":
        row = {field: row.get(field) for field in (args.question_field, args.answer_field)}
    prompt = prepare_prompt(row, args, input_format=args.input_format)
    return {
        **row,
        "sample_index": sample_index,
        "prompt_wo_answer": prompt["clean_prompt"],
        "prompt_w_answer": prompt["privileged_prompt"],
        "privileged_context": prompt["privileged_context"],
    }, prompt


def generate_rows(generator, args, jobs):
    fields, prompts = zip(*(prepare_job(args, *job) for job in jobs))
    if len(prompts) == 1:
        results = [generator.generate(**prompts[0], include_unfixed=args.include_unfixed, show_progress=False)]
    else:
        results = generator.generate_batch(prompts, include_unfixed=args.include_unfixed)
    return [{**row, **result} for row, result in zip(fields, results, strict=True)]


def resume_plan(args, completed):
    seen = set()
    for index, row in enumerate(islice(read_jsonl(args.input), args.limit)):
        sample_index = input_sample_index(args, index, row)
        if type(sample_index) not in (int, str) or sample_index in seen:
            raise ValueError(f"--resume requires unique integer or string sample_index values (row {index + 1}).")
        seen.add(sample_index)
        if sample_index in completed:
            fields, _ = prepare_job(args, index, row)
            if prompt_identity(fields) != completed[sample_index]:
                raise ValueError(f"Saved prompts for sample_index {sample_index!r} differ from the input.")
    if completed.keys() - seen:
        raise ValueError("Existing output contains sample indices outside the selected input. Check --input and --limit.")
    return len(seen)


def run_generation(args, generator_cls):
    if args.output.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"{args.output} already exists. Pass --resume or --overwrite.")

    completed = {}
    if args.resume:
        completed, tail = read_completed(args.output)
        total = resume_plan(args, completed)
    else:
        total = sum(1 for _ in islice(nonblank_lines(args.input), args.limit))
    remaining = total - len(completed)
    if args.resume:
        tail.repair(args.output)
        print(f"Resuming: {len(completed)} saved, {remaining} remaining.")
    if not remaining:
        return

    if args.workers > 1:
        import torch

        from .parallel import generate_parallel

        if args.device != "auto":
            raise ValueError("Use --device auto with --workers and select GPUs via CUDA_VISIBLE_DEVICES.")
        worker_count = min(args.workers, remaining)
        available = torch.cuda.device_count()
        if worker_count > available:
            raise ValueError(f"Need {worker_count} visible CUDA GPUs, but found {available}.")

    if args.overwrite and args.output.exists():
        args.output.unlink()

    jobs = (
        (index, row) for index, row in enumerate(islice(read_jsonl(args.input), total))
        if not completed or input_sample_index(args, index, row) not in completed
    )
    with tqdm(total=total, initial=len(completed), desc="Generating", unit="sample", dynamic_ncols=True) as progress:
        if args.workers > 1:
            generate_parallel(args, generator_cls, jobs, worker_count, progress)
        else:
            generator = load_generator(args, generator_cls)
            while batch := list(islice(jobs, args.batch_size)):
                for row in generate_rows(generator, args, batch):
                    write_jsonl(args.output, row)
                    progress.update(1)


def main(*, generator_cls=LeakageSafeGenerator, description=__doc__):
    args = parse_args(description)
    if args.workers < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 0):
        raise ValueError("--workers and --batch-size must be positive and --limit must be nonnegative.")
    if args.batch_size > 1 and not hasattr(generator_cls, "generate_batch"):
        raise ValueError("--batch-size > 1 is supported by the answer-blind and lexical baselines.")
    if args.input.resolve() == args.output.resolve() or (
        args.input.exists() and args.output.exists() and args.input.samefile(args.output)
    ):
        raise ValueError("Choose a separate path for --output.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(args.output.resolve()) + ".lock", timeout=0):
            run_generation(args, generator_cls)
    except Timeout as exc:
        raise RuntimeError(f"Another generation run is using {args.output}.") from exc


if __name__ == "__main__":
    main()
