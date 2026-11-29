# Answer-Blind Continuation Baseline

This baseline follows RIGOR up to the first detection, using the same prompt,
sampler, and calibrated attention detector. When the detector triggers, the
baseline rejects that candidate and drops the same local suffix that RIGOR
would roll back. It rebuilds the decoding cache from the answer-blind prompt
and the retained output prefix, then generates the entire remaining response
from that branch. If no candidate triggers the detector, the entire response
comes from the privileged branch.

Install the RIGOR dependencies with `python -m pip install -e ./RIGOR` and
run from the repository root. Set `--model-key` to the exact entry in your
configuration for the model and domain you are testing.

```bash
python -m rebuttal.generate_answer_blind \
  --input RIGOR/examples/data/math/test_detector.jsonl \
  --output rebuttal/output/qwen3-4b-math-answer-blind.jsonl \
  --model Qwen/Qwen3-4B \
  --model-key Qwen3-4B-math \
  --detector-config /path/to/detector_config_new.json \
  --max-new-tokens 2048 \
  --seed 42
```

For a smoke run, use `RIGOR/examples/detector_config.json` and add `--limit 1`.
For the rebuttal runs, use the same prompts, model revision, detector config,
decoding settings, seed, and output token budget as in the RIGOR run.

The [RIGOR generation input and output formats](../RIGOR/README.md#leakage-safe-generation)
apply to this baseline. The top-level `text` field contains the full generated
trace and matches `fixed.text`.
`repair_events` is empty when no switch occurs. Otherwise, its single event
records `detected_index` for the rejected candidate and `start_index` for the
first answer-blind token. Both indices are zero-based. The event logs the first
replacement token, and every output token from `start_index` onward is sampled
from the answer-blind branch.

## DeepMath Server Run

Use a Python 3.10+ environment on the GPU server. From the repository root,
install the package and confirm that PyTorch can see CUDA.

```bash
python -m pip install -e ./RIGOR
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Upload `train_DeepMath_beyond_leakage.jsonl` and `detector_config_new.json`.
Set the paths below to their locations on the server. `MODEL` can be either
the Hugging Face model ID or a local model directory. Select the detector key
for the same model and domain as the RIGOR run.

```bash
DATA=/path/to/train_DeepMath_beyond_leakage.jsonl
DETECTOR=/path/to/detector_config_new.json
MODEL=Qwen/Qwen3-4B
MODEL_KEY=Qwen3-4B-math
export CUDA_VISIBLE_DEVICES=0,1

COMMON_ARGS=(
  --input "$DATA" --input-format deepmath
  --model "$MODEL" --model-key "$MODEL_KEY" --detector-config "$DETECTOR"
  --device auto --dtype bfloat16
  --max-new-tokens 2048 --temperature 0.7 --top-p 1.0 --seed 42
)

python -m rebuttal.generate_answer_blind "${COMMON_ARGS[@]}" \
  --output rebuttal/output/deepmath-answer-blind.jsonl

python -m RIGOR.rigor.generation.generate "${COMMON_ARGS[@]}" \
  --output rebuttal/output/deepmath-rigor.jsonl
```

For a smoke test, append `--limit 1` and use a separate output path. Match
the decoding settings to those of the original run if comparing with
previously generated responses. `--overwrite` replaces an existing output file.

To resume an interrupted generation run, repeat its command with `--resume`
and the same `--input`, `--output`, model, detector, and decoding settings.
Keep the original input order. The runner checks saved sample indices and
prompts, skips complete rows even when they were saved out of order, and
appends the missing rows. You can increase `--limit` to extend the selected
input prefix. An unfinished final JSONL line is removed and its sample is
generated again. The progress bar starts at the number of complete rows.
This applies to both rebuttal baselines, with or without batching.

### Parallel GPU Run

When the model fits on one GPU, add `--workers 8` and set
`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` to process up to eight samples at once.
Each worker loads one model replica on its assigned GPU and takes the next
batch when it finishes. Use `--device auto` in this mode. This option works
with both commands above. The default `--workers 1` uses the usual model
placement and processes samples serially.

The progress bar shows model loading, completed samples, throughput, and an
estimated remaining time once samples finish. The parent writes results as
each worker completes its batch. Match results by `sample_index` across runs.

For the full-attention Qwen3 answer-blind baseline, add `--batch-size 4` to
`--workers 8` to decode up to 32 samples concurrently. Each sample switches
at its own first detection, using the same rollback as in serial decoding.
The worker batches clean continuations after finishing the privileged pass for
that group. It drops finished rows from each pass's KV cache and processes long
prefills in chunks. Small runs may use smaller batches to keep GPUs occupied.
Sampling uses a separate RNG per sample. Batched floating-point arithmetic can
change detector scores or sampled tokens. For a 16,384-token cap, start with
`--batch-size 2` to measure peak memory and throughput. Use `--batch-size 1`
for the serial decoding path on each GPU.

With `--input-format deepmath`, the clean prompt is `question` and the
privileged prompt appends ` Given the ground truth answer is {ground_truth}.`.
The output contains fresh generation fields, the source question and ground
truth, and the original `sample_index` when present. Use `sample_index` to
pair outputs across methods.

## Online Lexical Baseline

The lexical detector learns case-insensitive phrases from labeled spans in one
calibration domain at a time. It keeps verbatim phrases with at least two words
and extracts explicit attribution prefixes, such as `the given answer is`, so
that the rule can match a different answer. A phrase is retained when at least
half of its whole-word occurrences in calibration responses fall inside a
labeled span. This filter uses both positive and negative calibration rows.

The included Qwen3-14B rule files were built separately from the mathematics
and multi-hop reasoning annotations. To rebuild the math file, run:

```bash
python -m rebuttal.lexical_detector \
  --calibrate-path /path/to/Qwen3_14B_calibrate_math.jsonl \
  --output rebuttal/examples/lexical_qwen3_14b_math.json
```

Use `Qwen3_14B_calibrate_multihop.jsonl` and
`rebuttal/examples/lexical_qwen3_14b_multihop.json` for the multi-hop file.
Keep the labeled calibration files separate from the generation inputs used
in the comparison.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m rebuttal.generate_lexical \
  --input /path/to/train_DeepMath_beyond_leakage.jsonl --input-format deepmath \
  --output rebuttal/output/deepmath-lexical.jsonl \
  --model /path/to/Qwen3-14B --model-key Qwen3-14B-math \
  --detector-config rebuttal/examples/lexical_qwen3_14b_math.json \
  --device auto --workers 8 --batch-size 2 --dtype bfloat16 \
  --max-new-tokens 16384 --temperature 0.1 --top-p 0.9 --seed 42
```

For multi-hop reasoning, select `Qwen3-14B-multihop-reasoning` and the
multi-hop config, input, and output paths. The worker and output settings
follow the commands above. Both phrase-list and regex configs support
`--batch-size` on full-attention Qwen3. With eight workers, `--batch-size 2`
runs up to 16 samples concurrently. For a single GPU, use `--device cuda:0`.

The detector checks each privileged candidate against a bounded decoded
suffix. When the candidate completes a match, decoding rolls back to the
first token in that phrase after any committed clean replacement. RIGOR's
shared repair code samples one token from the clean branch, feeds it to both
branches, and resumes privileged decoding. Further matches can trigger more
repairs. Each repair event records the phrase in `lexical_match`.

Both the serial and batched lexical runs save the full generated trace in the
top-level `text` field. It matches `fixed.text` and replaces any `text` carried
in the input row. Consumers can read the same field for both rebuttal baselines.

Batched workers check each row separately and decode its clean repair token
with that row's answer-blind cache. The next privileged forward batches the
replacement together with the other rows' accepted tokens. Use `--batch-size 1`
for the scalar path. Floating-point differences between batch sizes can change
sampled trajectories.

### Handwritten Regex Rules

The handwritten Qwen3-14B configs use separate sets of patterns developed
from the math and multi-hop calibration labels. They cover explicit answer
attribution, comparisons to a supplied answer, and constructions such as
`the answer is supposed to be`. Math also includes patterns for answers
qualified by `as given` and explicit references to a given solution or
recurrence. Multi-hop includes references to the answer given or provided
and to the user mentioning a specific answer. Patterns match the cue without
requiring the reference value, name, or date. Generic reasoning such as
`verify this` and ordinary conclusions such as `the answer is 72` are outside
the scope of these regex rules.

Use the same `rebuttal.generate_lexical` command and select the regex config
with `--detector-config`. The existing model keys select the domain.

| Domain | Model key | Regex config |
|---|---|---|
| Math | `Qwen3-14B-math` | `rebuttal/examples/lexical_regex_qwen3_14b_math.json` |
| Multi-hop | `Qwen3-14B-multihop-reasoning` | `rebuttal/examples/lexical_regex_qwen3_14b_multihop.json` |

Each config stores named regexes under `rules`. The detector checks them
case-insensitively at word boundaries in the latest decoded token suffix.
Exact-phrase configs and handwritten regex configs use the same repair loop.

## Inspect Repair Examples

Open `rebuttal/inspect_repair_examples.ipynb` and set the question, answer,
model, detector config, and decoding settings in the configuration cell.
For each RIGOR repair, the notebook shows the rejected region in red and the
corresponding region of the actual repaired output in green. It includes up
to `window_size + 10` additional tokens on each side. The before continuation
is generated from the rejected candidate at that event's original prefix.

## Measure Generation Cost

`rebuttal.measure_generation_cost` benchmarks NEU, AUG-SUP, SSR, Rephrase, and
RIGOR one sample at a time using one Transformers checkpoint loaded with eager
attention. The default selects the first 10 examples from a shared JSONL input.
Input rows can contain
`question` and `ground_truth`, as in DeepMath. The tool can also extract the
question from `messages` when `ground_truth` is present. Use `--input-format auto`
for rows with prepared privileged and clean prompts.

Install the project and NVIDIA's Python NVML bindings.

```bash
python -m pip install -e ./RIGOR nvidia-ml-py
```

The example uses one B200. Stop any vLLM servers or other GPU workloads on that
device before benchmarking. `--gpu-ids` identifies the physical device to
observe in NVML. `--device cuda:0` selects the first device visible to PyTorch.

```bash
CUDA_VISIBLE_DEVICES=0 python -m rebuttal.measure_generation_cost \
  --input /path/to/train_DeepMath_beyond_leakage.jsonl \
  --output-dir rebuttal/output/cost-qwen3-14b-math-transformers \
  --model /workspace/storage-shared/models/Qwen3-14B \
  --model-key Qwen3-14B-math --detector-config /path/to/detector_config_new.json \
  --device cuda:0 --gpu-ids 0 --dtype bfloat16 \
  --limit 10 --max-new-tokens 4096 --temperature 0.7 --top-p 0.9
```

NEU uses the same privileged prompt as RIGOR with unconstrained generation.
AUG-SUP and SSR use their existing reasoning, parse-retry, and answer-generation
steps. Rephrase includes initial generation and separately rewrites the
reasoning and final answer when present. The four baselines use
`model.generate()` and RIGOR uses its existing token-by-token repair loop.
Eager attention is shared, but only RIGOR requests attention weights. The
structured baselines disable native thinking by default. Set decoding options
and per-call caps to match the experiment being reported. Use
`--method` (or `--methods`) to choose which methods to run. For example,
`--method rigor standard` compares RIGOR with question-only generation.
`standard` uses a single `model.generate()` call on the clean prompt with no
privileged answer, detector, or repair. It is opt-in, and needs no detector
config when run by itself.

The output directory contains per-sample JSONL, a JSON summary for each method,
and `comparison.csv` for matching runs. The timed region includes prompt
construction by each method, generation, repair, and parsing where applicable.
Model initialization and warm-up are measured outside the timed samples. Failed
samples are recorded and excluded from the mean latency, with completion counts
shown in the table. NVML samples total device VRAM every 20 ms by default,
including model weights and allocator reservations. Peak VRAM across GPUs is the largest
simultaneous sum of device usage. The reports also record the largest increase
above the pre-sample reading. Sampling can miss short peaks, so the benchmark
also records peak PyTorch tensor memory. On multiple GPUs, the CSV's
`peak_torch_allocated_one_gpu_gib` is the largest per-device peak.

Token averages exclude warm-up and failed samples. `mean_accepted_tokens` is
the mean final sequence length for RIGOR, NEU, and standard. `mean_generated_tokens`
includes RIGOR's discarded tokens and all baseline stages, including retries
and rewrites. Both count generated special tokens such as EOS, but exclude
prompt tokens and tokens replayed to rebuild or synchronize KV caches. Both
averages appear in the JSON summaries and `comparison.csv`.

These timings cover generation. Report detector calibration and judge
annotation separately as one-time setup costs for each setting.
