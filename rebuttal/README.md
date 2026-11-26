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
apply to this baseline. The `fixed` field contains the baseline response.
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
