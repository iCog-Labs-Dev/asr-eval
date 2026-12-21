# asr-eval: Afaan Oromo ASR Evaluation Harness

A reproducible evaluation pipeline for Afaan Oromo speech recognition. It runs ASR models on fixed test sets and evaluates their predictions using a Qubee-safe text normalizer, ensuring that every model is assessed using the same scoring rules.

Developed by **Mahder AI, iCog Labs**.

Current evaluation results are available in [`results/SUMMARY.md`](results/SUMMARY.md).

## What it does

```text
test manifest → audio loader → model adapter → predictions.jsonl
              → normalizer → WER / CER / error analysis
              → metrics.json + report.md
```

- **Model-independent evaluation.** Each ASR model uses a small adapter. The scoring component reads `predictions.jsonl`, so outputs from any model can be evaluated without requiring a GPU.
- **Qubee-safe scoring.** The normalizer preserves `a-z`, digits, spaces and the word-internal hudhaa (`'`). It does not collapse doubled vowels or consonants because they can change meaning in Afaan Oromo.
- **Detailed reports.** Reports include WER, CER, substitution, deletion and insertion rates, per-dialect and per-condition analysis, and the 15 worst-performing utterances.
- **Fixed test sets.** The evaluation uses consistent test manifests so that model comparisons are made against the same audio samples.

## Test sets

| | Sagalee (`test`) | WAXAL (`orm_asr`, `test`) |
| :--- | :--- | :--- |
| Source | `turiabu/Sagalee` | `google/WaxalNLP` |
| Speech type | Read speech | Image-prompted natural speech |
| Size | 1,177 utterances, 2.41 hours | 3,773 utterances, 18.22 hours |
| Speakers | 8 | 23 |
| Dialects | 3 | Not separately established for this evaluation |

Both datasets are evaluated using their official test splits.

**Important distinction:** WAXAL also contains a separate scripted speech collection for text-to-speech research. This evaluation uses only the Oromo ASR configuration (`orm_asr`), not the TTS collection.

Prediction files contain Sagalee reference text. Keep them out of public repositories and demos.

## Models

Registered in `MODEL_REGISTRY` (`src/models/__init__.py`):

| Folder name | Hugging Face model | Group |
| :--- | :--- | :--- |
| `ethio_asr` | `badrex/Ethio-ASR-oromo` | WAXAL-trained |
| `mms` | `facebook/mms-1b-all` (`orm` adapter) | General |
| `buzzasr` | `BuzzASR/oromo` | General |
| `sunbird_whisper` | `Sunbird/asr-whisper-51-african-languages` | WAXAL-exposed (test overlap unverified) |

`openai/whisper-large-v3` was excluded because it does not support Afaan Oromo through a dedicated language token. See the evaluation report for details.

## Repository layout

```text
scripts/
  build_manifest.py        Build and validate a test manifest
  run_baseline.py          Run one model on one manifest
  run_pipeline.py          Run inference, scoring and summarization
  compare_normalizers.py   Compare standard and hudhaa-blind scoring

src/
  data/                    Manifest helpers and validation
  eval/
    normalizer.py          Qubee-safe normalizer and hudhaa-blind variant
    eval.py                Evaluation and scoring
  models/                  Model adapters

tests/                     Test suite
data/manifests/            Fixed test manifests
data/audio/                Audio files

results/
  SUMMARY.md               Overall evaluation results
  ...
```

## Setup

From the workspace root, create and activate the shared environment, then install this project's dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r asr_eval/requirements.txt
```

Run the commands below from the `asr_eval/` directory. Other projects in the workspace can use the same `../.venv`; install their requirements into it as needed.

Inference requires a GPU. The pipeline was developed on a 2-GPU JupyterHub node. Scoring runs on CPU.

Models are downloaded from Hugging Face on first use and cached afterwards. If your environment resets between sessions, set `HF_HOME` to a persistent folder to avoid downloading models again.

## Run the complete pipeline

On a GPU machine:

```bash
python scripts/run_pipeline.py --fresh
```

This backs up existing results, runs the registered models on both test sets, scores predictions using both normalizers, and generates `NORMALIZER_EFFECT.md` and `SUMMARY.md`.

Useful options:

| Option | Meaning |
| :--- | :--- |
| `--stages infer,score,summarize` | Run selected stages |
| `--models ...` / `--datasets ...` | Select models or test sets |
| `--devices cuda:0 cuda:1` | Specify GPUs |
| `--batch-size 8` | Set inference batch size |
| `--normalizers headline hudhaa_blind` | Select normalizers |
| `--force` | Redo inference |
| `--fresh` | Back up results and rerun |

Without `--fresh`, completed inference jobs are skipped, allowing interrupted runs to resume.

On a CPU-only machine, after copying the existing results:

```bash
python scripts/run_pipeline.py --stages score,summarize
```

## Run individual components

```bash
# Inference: one model, one test set
python scripts/run_baseline.py --model <name> \
  --manifest data/manifests/sagalee_test_manifest.jsonl \
  --out results/phase_a/sagalee/<folder>/predictions.jsonl \
  --batch-size 8 --device cuda:0

# Scoring: any predictions file
python src/eval/eval.py \
  --preds path/to/predictions.jsonl \
  --out path/to/output_dir \
  [--normalizer headline|hudhaa_blind] [--drop-digits]
```

Model names are taken from `MODEL_REGISTRY`. Run:

```bash
python scripts/run_baseline.py --help
```

to see available options.

## Predictions format

Predictions are stored as JSON Lines (`.jsonl`), with one JSON object per utterance.

Required fields:
- `id`: Unique utterance identifier.
- `reference`: Ground-truth transcription.
- `hypothesis`: Model-generated transcription.

Optional fields include `duration_sec`, `dialect`, `condition`, `audio_path` and `source`.

Example:

```json
{
  "id": "sagalee_SPKR040_001",
  "reference": "Qulqulluu amantaa Kiristaanaa ni ibsa.",
  "hypothesis": "qulqulluu amantaa kiristaanaa ni ibsa",
  "dialect": "Giddugala/Shawaa-Tuulama",
  "condition": "read_speech",
  "duration_sec": 3.46
}
```

Any model output following this format can be evaluated using `eval.py`.

## Outputs

For each dataset and model, the pipeline generates:

- `predictions.jsonl`: Model predictions.
- `metrics.json`: Evaluation metrics.
- `report.md`: Detailed evaluation report.
- `norm_hudhaa_blind/`: Results using the alternative normalizer.
- `infer.log`: Inference log.

The main output files are:

- `SUMMARY.md`: Overall model comparison.
- `NORMALIZER_EFFECT.md`: Comparison of the two normalization approaches.

## Add a new model

1. Create an adapter in `src/models/` that subclasses `BaseASRAdapter` and implements `transcribe(batch_audio) -> list[str]`. Input is a list of 16 kHz mono float32 audio arrays.
2. Register the adapter in `MODEL_REGISTRY` in `src/models/__init__.py`.
3. Run the pipeline for the new model:

```bash
python scripts/run_pipeline.py --models <name>
```

## Tests

Run the test suite:

```bash
pytest tests/ -v
```

## Notes

- `SUMMARY.md` is generated by the pipeline. Manual edits may be overwritten when the pipeline runs again.
- Do not change the normalizer without updating its version. Results are only directly comparable when they use the same normalizer version.