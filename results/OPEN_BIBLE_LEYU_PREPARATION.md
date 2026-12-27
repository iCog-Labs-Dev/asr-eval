# Open Bible and Leyu Oromo evaluation preparation

The full evaluation is staged on jupyter-hack under
`/mnt/d1/snet/asr-om-open-bible-leyu`. The prepared comparison has
14 model–dataset pairs and uses the headline normalizer from asr-eval.

| Dataset | Release split | Clips | Hours | Recording or speaker IDs | Clips over 30 s | Longest clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Open Bible Oromo | Test | 1,521 | 5.0133 | 2 | 0 | 29.8023 s |
| Leyu Oromo | Oromo rows from train | 386 | 2.6929 | 3 | 104 | 59.1360 s |

Both manifests passed the reference and 16 kHz mono audio checks. Each
dataset had zero exclusions and zero byte-identical duplicates among its
decoded WAV files. The maximum difference from the Open Bible release's
duration field was 0.005 seconds. The exact source revisions, manifest
checksums, and output locations are recorded in the server-side manifest
metadata. [Open Bible release](https://huggingface.co/datasets/AfriSpeech/open-bible-speech-african) · [Leyu release](https://huggingface.co/datasets/LeyuCompetition/benji-ethiopian-languages-speech-dataset)

## Smoke-test protocol

The smoke set uses the shortest and longest clip for each recording or
speaker ID. It contains four Open Bible clips from Exodus, Leviticus,
Isaiah, and Ezekiel, and six Leyu clips across all three speakers. Smoke
scores are diagnostic and stay separate from the full matrix.

All seven checkpoints completed both smoke splits, for 70 predictions
across 14 model–dataset pairs. In a model-assisted alignment spot-check,
at least four checkpoints matched half the reference words on each
sample. The strongest match per clip ranged from 95.5 to 100 percent for
Open Bible and from 55.7 to 80.0 percent for Leyu. These checks support
broad alignment with the references. Individual transcript errors still
require native-speaker review.

BuzzASR and Sunbird handle clips over 30 seconds with balanced, contiguous
windows of at most 30 seconds. The runner joins the segment hypotheses
in order and scores the original clip once. HNDE uses its existing
overlapping windows. The CTC models and Addis Scribe receive the whole
waveform. Addis uses the explicit Oromo prompt. The runner uses batch
size one and validates manifest IDs, references, and waveform lengths
before scoring.

On the longest Leyu clip, BuzzASR and Sunbird each processed two windows
of 473,088 samples. HNDE's overlapping coverage accounted for the complete
946,176-sample waveform. The MMS, Ethio-ASR, and Hohe front ends returned
more input frames for the complete clip than for its first 30 seconds.
An Addis forward-pass check confirmed 946,176 audio samples and Oromo
prompt index 59. The regression and existing scorer tests passed (19 tests).

## Full evaluation and reporting

The prepared server launcher accepts separate `smoke` and `full`
phases. The full phase writes per-model predictions and metrics under
`full/` and generates `full/COMPARISON.md` and `full/comparison.json`
after every pair passes coverage checks. The report includes corpus WER
and CER and a breakdown by recording or speaker ID.

Report Open Bible as scripture reading and Leyu as a three-speaker
exploratory evaluation. The two Open Bible recording IDs also appeared
in sampled training rows, and model-specific exposure to these test
clips remains unverified. Per-utterance references, predictions, and
audio remain on the server.
