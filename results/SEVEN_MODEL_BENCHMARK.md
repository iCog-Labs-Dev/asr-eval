# Afaan Oromo seven-model evaluation

Cells show corpus WER / CER as percentages under the headline normalizer.
The matrix uses 24 existing scores and 18 new evaluations. Sagalee and WAXAL
use the cleaned v2 manifests. Afri2Universal uses dev and Snapwre uses test.

| Model | Sagalee v2 (1,177 clips) | WAXAL v2 (3,773 clips) | Afri2Universal dev (74 clips) | Snapwre test (316 clips) | FLEURS Oromo test (41 clips) | ASR Africa Oromo test (1,478 clips) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ethio-ASR | 30.92 / 6.50 | 24.20 / 5.91 | 47.10 / 23.82 | 54.61 / 18.83 | 64.15 / 17.44 | 25.26 / 4.73 |
| Sunbird Whisper-51 | 34.78 / 8.97 | 20.64 / 5.25 | 43.59 / 23.23 | 44.28 / 12.19 | 58.63 / 16.89 | 20.30 / 3.58 |
| MMS | 39.31 / 8.86 | 31.87 / 7.47 | 53.88 / 25.25 | 63.41 / 18.61 | 63.99 / 17.14 | 30.70 / 6.83 |
| BuzzASR | 56.19 / 16.42 | 49.89 / 15.80 | 67.76 / 36.12 | 67.64 / 22.81 | 58.12 / 17.72 | 53.31 / 16.05 |
| Hohe Oromo | 32.11 / 8.37 | 22.99 / 5.57 | 43.16 / 20.88 | 45.12 / 12.02 | 64.66 / 17.51 | 23.13 / 5.43 |
| HNDE Whisper Small | 12.82 / 2.53 | 33.91 / 8.61 | 42.29 / 20.50 | 42.55 / 10.66 | 64.32 / 17.51 | 24.71 / 6.46 |
| Addis Scribe Oromo | 17.83 / 3.72 | 20.84 / 5.60 | 38.16 / 23.33 | 29.28 / 7.67 | 58.29 / 17.34 | 11.13 / 1.86 |

Hohe uses greedy CTC. HNDE uses its checkpoint decoder with 30-second
windows. Addis Scribe uses whole-file NeMo inference with the Oromo prompt.

Hohe's model card lists the public Snapwre corpus in its training data.
Training exposure to the specific test clips remains unverified.
[Hohe model card](https://huggingface.co/snapwre/hohe-asr-afaan-oromo/blob/76d49799fb2ee6e42c1334d9396da8be486574c9/README.md)

[New aggregate scores](seven_model_benchmark.json) include the two normalizers,
checkpoint revisions, and manifest checksums.
