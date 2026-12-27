# Open Bible and Leyu Oromo ASR evaluation

Seven checkpoints were evaluated on two fixed manifests using corpus WER and CER
under the existing headline normalizer. Lower percentages are better.

| Model | Open Bible WER | Open Bible CER | Leyu WER | Leyu CER |
| --- | ---: | ---: | ---: | ---: |
| MMS | 19.84% | 3.93% | 35.19% | 7.98% |
| BuzzASR | 53.68% | 16.88% | 44.16% | 13.08% |
| Ethio-ASR | 23.66% | 4.40% | 29.80% | 6.71% |
| Sunbird Whisper-51 | 22.54% | 4.50% | 29.84% | 7.57% |
| Hohe Oromo | 24.88% | 4.55% | 29.17% | 6.76% |
| HNDE Whisper Small | 25.06% | 5.35% | 30.75% | 7.53% |
| Addis Scribe Oromo | **16.27%** | **3.70%** | **26.35%** | **6.46%** |

Open Bible was scored on 1,521 verse clips spanning two published recording
IDs. Both IDs also occur in the publisher's training split. Leyu used the
386 Oromo recordings in its released training split and is an exploratory
three-speaker evaluation. Training exposure of individual checkpoints to
these clips remains unverified. The manifest and decoder details are in the
[preparation report](OPEN_BIBLE_LEYU_PREPARATION.md).

## Open Bible Oromo test by recording or speaker

| Model | Recording or speaker | Clips | WER (%) | CER (%) |
| --- | --- | ---: | ---: | ---: |
| MMS | Recording ID 1 | 739 | 21.34 | 4.24 |
| MMS | Recording ID 2 | 782 | 18.15 | 3.56 |
| BuzzASR | Recording ID 1 | 739 | 53.70 | 17.24 |
| BuzzASR | Recording ID 2 | 782 | 53.65 | 16.47 |
| Ethio-ASR | Recording ID 1 | 739 | 24.36 | 4.42 |
| Ethio-ASR | Recording ID 2 | 782 | 22.87 | 4.38 |
| Sunbird Whisper-51 | Recording ID 1 | 739 | 21.81 | 4.26 |
| Sunbird Whisper-51 | Recording ID 2 | 782 | 23.36 | 4.77 |
| Hohe Oromo | Recording ID 1 | 739 | 25.96 | 4.77 |
| Hohe Oromo | Recording ID 2 | 782 | 23.66 | 4.30 |
| HNDE Whisper Small | Recording ID 1 | 739 | 25.04 | 5.32 |
| HNDE Whisper Small | Recording ID 2 | 782 | 25.08 | 5.39 |
| Addis Scribe Oromo | Recording ID 1 | 739 | 15.45 | 3.45 |
| Addis Scribe Oromo | Recording ID 2 | 782 | 17.18 | 3.98 |

## Leyu Oromo exploratory by recording or speaker

| Model | Recording or speaker | Clips | WER (%) | CER (%) |
| --- | --- | ---: | ---: | ---: |
| MMS | Speaker 1 | 48 | 41.62 | 13.89 |
| MMS | Speaker 2 | 230 | 28.28 | 5.66 |
| MMS | Speaker 3 | 108 | 46.65 | 10.25 |
| BuzzASR | Speaker 1 | 48 | 49.24 | 18.51 |
| BuzzASR | Speaker 2 | 230 | 41.43 | 11.33 |
| BuzzASR | Speaker 3 | 108 | 47.62 | 14.38 |
| Ethio-ASR | Speaker 1 | 48 | 36.36 | 12.47 |
| Ethio-ASR | Speaker 2 | 230 | 23.31 | 4.44 |
| Ethio-ASR | Speaker 3 | 108 | 40.33 | 8.95 |
| Sunbird Whisper-51 | Speaker 1 | 48 | 38.79 | 13.96 |
| Sunbird Whisper-51 | Speaker 2 | 230 | 22.68 | 4.79 |
| Sunbird Whisper-51 | Speaker 3 | 108 | 40.75 | 10.58 |
| Hohe Oromo | Speaker 1 | 48 | 36.67 | 12.47 |
| Hohe Oromo | Speaker 2 | 230 | 21.91 | 4.51 |
| Hohe Oromo | Speaker 3 | 108 | 40.90 | 8.98 |
| HNDE Whisper Small | Speaker 1 | 48 | 38.94 | 13.17 |
| HNDE Whisper Small | Speaker 2 | 230 | 23.68 | 5.22 |
| HNDE Whisper Small | Speaker 3 | 108 | 41.81 | 9.91 |
| Addis Scribe Oromo | Speaker 1 | 48 | 34.29 | 12.42 |
| Addis Scribe Oromo | Speaker 2 | 230 | 19.99 | 4.17 |
| Addis Scribe Oromo | Speaker 3 | 108 | 36.03 | 8.64 |

The [aggregate JSON](open_bible_leyu_benchmark.json) includes the source
revisions, manifest checksums, model revisions, and published speaker IDs.
