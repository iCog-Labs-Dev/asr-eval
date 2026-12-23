"""Harmonize WAXAL and Sagalee into one canonical 16 kHz Arrow dataset.

Usage:
    python -m src.data.ingest --config configs/data_harmonize.yaml
    python -m src.data.ingest --config configs/data_harmonize.yaml --dry-run-samples 5
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
from typing import Any, Iterator

import numpy as np
import yaml

try:  # Support both `python -m src.data.ingest` and direct script execution.
    from .normalize_oromo import normalize_for_ctc
    from .vocab import build_ctc_vocab
except ImportError:  # pragma: no cover
    from normalize_oromo import normalize_for_ctc
    from vocab import build_ctc_vocab

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data_harmonize.yaml"
MANIFESTS_DIR = REPO_ROOT / "manifests"

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

TRANSCRIPT_CANDIDATES = (
    "transcription",
    "transcript",
    "text",
    "raw_text",
    "sentence",
    "reference",
    "normalized_text",
)
SPEAKER_CANDIDATES = (
    "speaker_id",
    "speaker",
    "spk_id",
    "spk",
    "speaker_name",
    "client_id",
)
ID_CANDIDATES = (
    "utterance_id",
    "utt_id",
    "id",
    "clip_id",
    "audio_id",
    "file_id",
)
AUDIO_CANDIDATES = ("audio", "audio_file", "file", "path")

TRAIN_ALIASES = ("train",)
VAL_ALIASES = ("validation", "valid", "val", "dev", "development")
TEST_ALIASES = ("test",)

DROPPED_REASONS = (
    "empty_transcript",
    "numeral_drop",
    "empty_after_norm",
    "corrupt_audio",
    "duration_filtered",
)


class SplitHygieneError(RuntimeError):
    """Raised when a train/validation utterance overlaps the locked test set."""


# ---------------------------------------------------------------------------
# Config and environment helpers
# ---------------------------------------------------------------------------


def _resolve_env_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2) or ""
        return os.environ.get(name) or default

    return ENV_PATTERN.sub(replace, value)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config and resolve environment-variable placeholders."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")

    cfg["storage_root"] = str(
        Path(_resolve_env_value(cfg.get("storage_root", "${OROMO_WORKSPACE:-./workspace}")))
        .expanduser()
        .resolve()
    )
    cfg.setdefault("target_sr", 16000)
    cfg.setdefault("min_duration_s", 0.5)
    cfg.setdefault("max_duration_s", 22.0)
    cfg.setdefault("val_subset_per_source", 1000)
    cfg.setdefault("numeral_policy", "drop_or_log")
    cfg["_config_path"] = str(path)
    return cfg


def prepare_hf_env() -> str | None:
    """Read HF_HOME from the environment and make sure it exists.

    Must run before importing ``datasets`` / ``huggingface_hub`` so those
    libraries pick up the configured cache directory.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        resolved = Path(hf_home).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(resolved)
        print(f"[env] Using HF_HOME={resolved}")
        return str(resolved)

    print("[env] HF_HOME is not set; using Hugging Face default cache location")
    return None


# ---------------------------------------------------------------------------
# Manifests and split hygiene
# ---------------------------------------------------------------------------


def load_locked_test_ids(path: str | Path | None = None) -> set[str]:
    """Load locked test utterance IDs (one per line, '#' comments allowed)."""
    manifest_path = Path(path) if path is not None else MANIFESTS_DIR / "locked_test_ids.txt"
    if not manifest_path.exists():
        print(f"[manifests] WARNING: locked test IDs file not found: {manifest_path}")
        return set()

    ids: set[str] = set()
    duplicate_count = 0
    with manifest_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line in ids:
                duplicate_count += 1
            ids.add(line)

    print(f"[manifests] Loaded {len(ids)} locked test IDs from {manifest_path}")
    if duplicate_count:
        print(f"[manifests] WARNING: {duplicate_count} duplicate locked test IDs ignored")
    if not ids:
        print(
            "[manifests] WARNING: locked test ID list is empty; populate all test IDs "
            "before running Stage 1."
        )
    return ids


def load_excluded_test_clips(path: str | Path | None = None) -> dict[str, set[str]]:
    """Load excluded WAXAL/Sagalee test clip IDs from JSON."""
    manifest_path = (
        Path(path) if path is not None else MANIFESTS_DIR / "excluded_test_clips.json"
    )
    if not manifest_path.exists():
        print(f"[manifests] WARNING: excluded clips file not found: {manifest_path}")
        return {}

    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    excluded: dict[str, set[str]] = {}
    if isinstance(data, dict):
        for source, values in data.items():
            if not isinstance(values, list):
                raise ValueError(
                    f"{manifest_path}: expected list for source {source!r}, got {type(values).__name__}"
                )
            excluded[str(source).lower()] = {
                str(value).strip() for value in values if str(value).strip()
            }
    elif isinstance(data, list):  # Tolerate a flat list of IDs.
        excluded["all"] = {str(value).strip() for value in data if str(value).strip()}
    else:
        raise ValueError(f"{manifest_path}: expected a JSON object or list")

    counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(excluded.items()))
    print(f"[manifests] Loaded excluded test clips from {manifest_path}: {counts or 'none'}")
    return excluded


def _check_locked_overlap(
    utt_id: str, source: str, split_kind: str, locked_ids: set[str], excluded_ids: set[str]
) -> None:
    if utt_id in locked_ids or utt_id in excluded_ids:
        where = "locked test IDs" if utt_id in locked_ids else "excluded test clips"
        raise SplitHygieneError(
            f"Split hygiene violation: {source}/{split_kind} utterance ID "
            f"{utt_id!r} overlaps {where}"
        )


# ---------------------------------------------------------------------------
# Dataset loading and schema detection
# ---------------------------------------------------------------------------


def verify_waxal_config(repo: str, requested_config: str) -> str:
    """Verify the exact Oromo ASR config name exists on the HF dataset."""
    try:
        from datasets import get_dataset_config_names

        available = list(get_dataset_config_names(repo))
    except Exception as exc:  # pragma: no cover - network dependent
        print(
            f"[dataset] WARNING: could not list configs for {repo} ({exc}); "
            f"using requested config {requested_config!r}"
        )
        return requested_config

    print(f"[dataset] {repo} available configs: {available}")
    if requested_config in available:
        print(f"[dataset] Verified config {requested_config!r} for {repo}")
        return requested_config

    matches = [
        name
        for name in available
        if "orm" in name.lower() and "asr" in name.lower()
    ]
    if len(matches) == 1:
        print(
            f"[dataset] WARNING: config {requested_config!r} not found; "
            f"using detected Oromo ASR config {matches[0]!r}"
        )
        return matches[0]

    raise ValueError(
        f"Config {requested_config!r} not found in {repo}; available configs: {available}"
    )


def _discover_split_names(repo: str, config: str | None) -> list[str] | None:
    try:
        from datasets import get_dataset_split_names
    except ImportError:  # pragma: no cover
        return None

    try:
        try:
            if config is not None:
                names = get_dataset_split_names(repo, config_name=config)
            else:
                names = get_dataset_split_names(repo)
        except TypeError:
            if config is not None:
                names = get_dataset_split_names(repo, config)
            else:
                names = get_dataset_split_names(repo)
        return [str(name) for name in names]
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[dataset] WARNING: could not discover splits for {repo}: {exc}")
        return None


def _pick_split_name(
    available_names: list[str], aliases: tuple[str, ...]
) -> str | None:
    lower_map = {name.lower(): name for name in available_names}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


def _load_hf_split(
    repo: str,
    config: str | None,
    split: str,
    *,
    streaming: bool,
):
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": streaming}
    if config is not None:
        return load_dataset(repo, config, **kwargs)
    return load_dataset(repo, **kwargs)


def _try_load_split_aliases(
    repo: str,
    config: str | None,
    aliases: tuple[str, ...],
    *,
    streaming: bool,
):
    last_exc: Exception | None = None
    for alias in aliases:
        try:
            return alias, _load_hf_split(repo, config, alias, streaming=streaming)
        except Exception as exc:  # split may not exist
            last_exc = exc
    if last_exc is not None:
        print(f"[dataset] No split among {aliases} found for {repo}: {last_exc}")
    return None, None


def _carve_validation_from_train(train_ds, n_val: int, seed: int = 42):
    """Deterministically split off a validation subset when none is official."""
    n_total = len(train_ds)
    if n_total < 2:
        raise ValueError(
            f"Cannot carve validation from train split of size {n_total}"
        )
    n_take = min(int(n_val), max(1, n_total // 5), n_total - 1)
    rng = random.Random(seed)
    val_indices = sorted(rng.sample(range(n_total), n_take))
    val_set = set(val_indices)
    train_indices = [i for i in range(n_total) if i not in val_set]
    return train_ds.select(train_indices), train_ds.select(val_indices)


def _load_parquet_direct(
    source: str,
    repo: str,
    cfg: dict[str, Any],
    *,
    config: str | None = None,
    streaming: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Download ONLY train and validation parquet shards directly via huggingface_hub.

    Avoids ``load_dataset(repo, config)`` downloading unused splits (e.g., WAXAL's
    76,738-row ``unlabeled`` split and ``test`` split) and bypasses dataset-card
    metadata bugs (e.g., ``turiabu/Sagalee`` under ``datasets 5.x``).
    """
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files

    all_files = list_repo_files(repo_id=repo, repo_type="dataset")
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {repo}")

    # Narrow to the requested config prefix when provided (e.g. orm_asr -> /orm/orm-)
    if config:
        lang = config.split("_")[0].lower()
        narrowed = [
            f for f in parquet_files
            if f"/{lang}/" in f.lower() or f.lower().startswith(f"{lang}-") or f"/{lang}-" in f.lower()
        ]
        # Prefer ASR subdir over TTS if both exist
        asr_narrowed = [f for f in narrowed if "/asr/" in f.lower()]
        if asr_narrowed:
            parquet_files = asr_narrowed
        elif narrowed:
            parquet_files = narrowed

    def match_split(aliases: tuple[str, ...]) -> list[str]:
        matched: list[str] = []
        for f in parquet_files:
            base = Path(f).name.lower()
            for alias in aliases:
                if (
                    base.startswith(f"{alias}-")
                    or base.startswith(f"{alias}_")
                    or base == f"{alias}.parquet"
                    or f"-{alias}-" in base
                    or f"_{alias}_" in base
                    or f"-{alias}.parquet" in base
                ):
                    matched.append(f)
                    break
        return matched

    train_files = match_split(TRAIN_ALIASES)
    val_files = match_split(VAL_ALIASES)
    if not train_files:
        raise ValueError(
            f"Direct parquet loader for {source} ({repo}, config={config!r}) found no "
            f"train parquet files among: {parquet_files[:20]}"
        )

    print(
        f"[dataset:{source}] Using direct parquet loader "
        f"(train={len(train_files)} files, val={len(val_files)} files; "
        "test & unlabeled untouched)"
    )

    if streaming:
        train_urls = [
            f"https://huggingface.co/datasets/{repo}/resolve/main/{f}"
            for f in train_files
        ]
        train_ds = load_dataset(
            "parquet", data_files={"train": train_urls}, split="train", streaming=True
        )
        val_ds = None
        if val_files:
            val_urls = [
                f"https://huggingface.co/datasets/{repo}/resolve/main/{f}"
                for f in val_files
            ]
            val_ds = load_dataset(
                "parquet",
                data_files={"validation": val_urls},
                split="validation",
                streaming=True,
            )
    else:
        local_train = [
            hf_hub_download(repo_id=repo, filename=f, repo_type="dataset")
            for f in train_files
        ]
        train_ds = load_dataset(
            "parquet", data_files={"train": local_train}, split="train"
        )
        val_ds = None
        if val_files:
            local_val = [
                hf_hub_download(repo_id=repo, filename=f, repo_type="dataset")
                for f in val_files
            ]
            val_ds = load_dataset(
                "parquet", data_files={"validation": local_val}, split="validation"
            )

    info: dict[str, Any] = {
        "repo": repo,
        "config": config,
        "loader": "parquet_direct",
        "train_files": len(train_files),
        "val_files": len(val_files),
        "available_splits": [
            s for s, files in (("train", train_files), ("validation", val_files)) if files
        ],
        "train_split": "train",
        "val_split": "validation" if val_ds is not None else None,
        "val_origin": "official" if val_ds is not None else "missing",
    }

    if val_ds is None and not streaming:
        train_ds, val_ds = _carve_validation_from_train(
            train_ds, int(cfg["val_subset_per_source"])
        )
        info["val_origin"] = "carved_from_train"
        print(
            f"[dataset:{source}] WARNING: no validation parquet found; carved "
            f"{len(val_ds)} deterministic validation rows from train"
        )

    return {"train": train_ds, "val": val_ds}, info


def load_source_datasets(
    source: str,
    repo: str,
    config: str | None,
    cfg: dict[str, Any],
    *,
    streaming: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load train and validation splits for one source dataset.

    Prefers direct parquet downloading so we NEVER download unused ``unlabeled``
    or ``test`` splits and avoid ``datasets 5.x`` metadata bugs.
    """
    try:
        return _load_parquet_direct(source, repo, cfg, config=config, streaming=streaming)
    except Exception as exc:
        print(
            f"[dataset:{source}] Direct parquet loader failed ({exc}); "
            "falling back to load_dataset()"
        )

    split_names = _discover_split_names(repo, config)
    info: dict[str, Any] = {"repo": repo, "config": config, "available_splits": split_names}

    train_ds = None
    val_ds = None
    train_split = None
    val_split = None

    if split_names:
        print(f"[dataset] {source}: available splits={split_names}")
        train_split = _pick_split_name(split_names, TRAIN_ALIASES)
        val_split = _pick_split_name(split_names, VAL_ALIASES)
        if train_split is None:
            raise ValueError(
                f"{source} ({repo}) has no train split; available splits: {split_names}"
            )
        print(f"[dataset] {source}: loading train split {train_split!r}")
        train_ds = _load_hf_split(repo, config, train_split, streaming=streaming)
        if val_split is not None:
            print(f"[dataset] {source}: loading validation split {val_split!r}")
            val_ds = _load_hf_split(repo, config, val_split, streaming=streaming)
    else:
        train_split, train_ds = _try_load_split_aliases(
            repo, config, TRAIN_ALIASES, streaming=streaming
        )
        if train_ds is None:
            raise ValueError(
                f"Could not load train split from {source} ({repo}); splits unknown: {split_names}"
            )
        val_split, val_ds = _try_load_split_aliases(
            repo, config, VAL_ALIASES, streaming=streaming
        )
        print(f"[dataset] {source}: selected train split={train_split!r}, val split={val_split!r}")

    if val_ds is None:
        if streaming:
            print(
                f"[dataset] WARNING: {source} has no validation split; "
                "streaming run will skip validation for this source"
            )
            info["val_origin"] = "missing"
        else:
            original_train = train_ds
            train_ds, val_ds = _carve_validation_from_train(
                original_train, int(cfg["val_subset_per_source"])
            )
            info["val_origin"] = "carved_from_train"
            print(
                f"[dataset] WARNING: {source} has no validation split; carved "
                f"{len(val_ds)} deterministic validation rows from train"
            )
    else:
        info["val_origin"] = "official"

    info["train_split"] = train_split
    info["val_split"] = val_split
    return {"train": train_ds, "val": val_ds}, info


def _feature_names(ds) -> list[str]:
    names = getattr(ds, "column_names", None)
    if names:
        return list(names)
    features = getattr(ds, "features", None)
    if features is not None:
        try:
            return [str(name) for name in features.keys()]
        except Exception:  # pragma: no cover
            pass
    return []


def detect_columns(ds, source: str, split_kind: str) -> dict[str, str | None]:
    """Dynamically detect transcript/speaker/ID/audio column names and log them."""
    names = _feature_names(ds)
    lower_map = {name.lower(): name for name in names}

    def pick(
        candidates: tuple[str, ...],
        kind: str,
        *,
        required: bool = False,
        default: str | None = None,
    ) -> str | None:
        for candidate in candidates:
            if candidate in lower_map:
                return lower_map[candidate]
        if required:
            raise ValueError(
                f"Could not detect {kind} column for {source}/{split_kind}; "
                f"available columns: {names}"
            )
        if default is not None:
            print(
                f"[columns:{source}/{split_kind}] WARNING: no {kind} column found; "
                f"using default {default!r}"
            )
        return default

    columns = {
        "audio": pick(AUDIO_CANDIDATES, "audio", required=True),
        "transcript": pick(TRANSCRIPT_CANDIDATES, "transcript", required=True),
        "speaker": pick(
            SPEAKER_CANDIDATES, "speaker", required=False, default=None
        ),
        "id": pick(ID_CANDIDATES, "id", required=False, default=None),
    }
    print(
        f"[columns:{source}/{split_kind}] available={names} -> "
        f"transcript={columns['transcript']!r}, speaker={columns['speaker']!r}, "
        f"id={columns['id']!r}, audio={columns['audio']!r}"
    )
    if columns["speaker"] is None:
        print(
            f"[columns:{source}/{split_kind}] speaker column not found; "
            "using 'unknown' for speaker_id"
        )
    if columns["id"] is None:
        print(
            f"[columns:{source}/{split_kind}] ID column not found; "
            "generating synthetic utterance IDs"
        )
    return columns


# ---------------------------------------------------------------------------
# Row processing
# ---------------------------------------------------------------------------


def new_process_stats() -> dict[str, Any]:
    return {
        "seen": 0,
        "kept": 0,
        "dropped_total": 0,
        "dropped": {reason: 0 for reason in DROPPED_REASONS},
        "digit_count": 0,
        "digit_utterances": 0,
        "hours": 0.0,
        "char_histogram": Counter(),
    }


def _mark_dropped(stats: dict[str, Any], reason: str) -> None:
    stats["dropped"][reason] += 1
    stats["dropped_total"] += 1


def _extract_audio(audio_value: Any, target_sr: int) -> tuple[np.ndarray, int]:
    """Extract a mono float32 array and sampling rate from a dataset row value."""
    import soundfile as sf  # local import keeps module import light

    if audio_value is None:
        raise ValueError("audio value is None")

    if isinstance(audio_value, dict):
        array = audio_value.get("array")
        sampling_rate = audio_value.get("sampling_rate") or target_sr
        if array is None:
            raw_bytes = audio_value.get("bytes")
            path = audio_value.get("path")
            if raw_bytes is None and not path:
                raise ValueError("audio dict has neither array, bytes, nor path")
            source = io.BytesIO(raw_bytes) if raw_bytes is not None else path
            array, sampling_rate = sf.read(source, dtype="float32", always_2d=False)
        array = np.asarray(array, dtype=np.float32)
        sampling_rate = int(sampling_rate)
    elif isinstance(audio_value, (bytes, bytearray)):
        array, sampling_rate = sf.read(
            io.BytesIO(audio_value), dtype="float32", always_2d=False
        )
        array = np.asarray(array, dtype=np.float32)
        sampling_rate = int(sampling_rate)
    else:
        array = np.asarray(audio_value, dtype=np.float32)
        sampling_rate = target_sr

    if array.ndim > 1:
        # Audio(mono=True) should already downmix, but be defensive.
        array = array.mean(axis=1)
    array = np.ascontiguousarray(array.reshape(-1), dtype=np.float32)

    if sampling_rate != target_sr:
        import librosa

        array = librosa.resample(
            array, orig_sr=sampling_rate, target_sr=target_sr
        ).astype(np.float32)
        sampling_rate = target_sr

    return array, sampling_rate


def iter_canonical_records(
    ds,
    *,
    source: str,
    split_kind: str,
    cfg: dict[str, Any],
    columns: dict[str, str | None],
    locked_ids: set[str],
    excluded_ids: set[str],
    stats: dict[str, Any],
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield canonical records from one source/split, updating ``stats``."""
    from datasets import Audio

    target_sr = int(cfg["target_sr"])
    min_duration = float(cfg["min_duration_s"])
    max_duration = float(cfg["max_duration_s"])
    numeral_policy = str(cfg.get("numeral_policy", "drop_or_log"))

    audio_col = columns["audio"]
    text_col = columns["transcript"]
    speaker_col = columns["speaker"]
    id_col = columns["id"]
    assert audio_col is not None and text_col is not None

    try:
        audio_feature = Audio(sampling_rate=target_sr, mono=True, decode=False)
    except TypeError:  # pragma: no cover - older datasets versions
        audio_feature = Audio(sampling_rate=target_sr, decode=False)
    try:
        ds = ds.cast_column(audio_col, audio_feature)
    except Exception as exc:
        print(
            f"[audio:{source}/{split_kind}] WARNING: cast_column failed ({exc}); "
            "decoding rows without cast"
        )

    kept_iter = 0
    for idx, row in enumerate(ds):
        if limit is not None and stats["seen"] >= limit:
            break
        stats["seen"] += 1

        raw_id = row.get(id_col) if id_col else None
        if raw_id is None or not str(raw_id).strip():
            utt_id = f"{source}_{split_kind}_{idx:06d}"
        else:
            utt_id = str(raw_id).strip()
        _check_locked_overlap(utt_id, source, split_kind, locked_ids, excluded_ids)

        raw_value = row.get(text_col)
        if raw_value is None:
            _mark_dropped(stats, "empty_transcript")
            continue
        raw_text = str(raw_value)
        if not raw_text.strip():
            _mark_dropped(stats, "empty_transcript")
            continue

        norm_text, norm_stats = normalize_for_ctc(raw_text, numeral_policy)
        stats["digit_count"] += int(norm_stats["digit_count"])
        if norm_stats["digits_detected"]:
            stats["digit_utterances"] += 1
        if norm_text is None:
            _mark_dropped(stats, "numeral_drop")
            continue
        if not norm_text.strip():
            _mark_dropped(stats, "empty_after_norm")
            continue

        try:
            audio_value = row.get(audio_col)
            array, _ = _extract_audio(audio_value, target_sr)
        except Exception as exc:
            _mark_dropped(stats, "corrupt_audio")
            if stats["dropped"]["corrupt_audio"] <= 5:
                print(
                    f"[audio:{source}/{split_kind}] WARNING: dropping corrupt audio "
                    f"for {utt_id!r}: {exc}"
                )
            continue

        if array.size == 0 or not np.isfinite(array).all():
            _mark_dropped(stats, "corrupt_audio")
            continue

        duration_s = float(array.shape[0] / target_sr)
        if split_kind == "train" and not (min_duration <= duration_s <= max_duration):
            _mark_dropped(stats, "duration_filtered")
            continue

        speaker_value = row.get(speaker_col) if speaker_col else None
        if (
            speaker_value is None
            or (isinstance(speaker_value, float) and math.isnan(speaker_value))
            or not str(speaker_value).strip()
        ):
            speaker_id = "unknown"
        else:
            speaker_id = str(speaker_value).strip()

        stats["kept"] += 1
        stats["hours"] += duration_s / 3600.0
        stats["char_histogram"].update(norm_text)
        kept_iter += 1
        if kept_iter % 5000 == 0:
            print(
                f"[ingest:{source}/{split_kind}] processed={stats['seen']} "
                f"kept={stats['kept']} dropped={stats['dropped_total']}"
            )

        yield {
            "utt_id": utt_id,
            "source": source,
            "speaker_id": speaker_id,
            "audio": {"array": array, "sampling_rate": target_sr},
            "raw_text": raw_text,
            "norm_text": norm_text,
            "duration_s": duration_s,
        }


# ---------------------------------------------------------------------------
# Arrow shard writing
# ---------------------------------------------------------------------------


def make_features(target_sr: int):
    """Build Arrow schema using a plain struct for audio bytes (avoids torchcodec)."""
    del target_sr
    from datasets import Features, Value

    return Features(
        {
            "utt_id": Value("string"),
            "source": Value("string"),
            "speaker_id": Value("string"),
            "audio": {"bytes": Value("binary"), "path": Value("string")},
            "raw_text": Value("string"),
            "norm_text": Value("string"),
            "duration_s": Value("float32"),
        }
    )


def _records_to_dataset(records: list[dict[str, Any]], features):
    """Create a HF Dataset from canonical records with PCM_16 WAV bytes."""
    from datasets import Dataset
    import soundfile as sf

    encoded: list[dict[str, Any]] = []
    for record in records:
        new_record = dict(record)
        audio = new_record.get("audio")
        if isinstance(audio, dict) and audio.get("array") is not None:
            buffer = io.BytesIO()
            sf.write(
                buffer,
                np.asarray(audio["array"], dtype=np.float32),
                int(audio.get("sampling_rate", 16000)),
                format="WAV",
                subtype="PCM_16",
            )
            new_record["audio"] = {"bytes": buffer.getvalue(), "path": None}
        elif isinstance(audio, dict) and "bytes" in audio:
            new_record["audio"] = {
                "bytes": audio.get("bytes"),
                "path": audio.get("path"),
            }
        encoded.append(new_record)
    return Dataset.from_list(encoded, features=features)


class ShardWriter:
    """Write canonical records as temporary Arrow shards, then combine."""

    def __init__(
        self,
        temp_dir: Path,
        split_name: str,
        features,
        *,
        shard_size: int = 500,
    ) -> None:
        self.temp_dir = temp_dir
        self.split_name = split_name
        self.features = features
        self.shard_size = max(1, int(shard_size))
        self.buffer: list[dict[str, Any]] = []
        self.shard_paths: list[Path] = []
        self.shard_idx = 0
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def add(self, record: dict[str, Any]) -> None:
        self.buffer.append(record)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        path = self.temp_dir / f"{self.split_name}-{self.shard_idx:05d}"
        ds = _records_to_dataset(self.buffer, self.features)
        ds.save_to_disk(str(path))
        self.shard_paths.append(path)
        self.buffer = []
        self.shard_idx += 1

    def finalize(self, destination: Path):
        from datasets import Dataset, concatenate_datasets

        self.flush()
        if self.shard_paths:
            shards = [Dataset.load_from_disk(str(path)) for path in self.shard_paths]
            if len(shards) == 1:
                dataset = shards[0]
            else:
                dataset = concatenate_datasets(shards)
        else:
            dataset = Dataset.from_list([], features=self.features)

        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(destination))
        return dataset


# ---------------------------------------------------------------------------
# Summaries, stratified validation, and vocabulary
# ---------------------------------------------------------------------------


def summarize_split(
    stats_by_source: dict[str, dict[str, Any]], sources: tuple[str, ...]
) -> dict[str, Any]:
    total_utterances = 0
    total_hours = 0.0
    total_digits = 0
    total_digit_utterances = 0
    dropped_total = {reason: 0 for reason in DROPPED_REASONS}
    dropped_total["total"] = 0
    char_hist: Counter[str] = Counter()
    by_source: dict[str, Any] = {}

    for source in sources:
        stats = stats_by_source[source]
        by_source[source] = {
            "utterances": stats["kept"],
            "hours": round(stats["hours"], 6),
            "seen": stats["seen"],
            "dropped_counts": dict(stats["dropped"]),
            "dropped_total": stats["dropped_total"],
            "digit_count": stats["digit_count"],
            "digit_utterances": stats["digit_utterances"],
        }
        total_utterances += stats["kept"]
        total_hours += stats["hours"]
        total_digits += stats["digit_count"]
        total_digit_utterances += stats["digit_utterances"]
        for reason in DROPPED_REASONS:
            dropped_total[reason] += stats["dropped"][reason]
        dropped_total["total"] += stats["dropped_total"]
        char_hist.update(stats["char_histogram"])

    return {
        "utterances": total_utterances,
        "hours": round(total_hours, 6),
        "by_source": by_source,
        "dropped_counts": dropped_total,
        "digit_count": total_digits,
        "digit_utterance_count": total_digit_utterances,
        "char_histogram": dict(sorted(char_hist.items())),
    }


def select_stratified_val(
    val_ds,
    per_source: int,
    sources: tuple[str, ...] = ("waxal", "sagalee"),
    *,
    seed: int = 42,
):
    """Deterministically sample up to ``per_source`` rows per source from val."""
    source_values = val_ds["source"]
    utt_ids = val_ds["utt_id"]

    selected_indices: list[int] = []
    selected_by_source: dict[str, int] = {}
    for source in sources:
        indices = [i for i, value in enumerate(source_values) if value == source]
        if len(indices) < per_source:
            print(
                f"[stratified_val] WARNING: {source} validation has only "
                f"{len(indices)} utterances (< requested {per_source})"
            )
        ordered = sorted(indices, key=lambda i: str(utt_ids[i]))
        rng = random.Random(seed)
        rng.shuffle(ordered)
        chosen = ordered[:per_source]
        selected_indices.extend(chosen)
        selected_by_source[source] = len(chosen)

    selected_indices = sorted(selected_indices)
    subset = val_ds.select(selected_indices)
    return subset, selected_indices, selected_by_source


def summarize_selected_subset(
    val_ds,
    selected_indices: list[int],
    sources: tuple[str, ...] = ("waxal", "sagalee"),
) -> dict[str, Any]:
    source_values = val_ds["source"]
    duration_values = val_ds["duration_s"]
    norm_values = val_ds["norm_text"]

    total_hours = 0.0
    total_digits = 0
    total_digit_utterances = 0
    char_hist: Counter[str] = Counter()
    by_source: dict[str, Any] = {
        source: {"utterances": 0, "hours": 0.0} for source in sources
    }

    for idx in selected_indices:
        source = str(source_values[idx])
        duration = float(duration_values[idx])
        text = str(norm_values[idx])
        if source not in by_source:
            by_source[source] = {"utterances": 0, "hours": 0.0}
        by_source[source]["utterances"] += 1
        by_source[source]["hours"] += duration / 3600.0
        total_hours += duration / 3600.0
        digits = sum(1 for ch in text if ch.isdigit())
        total_digits += digits
        if digits:
            total_digit_utterances += 1
        char_hist.update(text)

    for values in by_source.values():
        values["hours"] = round(values["hours"], 6)

    return {
        "utterances": len(selected_indices),
        "hours": round(total_hours, 6),
        "by_source": by_source,
        "dropped_counts": {reason: 0 for reason in DROPPED_REASONS} | {"total": 0},
        "digit_count": total_digits,
        "digit_utterance_count": total_digit_utterances,
        "char_histogram": dict(sorted(char_hist.items())),
    }


def write_vocab(
    train_summary: dict[str, Any],
    out_path: Path,
) -> dict[str, int]:
    """Build vocab.json strictly from combined_train text (never val/test)."""
    observed = set(train_summary["char_histogram"])
    vocab = build_ctc_vocab(observed, strict=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(vocab, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"[vocab] Wrote shared Qubee CTC vocabulary ({len(vocab)} tokens) to {out_path}")
    return vocab


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _print_dry_run_summary(source: str, split_kind: str, stats: dict[str, Any]) -> None:
    print(
        f"[dry-run] {source}/{split_kind}: seen={stats['seen']} kept={stats['kept']} "
        f"dropped={stats['dropped_total']} hours={stats['hours']:.4f} "
        f"digits={stats['digit_count']} digit_utterances={stats['digit_utterances']} "
        f"drops={dict(stats['dropped'])}"
    )


def run(config_path: str | Path, dry_run_samples: int | None = None) -> int:
    cfg = load_config(config_path)
    hf_home = prepare_hf_env()

    storage_root = Path(cfg["storage_root"])
    out_dir = storage_root / "processed_arrow"

    locked_ids = load_locked_test_ids()
    excluded = load_excluded_test_clips()
    excluded_ids = set().union(*excluded.values()) if excluded else set()
    if locked_ids and excluded_ids:
        print(
            f"[manifests] Split hygiene guard active: "
            f"{len(locked_ids)} locked test IDs + {len(excluded_ids)} excluded test clips"
        )

    waxal_config = verify_waxal_config(cfg["waxal_repo"], cfg["waxal_config"])
    source_specs = {
        "waxal": {"repo": cfg["waxal_repo"], "config": waxal_config},
        "sagalee": {"repo": cfg["sagalee_repo"], "config": None},
    }
    sources = tuple(source_specs.keys())
    split_names = ("combined_train", "combined_val")
    split_kinds = ("train", "val")

    print(
        f"[config] storage_root={storage_root} target_sr={cfg['target_sr']} "
        f"duration=[{cfg['min_duration_s']}, {cfg['max_duration_s']}]s (train only) "
        f"numeral_policy={cfg['numeral_policy']!r} "
        f"val_subset_per_source={cfg['val_subset_per_source']}"
    )

    if dry_run_samples is not None:
        if int(dry_run_samples) <= 0:
            raise ValueError("--dry-run-samples must be a positive integer")
        limit = int(dry_run_samples)
        print(f"[dry-run] Processing at most {limit} samples per source/split")
        for source, spec in source_specs.items():
            data, info = load_source_datasets(
                source,
                spec["repo"],
                spec["config"],
                cfg,
                streaming=True,
            )
            print(f"[dry-run] {source} split info: {info}")
            for split_kind in split_kinds:
                ds = data.get(split_kind)
                if ds is None:
                    print(f"[dry-run] {source}/{split_kind}: no split available; skipping")
                    continue
                columns = detect_columns(ds, source, split_kind)
                stats = new_process_stats()
                shown = 0
                for record in iter_canonical_records(
                    ds,
                    source=source,
                    split_kind=split_kind,
                    cfg=cfg,
                    columns=columns,
                    locked_ids=locked_ids,
                    excluded_ids=excluded_ids,
                    stats=stats,
                    limit=limit,
                ):
                    if shown < 3:
                        shown += 1
                        print(
                            f"[dry-run] sample {shown}: utt_id={record['utt_id']!r} "
                            f"source={record['source']} speaker={record['speaker_id']!r} "
                            f"duration_s={record['duration_s']:.3f} "
                            f"audio_samples={len(record['audio']['array'])} "
                            f"raw={record['raw_text']!r} norm={record['norm_text']!r}"
                        )
                _print_dry_run_summary(source, split_kind, stats)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    features = make_features(int(cfg["target_sr"]))

    with tempfile.TemporaryDirectory(
        prefix=".arrow_shards_", dir=str(storage_root)
    ) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        writers = {
            "combined_train": ShardWriter(temp_dir, "combined_train", features),
            "combined_val": ShardWriter(temp_dir, "combined_val", features),
        }
        stats_by_split_source: dict[str, dict[str, dict[str, Any]]] = {
            "combined_train": {},
            "combined_val": {},
        }
        source_split_info: dict[str, Any] = {}

        for source, spec in source_specs.items():
            data, info = load_source_datasets(
                source,
                spec["repo"],
                spec["config"],
                cfg,
                streaming=False,
            )
            source_split_info[source] = info
            for split_kind, split_name in zip(split_kinds, split_names):
                ds = data.get(split_kind)
                if ds is None:
                    raise ValueError(
                        f"{source} has no {split_kind} split; available info: {info}"
                    )
                columns = detect_columns(ds, source, split_kind)
                stats = new_process_stats()
                writer = writers[split_name]
                for record in iter_canonical_records(
                    ds,
                    source=source,
                    split_kind=split_kind,
                    cfg=cfg,
                    columns=columns,
                    locked_ids=locked_ids,
                    excluded_ids=excluded_ids,
                    stats=stats,
                ):
                    writer.add(record)
                stats_by_split_source[split_name][source] = stats
                print(
                    f"[ingest] {source}/{split_kind} -> {split_name}: "
                    f"kept={stats['kept']} seen={stats['seen']} "
                    f"dropped={stats['dropped_total']} "
                    f"hours={stats['hours']:.4f} digits={stats['digit_count']} "
                    f"drops={dict(stats['dropped'])}"
                )
            # Release dataset references before processing the next source.
            data.clear()

        combined_train = writers["combined_train"].finalize(out_dir / "combined_train")
        combined_val = writers["combined_val"].finalize(out_dir / "combined_val")

        train_summary = summarize_split(
            stats_by_split_source["combined_train"], sources
        )
        val_summary = summarize_split(stats_by_split_source["combined_val"], sources)

        per_source = int(cfg["val_subset_per_source"])
        subset, selected_indices, selected_by_source = select_stratified_val(
            combined_val, per_source, sources=sources, seed=42
        )
        print(
            f"[stratified_val] Selected {len(subset)} utterances: {selected_by_source}"
        )
        subset_dest = out_dir / "stratified_val_2k"
        if subset_dest.exists():
            shutil.rmtree(subset_dest)
        subset.save_to_disk(str(subset_dest))
        subset_summary = summarize_selected_subset(
            combined_val, selected_indices, sources=sources
        )

        vocab_path = out_dir / "tokenizer" / "vocab.json"
        vocab = write_vocab(train_summary, vocab_path)

    split_summaries = {
        "combined_train": train_summary,
        "combined_val": val_summary,
        "stratified_val_2k": subset_summary,
    }

    summary = {
        "config": {
            "config_path": cfg.get("_config_path"),
            "storage_root": str(storage_root),
            "target_sr": int(cfg["target_sr"]),
            "min_duration_s": float(cfg["min_duration_s"]),
            "max_duration_s": float(cfg["max_duration_s"]),
            "val_subset_per_source": int(cfg["val_subset_per_source"]),
            "numeral_policy": cfg["numeral_policy"],
            "waxal_repo": cfg["waxal_repo"],
            "waxal_config": waxal_config,
            "sagalee_repo": cfg["sagalee_repo"],
            "hf_home": hf_home,
        },
        "sources": source_split_info,
        "manifests": {
            "locked_test_ids_count": len(locked_ids),
            "excluded_test_clips": {
                source: len(values) for source, values in sorted(excluded.items())
            },
            "split_hygiene_passed": True,
        },
        "hours": {name: info["hours"] for name, info in split_summaries.items()},
        "utterance_counts": {
            name: info["utterances"] for name, info in split_summaries.items()
        },
        "dropped_counts": {
            name: info["dropped_counts"] for name, info in split_summaries.items()
        },
        "digit_count": {
            name: info["digit_count"] for name, info in split_summaries.items()
        },
        "digit_utterance_count": {
            name: info["digit_utterance_count"] for name, info in split_summaries.items()
        },
        "char_histogram": {
            name: info["char_histogram"] for name, info in split_summaries.items()
        },
        "splits": split_summaries,
        "vocab": {
            "path": str(vocab_path),
            "size": len(vocab),
        },
        "arrow_paths": {
            "combined_train": str(out_dir / "combined_train"),
            "combined_val": str(out_dir / "combined_val"),
            "stratified_val_2k": str(subset_dest),
        },
    }

    summary_path = out_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(
        f"[done] Wrote Arrow datasets to {out_dir} "
        f"(train={train_summary['utterances']} utts/{train_summary['hours']:.2f}h, "
        f"val={val_summary['utterances']} utts/{val_summary['hours']:.2f}h, "
        f"val_2k={subset_summary['utterances']} utts/{subset_summary['hours']:.2f}h)"
    )
    print(f"[done] Wrote {summary_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest and harmonize WAXAL and Sagalee into canonical 16 kHz Arrow datasets."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to data harmonization YAML config.",
    )
    parser.add_argument(
        "--dry-run-samples",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N samples per source/split and do not write Arrow datasets.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args.config, args.dry_run_samples)
    except SplitHygieneError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
