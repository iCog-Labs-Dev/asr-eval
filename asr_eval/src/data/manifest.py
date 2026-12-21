"""Manifest builder, validator, checksum writer, and real-data normalizer audit."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Iterable

import soundfile as sf

from eval.normalizer import (
    boundary_apostrophe_tokens,
    normalize_oromo,
    removed_chars,
    stripped_diacritics,
)

REQUIRED_KEYS = {"id", "audio_path", "reference", "duration_sec"}
MIN_DURATION_SEC = 0.5


def _resolve_audio_path(raw_path: str | Path, repo_root: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (repo_root / path)


def build_and_validate(
    raw_items: Iterable[dict],
    out_path: Path,
    repo_root: Path = Path("."),
) -> int:
    """Build a frozen JSONL manifest from raw items after verifying audio and schema."""
    seen_ids: set[str] = set()
    valid_lines: list[str] = []
    skipped_short = 0
    skipped_empty_ref = 0

    for item in raw_items:
        missing = REQUIRED_KEYS - item.keys()
        if missing:
            raise ValueError(f"Item {item.get('id')!r} missing required keys: {sorted(missing)}")

        utt_id = str(item["id"]).strip()
        if not utt_id:
            raise ValueError("Manifest item has empty 'id'")
        if utt_id in seen_ids:
            raise ValueError(f"Duplicate utterance ID found: {utt_id}")
        seen_ids.add(utt_id)

        audio_rel = Path(item["audio_path"])
        audio_abs = _resolve_audio_path(audio_rel, repo_root)
        if not audio_abs.exists():
            raise FileNotFoundError(f"Missing audio file: {audio_abs}")

        info = sf.info(str(audio_abs))
        if info.duration < MIN_DURATION_SEC:
            skipped_short += 1
            continue

        ref = str(item["reference"]).strip()
        if not ref or not normalize_oromo(ref):
            skipped_empty_ref += 1
            continue

        stored_path = (
            audio_abs.relative_to(repo_root).as_posix()
            if audio_abs.is_relative_to(repo_root)
            else audio_rel.as_posix()
        )

        record = {
            "id": utt_id,
            "audio_path": stored_path,
            "reference": ref,
            "duration_sec": round(float(info.duration), 3),
            "sample_rate": int(info.samplerate),
            "source": str(item.get("source") or "unknown").strip() or "unknown",
            "dialect": str(item.get("dialect") or "unknown").strip() or "unknown",
            "condition": str(item.get("condition") or "unknown").strip() or "unknown",
            "speaker_id": str(item.get("speaker_id") or "unknown").strip() or "unknown",
        }
        valid_lines.append(json.dumps(record, ensure_ascii=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        ("\n".join(valid_lines) + "\n") if valid_lines else "",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(valid_lines)} validated utterances to {out_path} "
        f"(skipped <{MIN_DURATION_SEC}s: {skipped_short}, empty ref: {skipped_empty_ref})"
    )
    return len(valid_lines)


def validate_manifest(manifest_path: Path, repo_root: Path = Path(".")) -> dict:
    """Validate a frozen test manifest and run the Qubee normalizer audit."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    seen_ids: set[str] = set()
    total_sec = 0.0
    n_utterances = 0
    n_refs_with_digits = 0
    removed_counter: Counter[str] = Counter()
    diacritic_counter: Counter[str] = Counter()
    boundary_tokens: list[str] = []
    dialect_counts: Counter[str] = Counter()
    condition_counts: Counter[str] = Counter()

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{manifest_path}:{line_no}: invalid JSON: {exc}") from exc

            if not isinstance(rec, dict):
                raise ValueError(f"{manifest_path}:{line_no}: expected JSON object")

            missing = REQUIRED_KEYS - rec.keys()
            if missing:
                raise ValueError(
                    f"{manifest_path}:{line_no}: missing required keys {sorted(missing)}"
                )

            utt_id = str(rec["id"]).strip()
            if not utt_id:
                raise ValueError(f"{manifest_path}:{line_no}: empty 'id'")
            if utt_id in seen_ids:
                raise ValueError(f"{manifest_path}:{line_no}: duplicate 'id' {utt_id!r}")
            seen_ids.add(utt_id)

            ref = rec["reference"]
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError(f"{manifest_path}:{line_no}: empty 'reference'")

            duration = rec["duration_sec"]
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or duration < MIN_DURATION_SEC
            ):
                raise ValueError(
                    f"{manifest_path}:{line_no}: invalid duration_sec {duration!r}"
                )

            audio_abs = _resolve_audio_path(rec["audio_path"], repo_root)
            if not audio_abs.exists():
                raise FileNotFoundError(
                    f"{manifest_path}:{line_no}: missing audio file {audio_abs}"
                )

            n_utterances += 1
            total_sec += float(duration)

            if any(ch.isdigit() for ch in ref):
                n_refs_with_digits += 1

            removed_counter.update(removed_chars(ref))
            diacritic_counter.update(stripped_diacritics(ref))
            boundary_tokens.extend(boundary_apostrophe_tokens(ref))
            dialect_counts[str(rec.get("dialect") or "unknown")] += 1
            condition_counts[str(rec.get("condition") or "unknown")] += 1

    if n_utterances == 0:
        raise ValueError(f"{manifest_path}: manifest contains zero utterances")

    return {
        "manifest": str(manifest_path),
        "n_utterances": n_utterances,
        "total_hours": round(total_sec / 3600.0, 4),
        "n_refs_with_digits": n_refs_with_digits,
        "removed_chars_top20": dict(removed_counter.most_common(20)),
        "stripped_diacritics": dict(diacritic_counter.most_common(20)),
        "boundary_apostrophe_count": len(boundary_tokens),
        "boundary_apostrophe_samples": boundary_tokens[:20],
        "dialects": dict(dialect_counts),
        "conditions": dict(condition_counts),
    }


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(manifest_paths: list[Path], out_path: Path) -> None:
    """Write SHA-256 checksums for one or more frozen manifest files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{compute_sha256(p)}  {p.as_posix()}" for p in manifest_paths]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and audit a test manifest JSONL.")
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--sha-out",
        type=Path,
        default=Path("results/phase_a/MANIFESTS.sha256"),
    )
    args = parser.parse_args()

    for manifest_path in args.manifest:
        summary = validate_manifest(manifest_path, repo_root=args.repo_root)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    write_checksums(args.manifest, args.sha_out)
    print(f"Wrote SHA-256 checksums to {args.sha_out}")


if __name__ == "__main__":
    main()
