#!/usr/bin/env python
"""One-command Phase A pipeline: infer -> score -> summarize.

Stages are independent and communicate only through files on disk:

  JupyterHub (GPUs):  python scripts/run_pipeline.py --fresh
  Local (CPU only):   python scripts/run_pipeline.py --stages score,summarize
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_normalizers import compare_predictions  
from data.manifest import compute_sha256  
from eval.normalizer import NORMALIZERS  
from models import MODEL_REGISTRY  

DEFAULT_MODELS: list[str] = [k for k in MODEL_REGISTRY if "/" not in k]
DATASETS: tuple[str, ...] = ("sagalee", "waxal")
RESULTS_ROOT = ROOT / "results" / "phase_a"
MANIFEST_DIR = ROOT / "data" / "manifests"
SHA_FILE = RESULTS_ROOT / "MANIFESTS.sha256"

GROUP_TITLES: dict[str, str] = {
    "general": "General / Zero-Shot Baselines",
    "supervised_waxal": "Supervised (WAXAL-Trained) Models",
}


@dataclass(frozen=True)
class Job:
    model: str
    dataset: str

    @property
    def folder_name(self) -> str:
        return self.model.replace("/", "_").replace("-", "_")

    @property
    def group(self) -> str:
        return MODEL_REGISTRY[self.model][2]

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.folder_name}"

    @property
    def manifest(self) -> Path:
        return MANIFEST_DIR / f"{self.dataset}_test_manifest.jsonl"

    @property
    def out_dir(self) -> Path:
        return RESULTS_ROOT / self.dataset / self.folder_name

    @property
    def predictions(self) -> Path:
        return self.out_dir / "predictions.jsonl"


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def is_complete(job: Job) -> bool:
    """Predictions exist and cover every manifest utterance."""
    if not job.predictions.exists():
        return False
    return count_lines(job.predictions) == count_lines(job.manifest)


def verify_manifests(datasets: list[str], sha_path: Path = SHA_FILE) -> list[str]:
    """Verify test manifests against MANIFESTS.sha256 before inference."""
    if not sha_path.exists():
        return [f"Missing manifest checksum file: {sha_path}"]

    expected: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]

    errors: list[str] = []
    for ds in datasets:
        rel = f"data/manifests/{ds}_test_manifest.jsonl"
        manifest = ROOT / rel
        if not manifest.exists():
            errors.append(f"Missing manifest: {manifest}")
            continue
        if rel not in expected:
            errors.append(f"No SHA-256 entry for {rel} in {sha_path}")
            continue
        actual = compute_sha256(manifest)
        if actual != expected[rel]:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected[rel]}, got {actual}")
    return errors


def backup_results(results_root: Path = RESULTS_ROOT) -> Path | None:
    """Move existing results/phase_a to results/phase_a_prev_<timestamp>/."""
    if not results_root.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = results_root.parent / f"{results_root.name}_prev_{ts}"
    shutil.move(str(results_root), str(backup_dir))
    results_root.mkdir(parents=True, exist_ok=True)
    old_sha = backup_dir / "MANIFESTS.sha256"
    if old_sha.exists():
        shutil.copy2(str(old_sha), str(results_root / "MANIFESTS.sha256"))
    print(f"[fresh] backed up {results_root} -> {backup_dir}")
    return backup_dir


# ------------------------------- stage 1 ----------------------------------
def infer(jobs: list[Job], devices: list[str], batch_size: int, force: bool) -> list[str]:
    todo = [j for j in jobs if force or not is_complete(j)]
    for j in jobs:
        if j not in todo:
            print(f"[infer] skip (complete): {j.label}")
    if not todo:
        return []

    free: queue.Queue[str] = queue.Queue()
    for d in devices:
        free.put(d)

    def work(job: Job) -> str | None:
        dev = free.get()
        try:
            job.out_dir.mkdir(parents=True, exist_ok=True)
            log_path = job.out_dir / "infer.log"
            cmd = [
                sys.executable, str(ROOT / "scripts" / "run_baseline.py"),
                "--model", job.model,
                "--manifest", str(job.manifest),
                "--out", str(job.predictions),
                "--batch-size", str(batch_size),
                "--device", dev,
            ]
            print(f"[infer] start {job.label} on {dev}")
            with log_path.open("w", encoding="utf-8") as log:
                rc = subprocess.run(
                    cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            if rc == 0 and is_complete(job):
                print(f"[infer] done  {job.label}")
                return None
            job.predictions.unlink(missing_ok=True)
            tail = "".join(log_path.read_text(errors="replace").splitlines(True)[-12:])
            return f"{job.label}: exit={rc}, see {log_path}\n{tail}"
        finally:
            free.put(dev)

    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        return [e for e in ex.map(work, todo) if e]


# ------------------------------- stage 2 ----------------------------------
def score(jobs: list[Job], normalizers: list[str], keep_digits: bool) -> list[str]:
    from eval.eval import evaluate

    errors = []
    scored_preds: list[Path] = []
    for j in jobs:
        if not is_complete(j):
            errors.append(f"{j.label}: predictions missing or incomplete, cannot score")
            continue
        scored_preds.append(j.predictions)
        for norm in normalizers:
            out = j.out_dir if norm == "headline" else j.out_dir / f"norm_{norm}"
            print(f"[score] {j.label} ({norm})")
            evaluate(j.predictions, out, keep_digits=keep_digits, normalizer_name=norm)

    if scored_preds and set(normalizers) >= {"headline", "hudhaa_blind"}:
        compare_predictions(
            scored_preds,
            RESULTS_ROOT / "NORMALIZER_EFFECT.md",
            keep_digits=keep_digits,
        )
    return errors


# ------------------------------- stage 3 ----------------------------------
def _load(job: Job, norm: str) -> dict | None:
    d = job.out_dir if norm == "headline" else job.out_dir / f"norm_{norm}"
    p = d / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def summarize(jobs: list[Job], out_path: Path) -> list[str]:
    data = [(j, _load(j, "headline"), _load(j, "hudhaa_blind")) for j in jobs]
    data = [(j, mh, mb) for j, mh, mb in data if mh is not None]
    if not data:
        return ["no metrics.json found; run the score stage first"]

    lines = [
        "# Phase A Summary: Afaan Oromo ASR Baselines",
        "",
        "_Generated by `scripts/run_pipeline.py`; do not edit by hand._",
        "",
    ]

    for group_key in ("general", "supervised_waxal"):
        group_rows = [x for x in data if x[0].group == group_key]
        if not group_rows:
            continue
        lines.extend([
            f"## {GROUP_TITLES[group_key]}",
            "",
            "| Dataset | Model | n | Hours | Headline WER (%) | Headline CER (%) | Hudhaa-Blind WER (%) | Hudhaa-Blind CER (%) | Source |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for ds in DATASETS:
            ds_rows = sorted(
                (x for x in group_rows if x[0].dataset == ds),
                key=lambda x: x[1]["overall"]["wer"],
            )
            for j, mh, mb in ds_rows:
                o = mh["overall"]
                b_wer = f"{mb['overall']['wer']:.2f}" if mb else "n/a"
                b_cer = f"{mb['overall']['cer']:.2f}" if mb else "n/a"
                src = f"`{j.out_dir.relative_to(ROOT)}/metrics.json`"
                lines.append(
                    f"| {ds} | `{j.folder_name}` | {o['n_utterances']} | {o['total_hours']:.2f} | "
                    f"{o['wer']:.2f} | {o['cer']:.2f} | {b_wer} | {b_cer} | {src} |"
                )
        lines.append("")

    for ds in DATASETS:
        rows = [(j, mh) for j, mh, _ in data if j.dataset == ds]
        dialects = sorted({d for _, m in rows for d in m["slices"].get("dialect", {})} - {"unknown"})
        if not dialects:
            continue
        lines += [
            f"## {ds}: Per-Dialect Headline WER / CER (%)",
            "",
            "| Dialect | " + " | ".join(f"`{j.folder_name}`" for j, _ in rows) + " |",
            "| :--- |" + " ---: |" * len(rows),
        ]
        for d in dialects:
            cells = []
            for _, m in rows:
                s = m["slices"]["dialect"].get(d)
                cells.append(f"{s['wer']:.2f} / {s['cer']:.2f}" if s else "n/a")
            lines.append(f"| `{d}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend([
        "## Caveats & Dropped Baseline Note",
        "",
        "- **Sunbird Whisper-51 WAXAL Contamination Caveat:** `Sunbird/asr-whisper-51-african-languages` was fine-tuned on African speech corpora that may overlap with WAXAL; treat its WAXAL score as potentially in-domain/contaminated and rely on Sagalee for out-of-domain comparison.",
        "- **Dropped Baseline (`openai/whisper-large-v3`):** Whisper has no native `orm` language token. A 10-utterance Sagalee smoke test (`results/phase_a/sagalee/whisper_large_v3/smoke_test.jsonl`) showed wrong-script hallucinations (Arabic, Sinhala, Georgian, Gujarati) and phonetic Latin; literature reports `128.65%` WER on WAXAL Oromo (labeled as literature).",
    ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summarize] wrote {out_path}")
    return []


# --------------------------------- CLI ------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--stages",
        default="infer,score,summarize",
        help="comma list from: infer,score,summarize (default: all)",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=sorted(MODEL_REGISTRY),
    )
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument(
        "--devices",
        nargs="+",
        default=["cuda:0", "cuda:1"],
        help="one inference job runs per device at a time",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--normalizers",
        nargs="+",
        default=list(NORMALIZERS),
        choices=sorted(NORMALIZERS),
    )
    ap.add_argument("--drop-digits", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo inference even if complete")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="back up results/phase_a to results/phase_a_prev_<timestamp>/ and run from scratch",
    )
    args = ap.parse_args()

    stages = {s.strip() for s in args.stages.split(",")}
    bad = stages - {"infer", "score", "summarize"}
    if bad:
        ap.error(f"unknown stage(s): {sorted(bad)}")

    if args.fresh:
        backup_results()

    jobs = [Job(m, d) for d in args.datasets for m in args.models]
    errors: list[str] = []

    if "infer" in stages:
        manifest_errors = verify_manifests(args.datasets)
        if manifest_errors:
            print("\nMANIFEST CHECK FAILED:\n" + "\n".join(f"- {e}" for e in manifest_errors), file=sys.stderr)
            return 1
        errors += infer(jobs, args.devices, args.batch_size, force=args.force or args.fresh)

    if "score" in stages and not errors:
        errors += score(jobs, args.normalizers, keep_digits=not args.drop_digits)
    if "summarize" in stages and not errors:
        errors += summarize(jobs, RESULTS_ROOT / "SUMMARY.md")

    if errors:
        print("\nFAILURES:\n" + "\n".join(f"- {e}" for e in errors), file=sys.stderr)
        return 1
    print("\nPipeline finished OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
