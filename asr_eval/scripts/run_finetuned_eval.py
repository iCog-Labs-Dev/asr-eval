"""Run Phase B against the cleaned v2 manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from compare_models import report
from run_baseline import ROOT, resolve_device, run_inference
from eval.eval import evaluate
from models.finetuned_ctc import EXTENDED, ORIGINAL_TRACKS, FineTunedCTCAdapter, TRACKS, checkpoint_path
from rescore import DATASETS, NORMALIZERS

MANIFESTS = ROOT / "data" / "manifests"
RESULTS = ROOT / "results" / "phase_b_v2"
DECODER_VERSION = 2


def checked_manifest(dataset, directory=MANIFESTS):
    path = directory / f"{dataset}_test_manifest_v2.jsonl"
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Manifest checksum mismatch: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != meta["n_utterances"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid count or duplicate IDs: {path}")
    return path, rows


def prepare(dataset, root, limit, infer):
    path, rows = checked_manifest(dataset)
    if limit:
        rows = rows[:limit]
        path = root / dataset / "subset.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if infer:
        missing = [r["audio_path"] for r in rows if not (ROOT / r["audio_path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing {dataset} files, including {missing[0]}")
    return path, {r["id"]: r for r in rows}


def coverage(path, expected, resume=False):
    """Recover an interrupted append only during inference."""
    seen = set()
    if path.exists():
        with path.open("rb+" if resume else "rb") as stream:
            while line := stream.readline():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if not resume or line.endswith(b"\n"):
                        raise
                    stream.truncate(stream.tell() - len(line))
                    break
                key = row["id"]
                if key in seen or key not in expected:
                    raise ValueError(f"Duplicate or unexpected ID {key} in {path}")
                if row["reference"] != expected[key]["reference"] or not isinstance(row["hypothesis"], str):
                    raise ValueError(f"Invalid prediction for {key} in {path}")
                seen.add(key)
                if resume and not line.endswith(b"\n"):
                    stream.write(b"\n")
    if not resume and len(seen) != len(expected):
        raise ValueError(f"Incomplete predictions in {path}: {len(seen)}/{len(expected)}")
    return len(seen)


def bind_checkpoint(checkpoint, folder, manifest):
    # Prevent appending a new training run to an old predictions file.
    weights = checkpoint / "model.safetensors"
    stat = weights.stat()
    info = dict(decoder_version=DECODER_VERSION, weights=str(weights), size=stat.st_size, modified_ns=stat.st_mtime_ns,
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    marker = folder / "run.json"
    if marker.exists():
        if json.loads(marker.read_text()) == info:
            return
    elif not (folder / "predictions.jsonl").exists():
        folder.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(info, indent=2) + "\n")
        return
    raise ValueError(f"Run metadata mismatch in {folder}. Choose a new --results-root.")


def evaluate_track(alias, datasets, root, args):
    adapter = None
    checkpoint = checkpoint_path(args.workspace, alias)
    for dataset, (manifest, expected) in datasets.items():
        folder = root / dataset / alias.replace("-", "_")
        path = folder / "predictions.jsonl"
        print(f"[Phase B] {alias} / {dataset} ({len(expected)} clips)", flush=True)
        if "infer" in args.stages:
            bind_checkpoint(checkpoint, folder, manifest)
            if coverage(path, expected, resume=True) < len(expected):
                if adapter is None:
                    adapter = FineTunedCTCAdapter(alias, checkpoint, resolve_device(args.device))
                run_inference(adapter, manifest, path, batch_size=args.batch_size)
        elif json.loads((folder / "run.json").read_text()).get("decoder_version") != DECODER_VERSION:
            raise ValueError(f"Outdated predictions in {folder}. Rerun inference with a new --results-root.")
        coverage(path, expected)
        if "score" in args.stages:
            for norm in NORMALIZERS:
                out = folder if norm == "headline" else folder / f"norm_{norm}"
                report = evaluate(path, out, keep_digits=True, normalizer_name=norm,
                                  manifest_path=manifest)
                print(norm, report["overall"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.getenv(
        "OROMO_WORKSPACE", "/mnt/d1/snet/oromo_asr_workspace"))
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(TRACKS), default=ORIGINAL_TRACKS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stages", choices=["infer", "score", "infer,score"], default="infer,score")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    args.workspace = args.workspace.expanduser().resolve()
    extended = EXTENDED in args.models
    if extended and len(args.models) != 1:
        parser.error("Run --models w2vbert-ft-ext alone to isolate B2 predictions")
    default_root = RESULTS.with_name("phase_b2_v2") if extended else RESULTS
    root = (args.results_root or default_root).expanduser().resolve()
    if extended and root == RESULTS.resolve():
        parser.error("Use a separate B2 results directory to preserve Phase B")
    if args.limit:
        root = root / "smoke" / str(args.limit)
    # Phase A's shared audio loader resolves manifest paths from the project root.
    os.chdir(ROOT)
    datasets = {ds: prepare(ds, root, args.limit, "infer" in args.stages) for ds in args.datasets}
    for alias in args.models:
        evaluate_track(alias, datasets, root, args)
    if "score" in args.stages:
        roots = {alias.replace("-", "_"): root for alias in args.models}
        report(roots, datasets, root / "SUMMARY.md", limit=args.limit)


if __name__ == "__main__":
    main()
