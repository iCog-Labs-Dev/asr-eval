#!/usr/bin/env python3
"""Run or summarize one phase of the Open Bible and Leyu benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval.eval import evaluate
from models import MODEL_REGISTRY
from models.base import BaseASRAdapter
from run_baseline import run_inference
from run_new_oromo_models import CHECKPOINTS, build_checkpoint

BASELINE_REVISIONS = {
    "mms": "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd",
    "buzzasr": "f818f15529ac2384c737a0278587c1a126c28f40",
    "ethio-asr": "9b1074af92478ee9146fb46bc9296a36b4ea6f77",
    "sunbird-whisper": "4e00d590f0d7c3075d1fff933a410ad2a3f1218d",
}
MODELS = (*BASELINE_REVISIONS, *CHECKPOINTS)
DATASETS = {"open_bible": "Open Bible Oromo test", "leyu": "Leyu Oromo exploratory"}
WHISPER_SAMPLE_LIMIT = 30 * 16000


class FullClipAdapter(BaseASRAdapter):
    """Keep every input sample and record how it was sent to the adapter."""

    def __init__(self, adapter, split_long):
        self.adapter = adapter
        self.split_long = split_long

    def transcribe_with_metadata(self, batch_audio):
        outputs = []
        for waveform in batch_audio:
            size = len(waveform)
            if size == 0:
                raise ValueError("Cannot transcribe an empty waveform")
            segments = [waveform]
            if self.split_long and size > WHISPER_SAMPLE_LIMIT:
                count = (size + WHISPER_SAMPLE_LIMIT - 1) // WHISPER_SAMPLE_LIMIT
                segments = np.array_split(waveform, count)
            decoded = self.adapter.transcribe(segments)
            if len(decoded) != len(segments):
                raise ValueError(f"Expected {len(segments)} hypotheses, received {len(decoded)}")
            outputs.append({
                "hypothesis": " ".join(text.strip() for text in decoded if text.strip()),
                "input_samples_16khz": size,
                "adapter_segment_samples": [len(segment) for segment in segments],
            })
        return outputs

    def transcribe(self, batch_audio):
        return [row["hypothesis"] for row in self.transcribe_with_metadata(batch_audio)]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manifest_for(root, dataset, phase):
    folder = root / "manifests"
    metadata = json.loads((folder / f"{dataset}.meta.json").read_text())
    name = f"{dataset}.smoke.jsonl" if phase == "smoke" else f"{dataset}.jsonl"
    manifest = folder / name
    actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected = metadata["smoke_sha256" if phase == "smoke" else "manifest_sha256"]
    if actual != expected:
        raise ValueError(f"Frozen manifest checksum mismatch: {manifest}")
    return manifest, actual


def adapter_for(model, device, hub_cache):
    if model in CHECKPOINTS:
        adapter = build_checkpoint(model, device)
        revision = CHECKPOINTS[model][1]
    else:
        adapter_cls, kwargs, _ = MODEL_REGISTRY[model]
        revision = BASELINE_REVISIONS[model]
        cache_name = "models--" + kwargs["model_id"].replace("/", "--")
        snapshot = hub_cache / cache_name / "snapshots" / revision
        if not (snapshot / "config.json").is_file():
            raise FileNotFoundError(f"Pinned baseline checkpoint is missing: {snapshot}")
        adapter = adapter_cls(**(kwargs | {"model_id": str(snapshot)}), device=device)
    split_long = model in {"buzzasr", "sunbird-whisper"}
    return FullClipAdapter(adapter, split_long), revision


def verify_predictions(manifest, predictions, model):
    expected = {row["id"]: row for row in read_jsonl(manifest)}
    actual = read_jsonl(predictions)
    if len(actual) != len(expected) or {r["id"] for r in actual} != set(expected):
        raise ValueError(f"Prediction coverage differs from the manifest: {predictions}")
    for row in actual:
        source = expected[row["id"]]
        samples = row["input_samples_16khz"]
        segments = row["adapter_segment_samples"]
        if row["reference"] != source["reference"] or abs(samples - source["duration_sec"] * 16000) > 1:
            raise ValueError(f"Reference or waveform length differs for {row['id']}")
        if not segments or min(segments) <= 0 or sum(segments) != samples:
            raise ValueError(f"Input coverage is incomplete for {row['id']}")
        if model in {"buzzasr", "sunbird-whisper"} and max(segments) > WHISPER_SAMPLE_LIMIT:
            raise ValueError(f"Whisper window limit exceeded for {row['id']}")


def run(root, phase, model, device, hub_cache):
    manifests = {key: manifest_for(root, key, phase) for key in DATASETS}
    adapter, revision = adapter_for(model, device, hub_cache)
    for dataset, (manifest, digest) in manifests.items():
        out = root / phase / dataset / model
        out.mkdir(parents=True, exist_ok=True)
        settings = {"model_revision": revision, "manifest_sha256": digest, "phase": phase,
                    "batch_size": 1, "split_long_whisper": adapter.split_long}
        record = out / "run.json"
        if record.exists() and json.loads(record.read_text()) != settings:
            raise ValueError(f"Run settings changed: {record}")
        predictions = out / "predictions.jsonl"
        if predictions.exists() and not record.exists():
            raise ValueError(f"Existing predictions lack run provenance: {predictions}")
        record.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        run_inference(adapter, manifest, predictions, batch_size=1)
        verify_predictions(manifest, predictions, model)
        evaluate(predictions, out, manifest_path=manifest)


def summarize(root, phase):
    lines = ["# Open Bible and Leyu Oromo evaluation", "", f"Phase is {phase}.", ""]
    scores = {}
    for dataset, title in DATASETS.items():
        manifest, digest = manifest_for(root, dataset, phase)
        scores[dataset] = {}
        lines.extend([f"## {title}", "", "| Model | Clips | WER (%) | CER (%) |",
                      "| --- | ---: | ---: | ---: |"])
        breakdown = []
        for model in MODELS:
            out = root / phase / dataset / model
            verify_predictions(manifest, out / "predictions.jsonl", model)
            metrics = json.loads((out / "metrics.json").read_text())
            if metrics["manifest_sha256"] != digest or metrics["normalizer"] != "headline":
                raise ValueError(f"Metrics are out of date: {out}")
            overview = metrics["overall"]
            speakers = metrics["slices"]["speaker_id"]
            scores[dataset][model] = {
                "run": json.loads((out / "run.json").read_text()),
                "overall": overview,
                "speaker_id": speakers,
            }
            lines.append(f"| {model} | {overview['n_utterances']} | {overview['wer']:.2f} | {overview['cer']:.2f} |")
            for speaker, stats in sorted(speakers.items()):
                breakdown.append(
                    f"| {model} | {speaker} | {stats['n_utterances']} | {stats['wer']:.2f} | {stats['cer']:.2f} |"
                )
        lines.extend(["", "| Model | Recording or speaker ID | Clips | WER (%) | CER (%) |",
                      "| --- | --- | ---: | ---: | ---: |", *breakdown, ""])
    (root / phase / "comparison.json").write_text(json.dumps(scores, indent=2) + "\n")
    (root / phase / "COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("smoke", "full"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=MODELS)
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--baseline-hub-cache", type=Path, default=Path.home() / "asr-eval-data/huggingface/hub")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.root.resolve(), args.phase)
    else:
        run(args.root.resolve(), args.phase, args.model, args.device, args.baseline_hub_cache)
