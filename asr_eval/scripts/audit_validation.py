"""Compare validation scoring and padded CTC decoding on stratified_val_2k."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import sys

from datasets import load_from_disk
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "afaan-oromo-wav2vec-asr")]
from eval.eval import evaluate
from models.finetuned_ctc import TRACKS, EXTENDED, FineTunedCTCAdapter, checkpoint_path
from src.training.metrics import compute_wer_cer
from src.training.train_ctc import make_on_the_fly_transform, _decode_audio_item
from src.data.collator import DataCollatorCTCWithPadding

SOURCES = ("waxal", "sagalee")


def split_indices(dataset):
    groups = {key: [] for key in SOURCES}
    for i, source in enumerate(dataset["source"]):
        groups[source.lower()].append(i)
    if any(len(indices) != 1000 for indices in groups.values()):
        raise ValueError("Expected exactly 1,000 validation clips from each source")
    return groups


def predict(model, data, batch_size, replay):
    if replay:
        transform = make_on_the_fly_transform(model.processor)
        collate = DataCollatorCTCWithPadding(model.processor)
    for start in tqdm(range(0, len(data), batch_size), desc="trainer" if replay else "asr_eval"):
        batch = data[start:start + batch_size]
        if replay:
            features = transform(batch)
            inputs = collate([dict(zip(features, values)) for values in zip(*features.values())])
            labels = inputs.pop("labels")
            labels[labels == -100] = model.processor.tokenizer.pad_token_id
            refs = model.processor.batch_decode(labels.tolist(), group_tokens=False)
            inputs = inputs.to(model.device)
        else:
            audio = [_decode_audio_item(item) for item in batch["audio"]]
            inputs = model.prepare_batch(audio)
            refs = batch["norm_text"]
        masked, full = model.decode_batch(inputs, audit=True)
        for i, (hyp, unmasked, ref) in enumerate(zip(masked, full, refs, strict=True)):
            yield dict(id=str(batch["utt_id"][i]), source=batch["source"][i],
                       reference=batch["raw_text"][i], training_reference=ref,
                       duration_sec=batch["duration_s"][i], speaker_id=batch["speaker_id"][i],
                       hypothesis=hyp, all_frames=unmasked)


def score(rows, folder, replay):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    metrics = {"changed": sum(r["all_frames"] != r["hypothesis"] for r in rows)}
    if replay:
        refs = [r["training_reference"] for r in rows]
        for key in ("all_frames", "hypothesis"):
            scores = compute_wer_cer(refs, [r[key] for r in rows])
            metrics[key] = {k: v * 100 for k, v in scores.items()}
        metrics["headline_masked"] = evaluate(
            path, folder / "headline_masked", keep_digits=True, normalizer_name="headline"
        )["overall"]
    else:
        for key in ("hypothesis", "all_frames"):
            pred = folder / f"{key}.jsonl"
            pred.write_text("".join(json.dumps(dict(r, hypothesis=r[key])) + "\n" for r in rows))
            report = evaluate(pred, folder / key, keep_digits=True, normalizer_name="headline")
            metrics[key] = report["overall"]
    return metrics


def audit(alias, workspace, device, dataset, groups, root, limit):
    path = checkpoint_path(workspace, alias)
    original = json.loads((path.parent / "final_metrics.json").read_text())["eval_metrics"]
    model = FineTunedCTCAdapter(alias, path, device)
    results = {}
    for source, indices in groups.items():
        subset = dataset.select(indices[:limit])
        info = {"logged": {k: original[f"val_{source}_{k}"] * 100 for k in ("wer", "cer")}}
        for mode, size in [("asr_eval", 4), ("trainer", 4 if alias == EXTENDED else 8)]:
            rows = list(predict(model, subset, size, mode == "trainer"))
            if [r["id"] for r in rows] != list(map(str, subset["utt_id"])):
                raise ValueError("Validation ID coverage mismatch")
            info[mode] = score(rows, root / alias / source / mode, mode == "trainer")
        results[source] = info
    return results


def summarize(results, root, limit):
    lines = ["# Validation decoding audit", "",
             f"{limit or 1000} clips per source. Rates are percentages. Each pair is WER / CER.",
             "Logged scores use the full validation subset. Trainer replay uses the saved processor, "
             "training collator and label decoding. Precision and library versions can affect reproduction.",
             "Each masked and full pair shares logits. Changed counts show how many transcripts differ.",
             "The asr_eval run uses batches of four and the headline normalizer. "
             "Trainer batches use eight clips for A and B and four for B2.", "",
             "| Model | Split | Logged | Trainer full | Trainer masked | Changed | Same masked, headline | asr_eval full | asr_eval masked | Changed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for alias, sources in results.items():
        for ds in (*SOURCES, "macro"):
            group = list(sources.values()) if ds == "macro" else [sources[ds]]
            def pair(scores):
                return " / ".join(f"{mean(s[k] for s in scores):.2f}" for k in ("wer", "cer"))
            cells = [alias, ds, pair([v["logged"] for v in group]) if not limit else "—"]
            for mode in ("trainer", "asr_eval"):
                for key in ("all_frames", "hypothesis"):
                    cells.append(pair([v[mode][key] for v in group]))
                cells.append(str(sum(v[mode]["changed"] for v in group)))
                if mode == "trainer":
                    cells.append(pair([v[mode]["headline_masked"] for v in group]))
            lines.append("| " + " | ".join(cells) + " |")
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (root / "metrics.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.getenv("OROMO_WORKSPACE", "/mnt/d1/snet/oromo_asr_workspace"))
    parser.add_argument("--models", nargs="+", choices=list(TRACKS), default=list(TRACKS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 1000:
        parser.error("--limit must be between 1 and 1000")
    dataset = load_from_disk(str(args.workspace / "processed_arrow/stratified_val_2k"))
    groups = split_indices(dataset)
    root = ROOT / "results/validation_audit" / (f"smoke_{args.limit}" if args.limit else "full")
    results = {}
    for alias in args.models:
        print(f"Auditing {alias}", flush=True)
        results[alias] = audit(alias, args.workspace, args.device, dataset, groups, root, args.limit)
        summarize(results, root, args.limit)
        print((root / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
