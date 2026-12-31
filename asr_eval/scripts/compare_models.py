"""Compare Phase A and B using matching cleaned test sets and scoring settings."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from rescore import DATASETS, MODELS, NORMALIZERS, ROOT
from eval.normalizer import NORMALIZER_VERSION
from models.finetuned_ctc import EXTENDED, ORIGINAL_TRACKS

TUNED = tuple(alias.replace("-", "_") for alias in ORIGINAL_TRACKS)
B2 = EXTENDED.replace("-", "_")


def read_metrics(folder, norm, meta):
    path = folder / "metrics.json"
    if norm != "headline":
        path = folder / f"norm_{norm}" / "metrics.json"
    data = json.loads(path.read_text())
    if (data["manifest_sha256"] != meta["sha256"]
            or data["normalizer"] != norm
            or data["normalizer_version"] != NORMALIZER_VERSION
            or data["keep_digits"] is not True
            or data["overall"]["n_utterances"] != meta["n_utterances"]):
        raise ValueError(f"Incompatible evaluation settings or test set: {path}")
    return data


def report(roots, datasets, output, *, limit=None):
    metrics = {}
    for ds in datasets:
        meta = json.loads((ROOT / "data" / "manifests" / f"{ds}_test_manifest_v2.meta.json").read_text())
        for model, root in roots.items():
            if limit:
                subset = root / ds / "subset.jsonl"
                meta = {"sha256": hashlib.sha256(subset.read_bytes()).hexdigest(),
                        "n_utterances": len(subset.read_text().splitlines())}
            for norm in NORMALIZERS:
                metrics[ds, model, norm] = read_metrics(root / ds / model, norm, meta)

    def overall(ds, model, norm="headline"):
        return metrics[ds, model, norm]["overall"]

    title = f"Smoke test (up to {limit} clips per dataset)" if limit else "Afaan Oromo ASR on cleaned v2 test sets"
    lines = [f"# {title}", "", "Rates are percentages. Lower is better. "
             "The fine-tuned models trained on WAXAL and Sagalee.", "",
             "| Dataset | Model | Clips | WER | CER | Hudhaa-blind WER | Hudhaa-blind CER |",
             "|---|---|---:|---:|---:|---:|---:|"]
    if B2 in roots:
        lines[2:2] = [
            "The cleaned v2 test sets were previously examined during Phase B. "
            "B2 was selected by validation macro WER. These results reuse the same test sets "
            "and do not provide independent confirmation on unseen data.", ""
        ]
    for ds in datasets:
        for model in sorted(roots, key=lambda m: overall(ds, m)["wer"]):
            h = overall(ds, model)
            b = overall(ds, model, "hudhaa_blind")
            lines.append(f"| {ds} | {model} | {h['n_utterances']} | {h['wer']:.2f} | "
                         f"{h['cer']:.2f} | {b['wer']:.2f} | {b['cer']:.2f} |")

    if len(datasets) > 1:
        lines.extend(["", "## Headline macro averages (equal dataset weights)", "",
                      "| Model | WER | CER |", "|---|---:|---:|"])
        for model in roots:
            wer, cer = (mean(overall(ds, model)[k] for ds in datasets) for k in ("wer", "cer"))
            lines.append(f"| {model} | {wer:.2f} | {cer:.2f} |")

    if MODELS.keys() <= roots.keys():
        lines.extend(["", "## Headline WER reduction against MMS and the best Phase A model", "",
                      "| Dataset | Model | Baseline | Percentage points | Relative (%) |",
                      "|---|---|---|---:|---:|"])
        for ds in datasets:
            best = min(MODELS, key=lambda m: overall(ds, m)["wer"])
            for model in (*TUNED, B2):
                if model not in roots:
                    continue
                for base in dict.fromkeys(["mms", best]):
                    old = overall(ds, base)["wer"]
                    diff = old - overall(ds, model)["wer"]
                    rel = f"{100 * diff / old:.2f}" if old else "undefined"
                    lines.append(f"| {ds} | {model} | {base} | {diff:.2f} | {rel} |")

    if "sagalee" in datasets:
        lines.extend(["", "## Sagalee headline results by dialect", "",
                      "| Dialect | Model | Clips | WER | CER |", "|---|---|---:|---:|---:|"])
        for model in roots:
            dialects = metrics["sagalee", model, "headline"]["slices"].get("dialect", {})
            for name, row in sorted(dialects.items()):
                lines.append(f"| {name} | {model} | {row['n_utterances']} | "
                             f"{row['wer']:.2f} | {row['cer']:.2f} |")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase_a = ROOT / "results" / "phase_a_v2"
    if not phase_a.exists():
        phase_a = ROOT / "result" / "phase_a_v2"
    parser.add_argument("--phase-a", type=Path, default=phase_a)
    parser.add_argument("--phase-b", type=Path, default=ROOT / "results" / "phase_b_v2")
    parser.add_argument("--phase-b2", type=Path, help="Include extended W2V-BERT from this results directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    roots = {**dict.fromkeys(MODELS, args.phase_a), **dict.fromkeys(TUNED, args.phase_b)}
    if args.phase_b2:
        roots[B2] = args.phase_b2
    filename = "FINAL_COMPARISON_B2.md" if args.phase_b2 else "FINAL_COMPARISON.md"
    report(roots, DATASETS, args.output or ROOT / "results" / filename)


if __name__ == "__main__":
    main()
