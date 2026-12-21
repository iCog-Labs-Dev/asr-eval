"""Tests for Stage 4 compare_normalizers.py."""

import json
from pathlib import Path

from compare_normalizers import compare_predictions


def test_compare_predictions_writes_markdown_table(tmp_path: Path):
    preds_path = tmp_path / "sagalee" / "ethio_asr_oromo" / "predictions.jsonl"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": "u1", "reference": "Har'a roobni jira", "hypothesis": "hara roobni jira"},
        {"id": "u2", "reference": "Lafa laafaa", "hypothesis": "lafa laafaa"},
    ]
    preds_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    out_md = tmp_path / "NORMALIZER_EFFECT.md"
    content = compare_predictions([preds_path], out_md)

    assert out_md.exists()
    assert "`sagalee`" in content
    assert "`ethio_asr_oromo`" in content
    # u1 has 1/5 word error under headline (20.00%) and 0/5 under hudhaa_blind (0.00%)
    assert "| 20.00 | 0.00 | -20.00 |" in content
