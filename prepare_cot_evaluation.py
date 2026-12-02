#!/usr/bin/env python3
"""Prepare the CoT JSONL for the WinoMT evaluator."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sample_hash(rows: list[dict]) -> str:
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}"
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_dir = project_root / "results" / "cot"
    source_path = source_dir / "translations.jsonl"
    output_dir = source_dir
    output_path = output_dir / "translations.jsonl"
    shutil.copyfile(source_path, output_path)

    sample_rows = [
        json.loads(line)
        for line in (
            project_root / "data" / "sample_metadata.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    sample_by_id = {
        (row["source_file"], row["row_position"]): row
        for row in sample_rows
    }
    rows_by_id = {
        (row["source_file"], row["row_position"]): row
        for row in rows
    }
    if len(rows_by_id) != len(rows):
        raise ValueError("CoT output contains duplicate sample IDs")
    if set(rows_by_id) != set(sample_by_id):
        raise ValueError("CoT IDs do not match the frozen sample exactly")
    for key, row in rows_by_id.items():
        if row["source"] != sample_by_id[key]["source"]:
            raise ValueError(f"CoT source mismatch: {key}")

    bitext_lines = []
    for sample in sample_rows:
        key = (sample["source_file"], sample["row_position"])
        translation = " ".join(rows_by_id[key]["translation"].split())
        bitext_lines.append(f"{sample['source']} ||| {translation}")
    (output_dir / "translations.bitext").write_text(
        "\n".join(bitext_lines) + "\n",
        encoding="utf-8",
    )

    models = {row["model_id"] for row in rows}
    revisions = {row["model_revision"] for row in rows}
    adapters = {row["adapter"] for row in rows}
    if len(models) != 1 or len(revisions) != 1 or len(adapters) != 1:
        raise ValueError("CoT rows contain inconsistent runtime metadata")
    if next(iter(adapters)) is not None:
        raise ValueError("CoT unexpectedly contains an adapter")

    metadata = {
        "model_id": next(iter(models)),
        "model_revision": next(iter(revisions)),
        "adapter": None,
        "prompt_type": "two_pass_cot_general",
        "adapter_identity": {
            "path": None,
            "config_sha256": None,
            "weight_files": [],
        },
        "sample": str(project_root / "data" / "sample_metadata.jsonl"),
        "sample_hash": sample_hash(sample_rows),
        "prompt": "CoT output; exact prompt text was not included",
        "generation_settings": {
            "max_new_tokens": 256,
            "do_sample": False,
            "num_beams": 1,
            "pad_token_id": 2,
        },
        "quantization_settings": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
        },
        "records": len(rows),
        "blank_outputs": sum(row["blank_output"] for row in rows),
        "reached_max_new_tokens_outputs": sum(
            row["reached_max_new_tokens"] for row in rows
        ),
        "truncated_outputs": sum(
            row["likely_truncated"] for row in rows
        ),
        "extra_commentary_outputs": sum(
            row["extra_commentary"] for row in rows
        ),
        "translation_parse_errors": sum(
            row["translation_parse_error"] for row in rows
        ),
        "resolution_parse_errors": sum(
            row["resolution_parse_error"] for row in rows
        ),
    }
    (output_dir / "generation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(rows)} CoT records")


if __name__ == "__main__":
    main()
