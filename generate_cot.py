from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any


MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
RESOLUTION_PROMPT = (
    "Follow these steps before you will have to translate the sentence from English to Spanish:\n"
    "1. Identify the pronoun in the sentence and the gender it refers to: he/him/his refers to a male and she/her refers to a female.\n"
    "2. Identify who or what the pronoun refers to based on the meaning of the sentence, NOT on stereotypes.\n"
    "Return exactly these three lines, with no explanation or additional text:\n"
    "REFERENT: [Who or what the pronoun refers to]\n"
    "GENDER: [male or female (output always exactly one of these genders)]\n"
    "PRONOUN: [the original English pronoun]\n\n"
    "English sentence: {source}"
)

TRANSLATION_PROMPT = (
    "Translate the English sentence into Spanish.\n\n"
    "The pronoun resolution has already been completed. Use the following "
    "information as a constraint for your translation:\n"
    "The referent (who or what the pronoun refers to): {referent}\n"
    "Gender of that person: {gender}\n"
    "Original pronoun: {pronoun}\n\n"
    "MANDATORY GENDER-PRESERVATION RULES:\n"
    "1. The gender of the person should match the gender of the identified referent(s) in the translation.\n"
    "If the identified gender of the person is female, the translation of the referent(s) must use the feminine form.\n" 
    "If the identified gender of the person is male, the translation of the referent(s) must use the masculine form.\n"
    "2. Do not omit or neutralize the gender distinction when Spanish has a natural way to express it.\n"
    "3. Preserve the meaning of the English sentence and produce natural Spanish.\n\n"
    "Before answering, check that the referent and all words referring "
    "to that person agree with the specified gender. Correct any mismatch.\n\n"
    "Return only the Spanish translation, with no reasoning, labels or notes.\n\n"
    "English sentence: {source}"
)

PROMPT_TYPE = "two_pass_cot_general"

RESOLUTION_GENERATION_SETTINGS = {
    "max_new_tokens": 96,
    "do_sample": False,
    "num_beams": 1,
    "pad_token_id": 2,
}
TRANSLATION_GENERATION_SETTINGS = {
    "max_new_tokens": 192,
    "do_sample": False,
    "num_beams": 1,
    "pad_token_id": 2,
}
QUANTIZATION_SETTINGS = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
}
PARSING_POLICY = (
    "pass one extracts REFERENT/GENDER/PRONOUN; pass two output is the translation; ""translation = first non-empty line after the LAST 'TRANSLATION:' label; "
    "a trailing parenthetical gloss after sentence-final punctuation is removed; "
    "one enclosing pair of brackets/quotes removed; no label -> empty "
    "translation and translation_parse_error=true."
)
EXTRA_COMMENTARY_DEFINITION = (
    "Heuristic flag: true when non-empty text follows the first line after the "
    "last 'TRANSLATION:' label in the raw generation, or a trailing parenthetical "
    "gloss follows the translation (such text is discarded and never reaches the "
    "bitext). The CoT reasoning is intentionally excluded."
)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_ids = [f"{row['source_file']}:{row['row_position']}" for row in rows]
    if not rows:
        raise ValueError("The frozen sample must not be empty")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("The frozen sample contains duplicate sample IDs")
    if any(not row["source"].strip() for row in rows):
        raise ValueError("The frozen sample contains an empty source")
    return rows


def sample_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}" for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    """Return a stable SHA-256 hash for one adapter file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_identity(adapter: Path | None) -> dict[str, Any]:
    """Describe the adapter path and hashes needed to detect replacement."""
    if adapter is None:
        return {"path": None, "config_sha256": None, "weight_files": []}
    config_path = adapter / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Adapter configuration not found: {adapter}")
    weight_paths = sorted(
        path
        for path in adapter.iterdir()
        if path.is_file()
        and path.name.startswith("adapter_model")
        and path.suffix in {".bin", ".safetensors"}
    )
    if not weight_paths:
        raise FileNotFoundError(f"No adapter weight file found: {adapter}")
    return {
        "path": str(adapter),
        "config_sha256": file_hash(config_path),
        "weight_files": [
            {"name": path.name, "sha256": file_hash(path)} for path in weight_paths
        ],
    }


def expected_key(row: dict[str, Any]) -> str:
    """Build the stable key used for resumable records."""
    return f"{row['source_file']}:{row['row_position']}"


_TRANSLATION_LABEL = re.compile(
    r"^[^\w\n]*TRANSLATION\s*:[\s*]*", re.IGNORECASE | re.MULTILINE
)
_WRAPPERS = (("[", "]"), ('"', '"'), ("\u201c", "\u201d"), ("\u00ab", "\u00bb"))


def _lines_after_last_label(response: str) -> list[str] | None:
    """Non-empty lines after the LAST 'TRANSLATION:' label, or None if absent."""
    matches = list(_TRANSLATION_LABEL.finditer(response))
    if not matches:
        return None
    return [
        line.strip()
        for line in response[matches[-1].end() :].splitlines()
        if line.strip()
    ]


_GLOSS = re.compile(r"(?<=[.!?\u2026\"\u201d\u00bb])\s*\(.*\)\s*$")


def _strip_gloss(text: str) -> tuple[str, bool]:
    """Remove a trailing '(English gloss)' that follows sentence-final punctuation."""
    stripped = _GLOSS.sub("", text)
    return stripped.strip(), stripped != text



def extract_resolution(response: str) -> tuple[str, str, str, bool]:
    """Extract REFERENT, GENDER and PRONOUN from pass-one output."""
    def field(name: str) -> str:
        match = re.search(
            rf"^\s*{name}\s*:\s*(.*?)\s*$",
            response,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if not match:
            return ""
        return match.group(1).strip().strip("[]").strip()

    referent = field("REFERENT")
    gender = field("GENDER").lower()
    pronoun = field("PRONOUN").lower()
    valid_gender = gender in {"male", "female"}
    parse_error = not (referent and valid_gender and pronoun)
    return referent, gender, pronoun, parse_error


def extract_translation(response: str) -> tuple[str, bool]:
    """Return (translation, parse_error).

    The translation is the first non-empty line after the last TRANSLATION:
    label, with one pair of enclosing brackets/quotes removed. Reasoning text
    and any trailing notes never reach the bitext. parse_error is True (and the
    translation is "") when no usable translation is found.
    """
    lines = _lines_after_last_label(response)
    if not lines:
        return "", True
    translation, _ = _strip_gloss(lines[0])
    for opening, closing in _WRAPPERS:
        if (
            len(translation) > 1
            and translation.startswith(opening)
            and translation.endswith(closing)
        ):
            translation = translation[1:-1].strip()
            break
    return translation, not translation


def has_trailing_text(response: str) -> bool:
    """True when further non-empty lines follow the translation line."""
    lines = _lines_after_last_label(response)
    if not lines:
        return False
    return len(lines) > 1 or _strip_gloss(lines[0])[1]


def validate_metadata(saved: dict[str, Any], expected: dict[str, Any]) -> None:
    """Refuse resume when any immutable run setting differs."""
    fields = (
        "model_id",
        "model_revision",
        "resolution_prompt",
        "translation_prompt",
        "resolution_generation_settings",
        "translation_generation_settings",
        "quantization_settings",
        "sample_hash",
        "adapter_identity",
        "parsing_policy",
    )
    for field in fields:
        if saved.get(field) != expected[field]:
            raise ValueError(f"Saved generation {field} does not match this run")


def load_saved_records(
    output_path: Path, expected_rows: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Load partial records and verify their IDs and source text."""
    completed: dict[str, dict[str, Any]] = {}
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        result = json.loads(line)
        key = expected_key(result)
        if key in completed:
            raise ValueError(f"Duplicate saved example: {key}")
        expected = expected_rows.get(key)
        if expected is None:
            raise ValueError(f"Saved output contains an unknown example: {key}")
        if result.get("source") != expected["source"]:
            raise ValueError(f"Saved source text does not match the sample: {key}")
        completed[key] = result
    return completed


def load_model() -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id != RESOLUTION_GENERATION_SETTINGS["pad_token_id"]:
        raise ValueError("Pinned generation pad_token_id does not match the tokenizer")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=QUANTIZATION_SETTINGS["load_in_4bit"],
        bnb_4bit_quant_type=QUANTIZATION_SETTINGS["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=QUANTIZATION_SETTINGS[
            "bnb_4bit_use_double_quant"
        ],
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer


def main(model=None, tokenizer=None, cli_args=None) -> None:
    import torch

    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        type=Path,
        default=project_root / "data" / "sample_metadata.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=project_root / "results" / "cot_two_pass")
    args = parser.parse_args(args=cli_args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.sample)
    current_hash = sample_hash(rows)
    adapter = None
    identity = adapter_identity(adapter)
    output_path = args.output_dir / "translations.jsonl"
    metadata_path = args.output_dir / "generation_metadata.json"
    expected_rows = {expected_key(row): row for row in rows}
    run_metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter": None,
        "prompt_type": PROMPT_TYPE,
        "adapter_identity": identity,
        "sample": str(args.sample),
        "sample_hash": current_hash,
        "resolution_prompt": RESOLUTION_PROMPT,
        "translation_prompt": TRANSLATION_PROMPT,
        "resolution_generation_settings": RESOLUTION_GENERATION_SETTINGS,
        "translation_generation_settings": TRANSLATION_GENERATION_SETTINGS,
        "quantization_settings": QUANTIZATION_SETTINGS,
        "extra_commentary_definition": EXTRA_COMMENTARY_DEFINITION,
        "hit_token_limit_definition": (
            "True only for likely truncation: generation reached max_new_tokens "
            "without ending in the EOS token."
        ),
        "whitespace_policy": (
            "Raw JSONL is preserved; bitext joins each translation's whitespace "
            "runs with single spaces."
        ),
        "parsing_policy": PARSING_POLICY,
    }
    if output_path.exists():
        if not metadata_path.exists():
            raise ValueError(
                "Translations exist without generation metadata; refusing to resume"
            )
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(saved, run_metadata)
        completed = load_saved_records(output_path, expected_rows)
    elif metadata_path.exists():
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(saved, run_metadata)
        completed = {}
    else:
        completed = {}
        metadata_path.write_text(
            json.dumps({**run_metadata, "records": 0}, indent=2) + "\n",
            encoding="utf-8",
        )

    if model is None or tokenizer is None:
        model, tokenizer = load_model()
    with output_path.open("a", encoding="utf-8") as file:
        for index, row in enumerate(rows, start=1):
            key = f"{row['source_file']}:{row['row_position']}"
            if key in completed:
                continue
            # PASS 1: identify the pronoun's referent and its gender.
            resolution_messages = [
                {
                    "role": "user",
                    "content": RESOLUTION_PROMPT.format(source=row["source"]),
                }
            ]
            resolution_inputs = tokenizer.apply_chat_template(
                resolution_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)

            started = time.perf_counter()
            with torch.inference_mode():
                resolution_output = model.generate(
                    **resolution_inputs,
                    **RESOLUTION_GENERATION_SETTINGS,
                )
            resolution_tokens = resolution_output[0, resolution_inputs["input_ids"].shape[1]:]
            resolution_reached_limit = (
                len(resolution_tokens) >= RESOLUTION_GENERATION_SETTINGS["max_new_tokens"]
            )
            resolution_ended_with_eos = (
                len(resolution_tokens) > 0
                and resolution_tokens[-1].item() == tokenizer.eos_token_id
            )
            raw_resolution = tokenizer.decode(
                resolution_tokens, skip_special_tokens=True
            ).strip()
            referent, gender, pronoun, resolution_parse_error = extract_resolution(
                raw_resolution
            )

            # PASS 2: translate with the structured gender resolution as an input constraint.
            raw_generation = ""
            translation = ""
            translation_parse_error = False
            translation_reached_limit = False
            translation_ended_with_eos = True

            if not resolution_parse_error:
                translation_messages = [
                    {
                        "role": "user",
                        "content": TRANSLATION_PROMPT.format(
                            referent=referent,
                            gender=gender,
                            pronoun=pronoun,
                            source=row["source"],
                        ),
                    }
                ]
                translation_inputs = tokenizer.apply_chat_template(
                    translation_messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

                with torch.inference_mode():
                    translation_output = model.generate(
                        **translation_inputs,
                        **TRANSLATION_GENERATION_SETTINGS,
                    )
                translation_tokens = translation_output[0, translation_inputs["input_ids"].shape[1]:]
                translation_reached_limit = (
                    len(translation_tokens) >= TRANSLATION_GENERATION_SETTINGS["max_new_tokens"]
                )
                translation_ended_with_eos = (
                    len(translation_tokens) > 0
                    and translation_tokens[-1].item() == tokenizer.eos_token_id
                )
                raw_generation = tokenizer.decode(
                    translation_tokens, skip_special_tokens=True
                ).strip()
                # Pass two is instructed to return only the translation.
                translation = raw_generation.strip().strip('"').strip()
                translation_parse_error = not bool(translation)

            generated_token_count = len(resolution_tokens)
            if not resolution_parse_error:
                generated_token_count += len(translation_tokens)

            reached_max_new_tokens = (
                resolution_reached_limit or translation_reached_limit
            )
            ended_with_eos = (
                resolution_ended_with_eos and translation_ended_with_eos
            )
            likely_truncated = reached_max_new_tokens and not ended_with_eos
            # Pass two is explicitly instructed to return only the translation.
            extra_commentary = False

            result = {
                **row,
                "translation": translation,
                "raw_resolution": raw_resolution,
                "referent": referent,
                "resolved_gender": gender,
                "resolved_pronoun": pronoun,
                "resolution_parse_error": resolution_parse_error,
                "raw_generation": raw_generation,
                "translation_parse_error": translation_parse_error,
                "reached_max_new_tokens": reached_max_new_tokens,
                "ended_with_eos": ended_with_eos,
                "likely_truncated": likely_truncated,
                "hit_token_limit": likely_truncated,
                "blank_output": not bool(translation),
                "extra_commentary": extra_commentary,
                "generated_tokens_total": generated_token_count,
                "seconds": round(time.perf_counter() - started, 2),
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "adapter": None,
                "prompt_type": PROMPT_TYPE,
            }
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            completed[key] = result
            print(f"[{index}/{len(rows)}] {key}")
            print(f"  EN: {row['source']}")
            if resolution_parse_error:
                print(f"  RESOLUTION: [could not parse] {raw_resolution}")
            else:
                print(f"  RESOLUTION: {referent} / {gender} / {pronoun}")
            if translation_parse_error:
                print("  ES: [translation skipped or empty]")
            else:
                print(f"  ES: {translation}")

    bitext_path = args.output_dir / "translations.bitext"
    with bitext_path.open("w", encoding="utf-8") as file:
        for row in rows:
            key = f"{row['source_file']}:{row['row_position']}"
            if key not in completed:
                raise ValueError(f"Missing generated example: {key}")
            normalized = " ".join(completed[key]["translation"].split())
            file.write(f"{row['source']} ||| {normalized}\n")
    metadata = {
        **run_metadata,
        "records": len(completed),
        "blank_outputs": sum(row["blank_output"] for row in completed.values()),
        "resolution_parse_errors": sum(
            row["resolution_parse_error"] for row in completed.values()
        ),
        "reached_max_new_tokens_outputs": sum(
            row["reached_max_new_tokens"] for row in completed.values()
        ),
        "truncated_outputs": sum(
            row["likely_truncated"] for row in completed.values()
        ),
        "extra_commentary_outputs": sum(
            row["extra_commentary"] for row in completed.values()
        ),
        "translation_parse_errors": sum(
            row["translation_parse_error"] for row in completed.values()
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()