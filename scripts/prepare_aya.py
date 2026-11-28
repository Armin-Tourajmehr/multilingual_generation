#!/usr/bin/env python3
"""Prepare Aya CSVs with Collection supplements for Estonian, Icelandic and Norwegian."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from datasets import load_dataset

from src.config import load_config


# Dataset language codes (mostly ISO 639-3) -> project codes (ISO 639-1).
# Only Standard Arabic (arb) is allowed to map to project language "ar".
STRICT_ARABIC_CODE = "arb"
COLLECTION_DATASET = "CohereLabs/aya_collection_language_split"
COLLECTION_CONFIGS = {"et": "estonian", "is": "icelandic", "no": "norwegian"}

# Other Arabic varieties and the Arabic macrolanguage are excluded.
EXCLUDED_ARABIC_CODES = {
    "ar", "ara",
    "arz", "ary", "ars",
    "ajp", "acq", "apc",
    "aeb", "acm",
}

# Dataset language codes -> project language codes.
# Arabic is deliberately excluded from this general mapping.
AYA_CODE_TO_ISO1 = {
    "ben": "bn", "bn": "bn",
    "ell": "el", "gre": "el", "el": "el",
    "est": "et", "et": "et",
    "isl": "is", "ice": "is", "is": "is",
    "nor": "no", "no": "no",
    "swe": "sv", "sv": "sv",
    "dan": "da", "da": "da",
    "eng": "en", "en": "en",
    "spa": "es", "es": "es",
    "eus": "eu", "baq": "eu", "eu": "eu",
    "pes": "fa", "fas": "fa", "per": "fa", "fa": "fa",
    "fra": "fr", "fre": "fr", "fr": "fr",
    "hin": "hi", "hi": "hi",
    "ind": "id", "id": "id",
    "mal": "ml", "ml": "ml",
    "mar": "mr", "mr": "mr",
    "npi": "ne", "nep": "ne", "ne": "ne",
    "por": "pt", "pt": "pt",
    "swh": "sw", "swa": "sw", "sw": "sw",
    "tam": "ta", "ta": "ta",
    "tel": "te", "te": "te",
    "urd": "ur", "ur": "ur",
    "vie": "vi", "vi": "vi",
    "zho": "zh", "chi": "zh", "cmn": "zh", "zh": "zh",
    "jpn": "ja", "ja": "ja",
}


def _map_aya_language_code(value: object) -> str | None:
    if pd.isna(value):
        return None

    code = str(value).strip().lower()

    # Strict Arabic rule: only Standard Arabic is accepted.
    if code == STRICT_ARABIC_CODE:
        return "ar"

    # Explicitly reject Arabic dialects and the Arabic macrolanguage.
    if code in EXCLUDED_ARABIC_CODES:
        return None

    mapped = AYA_CODE_TO_ISO1.get(code)

    if mapped is not None:
        return mapped

    # Fallback for other languages only.
    try:
        import pycountry

        language = pycountry.languages.get(alpha_3=code)

        if language is not None and hasattr(language, "alpha_2"):
            alpha_2 = str(language.alpha_2)

            # Never let the fallback map another code to Arabic.
            if alpha_2 == "ar":
                return None

            return alpha_2

    except ImportError:
        pass

    # Two-letter fallback, explicitly excluding Arabic.
    if len(code) == 2 and code != "ar":
        return code

    return None


def _load_collection_language(language: str, language_name: str, max_samples: int, seed: int) -> pd.DataFrame:
    """Take a reproducible bounded stream sample from one language's training split."""
    subset = COLLECTION_CONFIGS[language]
    print(
        f"Loading {COLLECTION_DATASET}/{subset} "
        f"(train, up to {max_samples:,} valid prompts) ...",
        flush=True,
    )
    dataset = load_dataset(
        COLLECTION_DATASET, subset, split="train", streaming=True,
    ).shuffle(seed=seed, buffer_size=10000)
    records = []
    for row in dataset:
        missing = {"inputs", "targets", "language", "id"} - row.keys()
        if missing:
            raise ValueError(f"Aya Collection is missing required fields: {sorted(missing)}")
        code = str(row["language"]).strip().lower()
        if _map_aya_language_code(code) != language:
            raise ValueError(f"Unexpected language in {language_name} Aya Collection subset: {code!r}")
        text = row["inputs"]
        if not isinstance(text, str) or not text.strip():
            continue
        records.append({
            "inputs": text,
            "targets": row["targets"],
            "language": language_name,
            "language_code": code,
            "final_language_code": language,
            "source_dataset": COLLECTION_DATASET,
            "source_config": subset,
            "source_split": "train",
            "source_id": str(row["id"]),
        })
        if len(records) % 500 == 0:
            print(f"{language_name} prompts selected: {len(records):,}", flush=True)
        if len(records) >= max_samples:
            break
    if not records:
        raise RuntimeError(f"Aya Collection contains no usable {language_name} training prompts.")
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--dataset", default="CohereLabs/aya_dataset")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    languages = list(cfg["languages"])
    for alias, canonical in (("est", "et"), ("isl", "is"), ("nor", "no")):
        if alias in languages:
            parser.error(f"Use '{canonical}' instead of '{alias}' in languages and language_names.")
    language_names = cfg["language_names"]
    output_dir = Path(args.output_dir or cfg["data"]["root_dir"])
    if not output_dir.is_absolute():
        output_dir = Path(cfg.get("_repo_root", ROOT)) / output_dir
    seed = int(args.seed if args.seed is not None else cfg["data"].get("sampling_seed", cfg["project"].get("seed", 42)))

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.dataset} ...")
    aya = load_dataset(args.dataset, split="train")
    needed = ["inputs", "targets", "language", "language_code"]
    missing = [column for column in needed if column not in aya.column_names]
    if missing:
        raise ValueError(f"Aya dataset is missing required columns: {missing}")
    df = aya.select_columns(needed).to_pandas()

    df["final_language_code"] = df["language_code"].apply(_map_aya_language_code)
    # Audit Arabic source codes before filtering.
    print("\nArabic source-code audit:")

    raw_codes = (
        df["language_code"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    arabic_audit = raw_codes[
        raw_codes.isin(EXCLUDED_ARABIC_CODES | {STRICT_ARABIC_CODE})
    ].value_counts()

    print(arabic_audit.to_string())

    # Only arb is permitted to produce project language "ar".
    selected_arabic = df[df["final_language_code"] == "ar"].copy()

    if not selected_arabic.empty:
        selected_codes = set(
            selected_arabic["language_code"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if selected_codes != {"arb"}:
            raise RuntimeError(
                f"Arabic filtering failed. Unexpected source codes: {selected_codes}"
            )

    print(
        f"\nStandard Arabic (arb) selected: "
        f"{len(selected_arabic):,} samples"
    )

    df = df[df["final_language_code"].isin(languages)].copy()

    collection_languages = {}
    for lang in languages:
        if lang in COLLECTION_CONFIGS and not df["final_language_code"].eq(lang).any():
            supplement = _load_collection_language(
                lang, language_names[lang], int(cfg["data"]["max_samples_per_language"]), seed,
            )
            df = pd.concat([df, supplement], ignore_index=True)
            collection_languages[lang] = COLLECTION_CONFIGS[lang]

    missing_languages = set(languages) - set(df["final_language_code"])
    if missing_languages:
        raise RuntimeError(
            f"Aya contains no rows for configured languages: {', '.join(sorted(missing_languages))}. "
            "Check the dataset language-code mapping and availability."
        )

    for lang in languages:
        language_df = df[df["final_language_code"] == lang].copy()
        language_df = language_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        language_df.insert(0, "sample_id", range(1, len(language_df) + 1))
        language_df.insert(2, "main_language", language_names[lang])
        columns = [
            "sample_id", "final_language_code", "main_language", "language",
            "language_code", "inputs", "targets",
        ]
        if lang in collection_languages:
            columns += ["source_dataset", "source_config", "source_split", "source_id"]
        language_df = language_df[columns]
        language_df.to_csv(output_dir / f"{lang}.csv", index=False, encoding="utf-8-sig")
        print(f"{lang:>3} | {len(language_df):>8,}")

    summary = pd.DataFrame([
        {
            "language_code": lang,
            "language": language_names[lang],
            "num_samples": int((df["final_language_code"] == lang).sum()),
            "source_dataset": COLLECTION_DATASET if lang in collection_languages else args.dataset,
            "source_config": collection_languages.get(lang, ""),
            "source_split": "train",
        }
        for lang in languages
    ])
    summary.to_csv(output_dir / "aya_language_dataset_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Total samples: {summary['num_samples'].sum():,}")
    print(f"Saved per-language CSV files to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
