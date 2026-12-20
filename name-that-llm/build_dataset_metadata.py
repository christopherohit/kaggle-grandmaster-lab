#!/usr/bin/env python3
"""Generate Kaggle dataset-metadata.json with 100% column schema coverage (Usability 10.0/10)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASET_ID = "hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite"
TITLE = "Name That LLM: 18-Model Forensic Stylometry Suite"
SUBTITLE = "132 stylometry features, 5-fold splits & Open Pool v22 leakage/strata audit"
KEYWORDS = ["nlp", "feature engineering", "text", "classification"]

FILE_DESCRIPTIONS = {
    "train_forensic_features_5fold.csv": (
        "132 pure forensic stylometry, Unicode typography, punctuation, markdown, lexical-diversity, "
        "and discourse-marker features for all 2,699 competition passages with deterministic 5-fold "
        "GroupKFold(prompt_id) assignments. Zero raw passage text is included."
    ),
    "model_fingerprint_summary.csv": (
        "Per-model mean stylistic and typographic signature table across all 18 frontier LLMs, "
        "highlighting lab-level and same-lab sibling separators."
    ),
    "prompt_group_folds.csv": (
        "Deterministic prompt-disjoint 5-fold GroupKFold(prompt_id) split mapping across all "
        "150 competition prompt groups (30 unseen prompts per fold)."
    ),
    "open_pool_v22_18model_audit.csv": (
        "Per-model aggregate metadata audit of public Open Pool v22 (crtproduction/name-that-llm-open-pool, "
        "478,404 rows, 84 sources) across all 18 frontier LLMs, reporting source counts, contamination/leakage "
        "flags, and match_weight/w_both/w quantiles. Zero raw prompt or completion text is included."
    ),
    "open_pool_kimi_k3_reasoning_strata.csv": (
        "Stratified aggregate metadata audit of kimi-k3 (20,941 Open Pool v22 rows) grouped by gen_reasoning "
        "mode, quantifying row shares, flags, and the 3.8x median weight drop from high (1.000) to off (0.262). "
        "Zero raw prompt or completion text is included."
    ),
}

BASE_COL_DESCS = {
    # Shared identifiers
    "id": "Unique passage identifier matching competition train.csv (no raw text).",
    "prompt_id": "Prompt group identifier used for leak-free GroupKFold splitting (150 unique prompts).",
    "fold": "Deterministic prompt-disjoint 5-fold GroupKFold index (0 through 4).",
    "model": "Canonical LLM model label among the 18 competition classes.",
    "lab": "Provider organization/lab grouping (openai, google, anthropic, qwen, zai, moonshot).",
    # Length / structure
    "n_chars": "Total character length of the passage.",
    "n_words": "Total regex-tokenized word count of the passage.",
    "n_sents": "Estimated sentence count.",
    "n_paras": "Number of blank-line-separated paragraphs.",
    "n_lines": "Total line count including blank lines.",
    "n_nonempty_lines": "Count of lines containing non-whitespace characters.",
    "blank_line_ratio": "Fraction of lines that are blank.",
    "mean_word_len": "Mean character length per word.",
    "std_word_len": "Standard deviation of character length per word.",
    "mean_sent_words": "Mean word count per sentence.",
    "std_sent_words": "Standard deviation of word count per sentence.",
    "sent_len_cv": "Coefficient of variation of sentence length (std / mean).",
    "min_sent_words": "Minimum word count across sentences in the passage.",
    "max_sent_words": "Maximum word count across sentences in the passage.",
    "first_sent_words": "Word count of the opening sentence.",
    "last_sent_words": "Word count of the closing sentence.",
    "first_para_word_frac": "Fraction of total words occurring in the first paragraph.",
    "words_per_para": "Average number of words per paragraph.",
    # Lexical diversity
    "ttr": "Type-Token Ratio (unique lowercased words divided by total words).",
    "hapax_ratio": "Fraction of words appearing exactly once (hapax legomena).",
    "yules_k": "Yule's K lexical repetitiveness statistic.",
    "char_entropy": "Shannon character-level entropy in bits.",
    # Typography
    "em_dash": "Raw count of Unicode em-dash characters (U+2014).",
    "em_dash_per1k": "Em-dash count normalized per 1,000 characters.",
    "spaced_em_dash": "Count of spaced em-dashes (' — ').",
    "unspaced_em_dash": "Count of unspaced em-dashes (total minus spaced).",
    "spaced_em_dash_ratio": "Share of em-dashes formatted with surrounding spaces.",
    "en_dash": "Raw count of Unicode en-dash characters (U+2013).",
    "double_hyphen": "Raw count of ASCII double-hyphen sequences ('--').",
    "curly_dq": "Count of curly double quotation marks (U+201C, U+201D).",
    "straight_dq": "Count of straight ASCII double quotation marks.",
    "curly_dq_ratio": "Curly double quotes divided by all double quotes.",
    "curly_sq": "Count of curly single quotes/apostrophes (U+2018, U+2019).",
    "straight_sq": "Count of straight ASCII single quotes/apostrophes.",
    "curly_sq_ratio": "Curly single quotes divided by all single quotes.",
    "unicode_ellipsis": "Count of Unicode ellipsis characters (U+2026).",
    "ascii_ellipsis": "Count of ASCII three-dot sequences ('...').",
    "nbsp_count": "Count of non-breaking spaces (U+00A0).",
    "non_ascii_per1k": "Non-ASCII characters (ord > 127) per 1,000 characters.",
    # Punctuation
    "comma_per1k": "Commas per 1,000 characters.",
    "period_per1k": "Periods per 1,000 characters.",
    "semicolon_per1k": "Semicolons per 1,000 characters.",
    "colon_per1k": "Colons per 1,000 characters.",
    "exclam_per1k": "Exclamation marks per 1,000 characters.",
    "quest_per1k": "Question marks per 1,000 characters.",
    "paren_per1k": "Opening parentheses per 1,000 characters.",
    "bracket_per1k": "Opening square brackets per 1,000 characters.",
    "slash_per1k": "Forward slashes per 1,000 characters.",
    "hyphen_per1k": "ASCII hyphens per 1,000 characters.",
    "comma_per_sent": "Average number of commas per sentence.",
    # Markdown
    "bold_cnt": "Count of Markdown bold spans (**text**).",
    "italic_cnt": "Count of Markdown italic spans (*text*).",
    "bullet_dash_cnt": "Count of Markdown dash bullet lines.",
    "bullet_star_cnt": "Count of Markdown asterisk bullet lines.",
    "bullet_num_cnt": "Count of numbered list item lines.",
    "heading_cnt": "Count of Markdown heading lines (# through ######).",
    "code_tick_cnt": "Count of inline backtick code spans.",
    "has_markdown": "Binary indicator (1 if any Markdown formatting marker appears, else 0).",
    # Style / orthography
    "contraction_per100w": "English contractions per 100 words.",
    "digit_per1k": "ASCII numeric digits per 1,000 characters.",
    "upper_per1k": "Uppercase letters per 1,000 characters.",
    "all_caps_per100w": "All-caps words (length >= 2) per 100 words.",
    "title_words_per100w": "Title-cased words (length >= 2) per 100 words.",
    "long_w_ge7_pct": "Percentage of words with length >= 7 characters.",
    "long_w_ge10_pct": "Percentage of words with length >= 10 characters.",
    "short_w_le3_pct": "Percentage of words with length <= 3 characters.",
    "starts_quote": "Binary indicator (1 if passage begins with a quotation mark).",
    "ends_period": "Binary indicator (1 if passage ends with a period).",
    "ends_quest": "Binary indicator (1 if passage ends with a question mark).",
    "ends_exclam": "Binary indicator (1 if passage ends with an exclamation mark).",
    "br_spell_cnt": "Count of British English spelling variants matched.",
    "us_spell_cnt": "Count of American English spelling variants matched.",
    "dm_total_per100w": "Total matched discourse/hedging markers per 100 words.",
    # Summary table
    "n_samples": "Number of competition training passages for this model.",
    # Open Pool v22 model audit & kimi-k3 strata
    "n_rows": "Total Open Pool v22 rows in this group.",
    "n_sources": "Distinct upstream source_dataset values contributing rows for this model.",
    "flag_kb_proxy_count": "Count of rows flagged as knowledge-base proxy matches (flag_kb_proxy=True).",
    "flag_kb_proxy_pct": "Percentage of this model's Open Pool v22 rows with flag_kb_proxy=True.",
    "flag_kb_proxy_after_ruling_count": "Count of KB proxy rows remaining flagged after ruling (flag_kb_proxy_after_ruling=True).",
    "flag_near_train_prompt_count": "Count of rows flagged for near-duplicate overlap with competition train prompts.",
    "flag_train_prompt_regen_count": "Count of rows flagged as regenerated competition train prompts.",
    "match_weight_mean": "Arithmetic mean of Open Pool v22 match_weight.",
    "match_weight_median": "Median (50th percentile) of Open Pool v22 match_weight.",
    "w_both_mean": "Arithmetic mean of Open Pool v22 combined match weight w_both.",
    "w_both_median": "Median (50th percentile) of Open Pool v22 combined match weight w_both.",
    "w_mean": "Arithmetic mean of Open Pool v22 final sample weight w.",
    "w_p25": "25th percentile of Open Pool v22 final sample weight w.",
    "w_median": "Median (50th percentile) of Open Pool v22 final sample weight w.",
    "w_p75": "75th percentile of Open Pool v22 final sample weight w.",
    "gen_reasoning": "kimi-k3 reasoning mode stratum (high, low, unknown, default, empty, off, other).",
    "share_pct": "Percentage share of all 20,941 kimi-k3 Open Pool v22 rows belonging to this stratum.",
}


def describe_column(col: str) -> str:
    if col in BASE_COL_DESCS:
        return BASE_COL_DESCS[col]
    if col.startswith("mean_") and col[5:] in BASE_COL_DESCS:
        return f"Per-model mean of '{col[5:]}': {BASE_COL_DESCS[col[5:]]}"
    if col.startswith("dm_"):
        phrase = col[3:].replace("_", " ")
        return f"Exact whole-phrase occurrence count of discourse/hedging marker '{phrase}'."
    raise KeyError(f"Missing description for column: {col}")


def infer_type(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "string"
    all_int = True
    all_num = True
    for v in non_empty:
        try:
            int(v)
        except ValueError:
            all_int = False
        try:
            float(v)
        except ValueError:
            all_num = False
            break
    if all_int:
        return "integer"
    if all_num:
        return "number"
    return "string"


def build_resource(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
    if any(h.startswith("Unnamed:") or h == "" for h in headers):
        raise ValueError(f"Unexpected index/unnamed column in {csv_path.name}: {headers}")
    fields = []
    for i, col in enumerate(headers):
        col_vals = [r[i] for r in rows if i < len(r)]
        fields.append(
            {
                "name": col,
                "type": infer_type(col_vals),
                "description": describe_column(col),
            }
        )
    # Hard assertion: exact 1-to-1 coverage
    schema_names = [fld["name"] for fld in fields]
    assert schema_names == headers, f"Schema mismatch in {csv_path.name}"
    assert all(fld["description"].strip() for fld in fields), f"Blank description in {csv_path.name}"
    return {
        "path": csv_path.name,
        "description": FILE_DESCRIPTIONS[csv_path.name],
        "schema": {"fields": fields},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dataset-metadata.json for NTL Dataset v2.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Directory containing the 5 CSVs + README.md.")
    parser.add_argument("--readme", type=Path, default=None, help="Optional override path for description markdown.")
    parser.add_argument("--out", type=Path, default=None, help="Output path (defaults to <dataset-dir>/dataset-metadata.json).")
    args = parser.parse_args()

    ordered_csvs = [
        "train_forensic_features_5fold.csv",
        "model_fingerprint_summary.csv",
        "prompt_group_folds.csv",
        "open_pool_v22_18model_audit.csv",
        "open_pool_kimi_k3_reasoning_strata.csv",
    ]
    resources = []
    for name in ordered_csvs:
        p = args.dataset_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Required CSV missing: {p}")
        resources.append(build_resource(p))

    readme_path = args.readme or (args.dataset_dir / "README.md")
    description = readme_path.read_text(encoding="utf-8")
    if "claude-opus-4-5" in description:
        raise ValueError("Found stale claude-opus-4-5 typo in description!")

    if (args.dataset_dir / "README.md").is_file():
        resources.append(
            {
                "path": "README.md",
                "description": (
                    "Dataset overview, Version 2 changelog, Open Pool v22 provenance, "
                    "and reproduction instructions."
                ),
            }
        )

    meta = {
        "title": TITLE,
        "id": DATASET_ID,
        "subtitle": SUBTITLE,
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "keywords": KEYWORDS,
        "collaborators": [],
        "isPrivate": False,
        "description": description,
        "resources": resources,
    }
    out_path = args.out or (args.dataset_dir / "dataset-metadata.json")
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total_fields = sum(len(r.get("schema", {}).get("fields", [])) for r in resources)
    print(f"Wrote {out_path} | resources={len(resources)} | total_schema_fields={total_fields}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
