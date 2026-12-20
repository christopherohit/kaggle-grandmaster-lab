# Name That LLM: 18-Model Forensic Stylometry, 5-Fold Splits & Open Pool v22 Audit Suite

A leak-free, reproducible forensic stylometry, Unicode typography, prompt-disjoint cross-validation feature suite, and **Open Pool v22 metadata quality/leakage audit** built for the [**Name That LLM**](https://www.kaggle.com/competitions/name-that-llm) competition (`18` frontier models across `6` labs, `2,699` passages, `150` prompts).

- **Companion Notebook (CPU, Drop-In OOF Diagnostic Kit):** [Name That LLM | Open Pool Audit & Drop-In OOF Diagnostic Kit](https://www.kaggle.com/code/hendrichscullen/name-that-llm-stylometry-eda-prior-shift-oof)
- **Open-Source Scripts & Mirror:** [christopherohit/kaggle-grandmaster-lab/name-that-llm](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/name-that-llm)

## Version 2 Changelog
- Added **`open_pool_v22_18model_audit.csv`** (`18` rows × `17` columns): aggregate per-model metadata audit of public `crtproduction/name-that-llm-open-pool` (`478,404` rows across `84` sources), reporting `flag_kb_proxy` (`94,352` = `19.72%`), `flag_kb_proxy_after_ruling` (`22,941` = `4.80%`), `flag_near_train_prompt` (`2,309` = `0.48%`), `flag_train_prompt_regen` (`0`), and `match_weight`/`w_both`/`w` summary statistics. **Zero raw prompt or completion text is included.**
- Added **`open_pool_kimi_k3_reasoning_strata.csv`** (`7` rows × `12` columns): stratified breakdown of `kimi-k3` (`20,941` rows) by `gen_reasoning` mode, spotlighting the **3.8× median `w` cliff** between `high` (`1.000`, `17.5%`) and `off` (`0.262`, `8.1%`).
- Corrected the v1 Anthropic sibling-split model label in the dataset description to `claude-opus-5`.
- Preserved all 3 v1 CSVs unchanged for backward compatibility.

## Key Highlights
- **Zero-Leakage 5-Fold `GroupKFold(prompt_id)`** (`prompt_group_folds.csv`): 30 unseen prompts (539–540 passages) per fold, matching the unseen-prompt test evaluation setup.
- **132 Pure Forensic Stylometry & Typography Features** (`train_forensic_features_5fold.csv`):
  - **Unicode & ASCII Typography**: em-dash rate (`—`), **spaced vs. unspaced em-dash ratio** (`" — "` vs `"—"`), en-dash (`–`), curly vs. straight double/single quote ratios (`“”`/`’` vs `"`/`'`), Unicode vs. ASCII ellipsis, non-breaking spaces.
  - **Punctuation & Sentence Rhythm**: comma, semicolon, colon, exclamation, question, parenthesis, slash, hyphen rates per 1k chars; sentence length mean/std/CV/min/max; opening & closing sentence lengths; paragraph density.
  - **Markdown & Orthography**: bold/italic/bullet (`-` vs `*` vs `1.`)/heading/code-span counts, contraction rate per 100 words, capitalization ratios, British vs. American spelling indicators.
  - **Lexical Diversity & Discourse Markers**: Type-Token Ratio (TTR), hapax legomena ratio, Yule's K, character entropy, and 59 curated LLM discourse/hedging markers.
- **18-Model Fingerprint Summary** (`model_fingerprint_summary.csv`): per-model means revealing crisp structural separators across all 6 labs and same-lab siblings (e.g., `0.00` em-dashes across Google Gemini, `25–27%` spaced em-dashes separating `claude-opus-4-6`/`claude-opus-5` from `claude-opus-4-8`/`fable`/`sonnet`, `0.00` curly quotes on Anthropic/GLM vs `0.42–0.53` on OpenAI and `0.32` on `kimi-k3`).

## Provenance & Update Frequency
- **v1 features (`train_forensic_features_5fold.csv`, `model_fingerprint_summary.csv`, `prompt_group_folds.csv`):** computed strictly from competition `train.csv` metadata/stylometry without raw text redistribution.
- **v2 Open Pool audit (`open_pool_v22_18model_audit.csv`, `open_pool_kimi_k3_reasoning_strata.csv`):** aggregate non-text metadata derived from the public community pool [`crtproduction/name-that-llm-open-pool`](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (`478,404` rows, `84` sources).
- **Update frequency:** updated as material community audits or methodology revisions are verified before the competition deadline.

## Files
- `train_forensic_features_5fold.csv` (`2,699` rows × `137` columns): `id`, `prompt_id`, `fold`, `model`, `lab`, + 132 forensic features.
- `model_fingerprint_summary.csv` (`18` rows × `22` columns): per-model stylistic signature table.
- `prompt_group_folds.csv` (`150` rows × `2` columns): deterministic prompt-disjoint fold assignments.
- `open_pool_v22_18model_audit.csv` (`18` rows × `17` columns): per-model Open Pool v22 counts, contamination/leakage flags, and sample-weight quantiles.
- `open_pool_kimi_k3_reasoning_strata.csv` (`7` rows × `12` columns): `kimi-k3` `gen_reasoning` stratum audit and weight cliff.
