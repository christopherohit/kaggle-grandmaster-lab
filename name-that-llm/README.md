# Name That LLM: 18-Model Forensic Stylometry & 5-Fold GroupKFold Suite

A leak-free, reproducible forensic stylometry, Unicode typography, and prompt-disjoint cross-validation feature suite built for the **Name That LLM** competition (`18` frontier models across `6` labs, `2,699` passages, `150` prompts).

## Key Highlights
- **Zero-Leakage 5-Fold `GroupKFold(prompt_id)`** (`prompt_group_folds.csv`): 30 unseen prompts (539–540 passages) per fold, matching the unseen-prompt test evaluation setup.
- **132 Pure Forensic Stylometry & Typography Features** (`train_forensic_features_5fold.csv`):
  - **Unicode & ASCII Typography**: em-dash rate (`—`), **spaced vs. unspaced em-dash ratio** (`" — "` vs `"—"`), en-dash (`–`), curly vs. straight double/single quote ratios (`“”`/`’` vs `"`/`'`), Unicode vs. ASCII ellipsis, non-breaking spaces.
  - **Punctuation & Sentence Rhythm**: comma, semicolon, colon, exclamation, question, parenthesis, slash, hyphen rates per 1k chars; sentence length mean/std/CV/min/max; opening & closing sentence lengths; paragraph density.
  - **Markdown & Orthography**: bold/italic/bullet (`-` vs `*` vs `1.`)/heading/code-span counts, contraction rate per 100 words, capitalization ratios, British vs. American spelling indicators.
  - **Lexical Diversity & Discourse Markers**: Type-Token Ratio (TTR), hapax legomena ratio, Yule's K, character entropy, and 59 curated LLM discourse/hedging markers.
- **18-Model Fingerprint Summary** (`model_fingerprint_summary.csv`): per-model means revealing crisp structural separators across all 6 labs and same-lab siblings (e.g., `0.00` em-dashes across Google Gemini, `25–27%` spaced em-dashes separating `claude-opus-4-6`/`claude-opus-5` from `claude-opus-4-8`/`fable`/`sonnet`, `0.00` curly quotes on Anthropic/GLM vs `0.42–0.53` on OpenAI and `0.32` on `kimi-k3`).

## Files
- `train_forensic_features_5fold.csv` (`2,699` rows × `137` columns): `id`, `prompt_id`, `fold`, `model`, `lab`, + 132 forensic features.
- `model_fingerprint_summary.csv` (`18` rows × `22` columns): per-model stylistic signature table.
- `prompt_group_folds.csv` (`150` rows × `2` columns): deterministic prompt-disjoint fold assignments.
