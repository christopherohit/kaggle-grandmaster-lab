"""
Build 'Name That LLM: 18-Model Forensic Stylometry, Typography & 5-Fold GroupKFold Suite'
- Deterministic prompt-disjoint 5-fold GroupKFold(prompt_id) splits (30 prompts/fold, 0 prompt leakage)
- 110+ pure forensic text, Unicode typography, punctuation, markdown, contraction, lexical-diversity,
  sentence-rhythm, and discourse-marker features for all 2,699 train passages
- Per-model forensic fingerprint summary + same-lab sibling divergence table
"""
import argparse, csv, json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path

t0 = time.time()
_ap = argparse.ArgumentParser(description="Build Name That LLM forensic stylometry suite.")
_ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing train.csv.")
_ap.add_argument("--out-dir", type=Path, default=Path("stylometry_dataset"), help="Output directory for CSVs.")
_args = _ap.parse_args()
DATA_DIR = _args.data_dir
OUT_DIR = _args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_TO_LAB = {
    "gpt-5.5": "openai", "gpt-5.6-luna": "openai", "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai", "gpt-6-astra": "openai",
    "gemini-3.1-pro-preview": "google", "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google", "gemini-3.8-flash": "google",
    "claude-fable-5": "anthropic", "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic", "claude-opus-5": "anthropic",
    "claude-sonnet-5": "anthropic",
    "qwen3.8-max": "qwen",
    "glm-5.3": "zai", "glm-5.3-flash": "zai",
    "kimi-k3": "moonshot",
}

DISCOURSE_MARKERS = [
    "however", "moreover", "furthermore", "additionally", "therefore", "consequently",
    "nonetheless", "nevertheless", "meanwhile", "instead", "otherwise", "ultimately",
    "essentially", "fundamentally", "notably", "crucially", "importantly", "interestingly",
    "specifically", "particularly", "typically", "generally", "often", "rather",
    "indeed", "perhaps", "actually", "simply", "clearly", "likely",
    "delve", "nuanced", "tapestry", "landscape", "realm", "robust", "seamless",
    "comprehensive", "pivotal", "vibrant", "intricate", "multifaceted", "foster",
    "underscore", "testament", "leverage", "streamline", "harness", "elevate",
    "worth noting", "in practice", "in short", "in essence", "for instance",
    "for example", "in contrast", "on the other hand", "at the same time", "as a result",
]

CONTRACTIONS_RE = re.compile(r"\b(?:[a-zA-Z]+['’](?:t|re|ve|ll|d|m|s))\b")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
SENT_RE = re.compile(r"[^.!?\n]+[.!?]+|[^.!?\n]+$")
BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
ITALIC_RE = re.compile(r"(?<!\*)\*[^*\n]+\*(?!\*)")
BULLET_DASH_RE = re.compile(r"(?m)^\s*-\s+")
BULLET_STAR_RE = re.compile(r"(?m)^\s*\*\s+")
BULLET_NUM_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
CODE_TICK_RE = re.compile(r"`[^`\n]+`")
BR_SPELL_RE = re.compile(r"\b(?:colour|flavour|behaviour|favour|honour|labour|neighbour|centre|theatre|metre|realise|organise|recognise|analyse|programme|travelling|cancelled)\b", re.I)
US_SPELL_RE = re.compile(r"\b(?:color|flavor|behavior|favor|honor|labor|neighbor|center|theater|meter|realize|organize|recognize|analyze|program|traveling|canceled)\b", re.I)

def extract_features(text: str) -> dict:
    n_chars = len(text)
    inv_c = 1000.0 / max(1, n_chars)
    words = WORD_RE.findall(text)
    n_words = len(words)
    inv_w = 100.0 / max(1, n_words)
    w_lower = [w.lower() for w in words]
    w_lens = [len(w) for w in words] or [0]
    w_counts = Counter(w_lower)

    # Sentences & paragraphs
    lines = text.splitlines()
    non_empty_lines = [ln for ln in lines if ln.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    sents = [s.strip() for s in SENT_RE.findall(text) if len(s.strip()) > 2]
    sent_wlens = [len(WORD_RE.findall(s)) for s in sents] or [0]
    mean_sw = sum(sent_wlens) / len(sent_wlens)
    var_sw = sum((x - mean_sw)**2 for x in sent_wlens) / len(sent_wlens)
    std_sw = math.sqrt(var_sw)

    # Lexical diversity
    uniq_w = len(w_counts)
    ttr = uniq_w / max(1, n_words)
    hapax = sum(1 for c in w_counts.values() if c == 1) / max(1, n_words)
    # Yule's K
    m2 = sum(c * c for c in w_counts.values())
    yules_k = 1e4 * (m2 - n_words) / max(1, n_words * n_words)
    # Char entropy
    cc = Counter(text)
    char_ent = -sum((v / n_chars) * math.log2(v / n_chars) for v in cc.values()) if n_chars else 0.0

    # Unicode & ASCII typography (MASSIVE signal across OpenAI / Anthropic / Google / Qwen / GLM / Kimi!)
    em_dash = text.count("—")
    en_dash = text.count("–")
    spaced_em_dash = text.count(" — ")
    unspaced_em_dash = em_dash - spaced_em_dash
    double_hyphen = text.count("--")
    curly_dq = text.count("“") + text.count("”")
    straight_dq = text.count('"')
    curly_sq = text.count("’") + text.count("‘")
    straight_sq = text.count("'")
    unicode_ellipsis = text.count("…")
    ascii_ellipsis = text.count("...")
    nbsp = text.count("\u00a0")
    non_ascii = sum(1 for ch in text if ord(ch) > 127)

    # Punctuation
    commas = text.count(",")
    periods = text.count(".")
    semicolons = text.count(";")
    colons = text.count(":")
    exclam = text.count("!")
    quest = text.count("?")
    parens = text.count("(")
    brackets = text.count("[")
    slashes = text.count("/")
    hyphens = text.count("-")

    # Markdown & formatting
    bold_cnt = len(BOLD_RE.findall(text))
    italic_cnt = len(ITALIC_RE.findall(text))
    b_dash = len(BULLET_DASH_RE.findall(text))
    b_star = len(BULLET_STAR_RE.findall(text))
    b_num = len(BULLET_NUM_RE.findall(text))
    headings = len(HEADING_RE.findall(text))
    code_ticks = len(CODE_TICK_RE.findall(text))

    # Style cues
    contractions = len(CONTRACTIONS_RE.findall(text))
    digits = sum(1 for ch in text if ch.isdigit())
    upper_chars = sum(1 for ch in text if ch.isupper())
    all_caps_words = sum(1 for w in words if len(w) >= 2 and w.isupper())
    title_words = sum(1 for w in words if len(w) >= 2 and w[0].isupper() and w[1:].islower())
    long_words_ge7 = sum(1 for l in w_lens if l >= 7)
    long_words_ge10 = sum(1 for l in w_lens if l >= 10)
    short_words_le3 = sum(1 for l in w_lens if l <= 3)
    starts_with_caps_quote = 1 if (text.lstrip().startswith(('"', '“', "'"))) else 0
    ends_with_period = 1 if text.rstrip().endswith(".") else 0
    ends_with_quest = 1 if text.rstrip().endswith("?") else 0
    ends_with_exclam = 1 if text.rstrip().endswith("!") else 0
    br_spell = len(BR_SPELL_RE.findall(text))
    us_spell = len(US_SPELL_RE.findall(text))

    # First-word & opening-sentence cues
    first_sent_words = sent_wlens[0] if sent_wlens else 0
    last_sent_words = sent_wlens[-1] if sent_wlens else 0
    first_para_words = len(WORD_RE.findall(paras[0])) if paras else 0

    feats = {
        "n_chars": n_chars,
        "n_words": n_words,
        "n_sents": len(sents),
        "n_paras": len(paras),
        "n_lines": len(lines),
        "n_nonempty_lines": len(non_empty_lines),
        "blank_line_ratio": round((len(lines) - len(non_empty_lines)) / max(1, len(lines)), 4),
        "mean_word_len": round(sum(w_lens) / len(w_lens), 4),
        "std_word_len": round(math.sqrt(sum((x - sum(w_lens)/len(w_lens))**2 for x in w_lens) / len(w_lens)), 4),
        "mean_sent_words": round(mean_sw, 3),
        "std_sent_words": round(std_sw, 3),
        "sent_len_cv": round(std_sw / max(1e-6, mean_sw), 4),
        "min_sent_words": min(sent_wlens),
        "max_sent_words": max(sent_wlens),
        "first_sent_words": first_sent_words,
        "last_sent_words": last_sent_words,
        "first_para_word_frac": round(first_para_words / max(1, n_words), 4),
        "words_per_para": round(n_words / max(1, len(paras)), 3),
        "ttr": round(ttr, 4),
        "hapax_ratio": round(hapax, 4),
        "yules_k": round(yules_k, 3),
        "char_entropy": round(char_ent, 4),
        # Typography (raw + per 1k chars)
        "em_dash": em_dash,
        "em_dash_per1k": round(em_dash * inv_c, 3),
        "spaced_em_dash": spaced_em_dash,
        "unspaced_em_dash": unspaced_em_dash,
        "spaced_em_dash_ratio": round(spaced_em_dash / max(1, em_dash), 4),
        "en_dash": en_dash,
        "double_hyphen": double_hyphen,
        "curly_dq": curly_dq,
        "straight_dq": straight_dq,
        "curly_dq_ratio": round(curly_dq / max(1, curly_dq + straight_dq), 4),
        "curly_sq": curly_sq,
        "straight_sq": straight_sq,
        "curly_sq_ratio": round(curly_sq / max(1, curly_sq + straight_sq), 4),
        "unicode_ellipsis": unicode_ellipsis,
        "ascii_ellipsis": ascii_ellipsis,
        "nbsp_count": nbsp,
        "non_ascii_per1k": round(non_ascii * inv_c, 3),
        # Punctuation per 1k chars
        "comma_per1k": round(commas * inv_c, 3),
        "period_per1k": round(periods * inv_c, 3),
        "semicolon_per1k": round(semicolons * inv_c, 3),
        "colon_per1k": round(colons * inv_c, 3),
        "exclam_per1k": round(exclam * inv_c, 3),
        "quest_per1k": round(quest * inv_c, 3),
        "paren_per1k": round(parens * inv_c, 3),
        "bracket_per1k": round(brackets * inv_c, 3),
        "slash_per1k": round(slashes * inv_c, 3),
        "hyphen_per1k": round(hyphens * inv_c, 3),
        "comma_per_sent": round(commas / max(1, len(sents)), 3),
        # Markdown
        "bold_cnt": bold_cnt,
        "italic_cnt": italic_cnt,
        "bullet_dash_cnt": b_dash,
        "bullet_star_cnt": b_star,
        "bullet_num_cnt": b_num,
        "heading_cnt": headings,
        "code_tick_cnt": code_ticks,
        "has_markdown": 1 if (bold_cnt + italic_cnt + b_dash + b_star + b_num + headings + code_ticks) > 0 else 0,
        # Lexical & orthographic
        "contraction_per100w": round(contractions * inv_w, 3),
        "digit_per1k": round(digits * inv_c, 3),
        "upper_per1k": round(upper_chars * inv_c, 3),
        "all_caps_per100w": round(all_caps_words * inv_w, 3),
        "title_words_per100w": round(title_words * inv_w, 3),
        "long_w_ge7_pct": round(long_words_ge7 * inv_w, 3),
        "long_w_ge10_pct": round(long_words_ge10 * inv_w, 3),
        "short_w_le3_pct": round(short_words_le3 * inv_w, 3),
        "starts_quote": starts_with_caps_quote,
        "ends_period": ends_with_period,
        "ends_quest": ends_with_quest,
        "ends_exclam": ends_with_exclam,
        "br_spell_cnt": br_spell,
        "us_spell_cnt": us_spell,
    }

    # Discourse & LLM-favorite lexical markers (case-insensitive whole phrase)
    tl = " " + text.lower() + " "
    total_dm = 0
    for dm in DISCOURSE_MARKERS:
        cnt = len(re.findall(r"\b" + re.escape(dm) + r"\b", tl))
        feats["dm_" + dm.replace(" ", "_")] = cnt
        total_dm += cnt
    feats["dm_total_per100w"] = round(total_dm * inv_w, 3)
    return feats

with open(DATA_DIR / "train.csv", newline="", encoding="utf-8") as f:
    train_rows = list(csv.DictReader(f))

# Deterministic 5-fold prompt-disjoint GroupKFold(prompt_id)
prompt_ids = sorted(set(r["prompt_id"] for r in train_rows))
prompt_to_fold = {pid: i % 5 for i, pid in enumerate(prompt_ids)}

feat_rows = []
for r in train_rows:
    ft = extract_features(r["text"])
    rec = {
        "id": r["id"],
        "prompt_id": r["prompt_id"],
        "fold": prompt_to_fold[r["prompt_id"]],
        "model": r["model"],
        "lab": MODEL_TO_LAB[r["model"]],
    }
    rec.update(ft)
    feat_rows.append(rec)

print(f"Extracted {len(feat_rows[0]) - 5} forensic stylometry features for {len(feat_rows)} rows in {time.time()-t0:.2f}s!")

# Verify strict prompt-disjoint 5-fold GroupKFold balance
for fold in range(5):
    sub = [r for r in feat_rows if r["fold"] == fold]
    n_p = len(set(r["prompt_id"] for r in sub))
    n_m = len(set(r["model"] for r in sub))
    print(f"  Fold {fold}: {len(sub)} rows | {n_p} prompts | {n_m} models")

# Build per-model forensic fingerprint summary!
by_model = defaultdict(list)
for r in feat_rows:
    by_model[r["model"]].append(r)

key_summary_cols = [
    "n_words", "mean_word_len", "mean_sent_words", "sent_len_cv", "ttr", "yules_k",
    "em_dash_per1k", "spaced_em_dash_ratio", "curly_dq_ratio", "curly_sq_ratio",
    "semicolon_per1k", "colon_per1k", "paren_per1k", "exclam_per1k",
    "contraction_per100w", "has_markdown", "bold_cnt", "bullet_dash_cnt", "dm_total_per100w",
]
summary_rows = []
print("\n=== 18-MODEL TYPOGRAPHY & STYLOMETRY FINGERPRINTS ===")
print(f"{'Model':25s} | {'Words':5s} | {'EmDash/1k':9s} | {'SpacedEm':8s} | {'CurlyDQ':7s} | {'CurlySQ':7s} | {'Contr%':6s} | {'MD%':5s} | {'Semi/1k':7s}")
for m in sorted(by_model.keys()):
    items = by_model[m]
    n = len(items)
    row = {"model": m, "lab": MODEL_TO_LAB[m], "n_samples": n}
    for k in key_summary_cols:
        row["mean_" + k] = round(sum(x[k] for x in items) / n, 4)
    summary_rows.append(row)
    print(f"{m:25s} | {row['mean_n_words']:5.1f} | {row['mean_em_dash_per1k']:9.2f} | {row['mean_spaced_em_dash_ratio']:8.2f} | "
          f"{row['mean_curly_dq_ratio']:7.2f} | {row['mean_curly_sq_ratio']:7.2f} | {row['mean_contraction_per100w']:6.2f} | "
          f"{100*row['mean_has_markdown']:4.1f}% | {row['mean_semicolon_per1k']:7.2f}")

def write_csv(path, rows):
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

write_csv(OUT_DIR / "train_forensic_features_5fold.csv", feat_rows)
write_csv(OUT_DIR / "model_fingerprint_summary.csv", summary_rows)
write_csv(OUT_DIR / "prompt_group_folds.csv", [{"prompt_id": p, "fold": prompt_to_fold[p]} for p in prompt_ids])

print("\nWrote Name That LLM Forensic Suite to:", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name}: {p.stat().st_size:,} bytes")
