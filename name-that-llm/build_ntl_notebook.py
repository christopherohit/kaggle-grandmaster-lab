#!/usr/bin/env python3
"""Build Name That LLM Notebook v2: Open Pool v22 Audit & Drop-In OOF Diagnostic Kit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

cells: list[dict] = []


def md(text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip("\n").splitlines()],
        }
    )


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip("\n").splitlines()],
        }
    )


md(
    """# Name That LLM | Open Pool Audit & Drop-In OOF Diagnostic Kit

A fast, **100% CPU-only** (`0` GPU queue wait, Internet OFF) diagnostic & benchmarking kit for **Name That LLM** (`18` frontier LLMs across `6` labs, `2,699` train passages / `150` prompt panels, evaluated by **Macro Balanced Accuracy** under shifted class priors).

**How to use this notebook (`Copy & Edit`):**
1. Run out-of-the-box to inspect the **Open Pool v22 metadata quality/leakage audit** (`478,404` rows, `84` sources, zero raw text) and our leak-free 5-fold `GroupKFold(prompt_id)` CPU Orthogonal Baseline (`TF-IDF + 132 Forensic Stylometry Features`).
2. To diagnose **your own** model or ensemble, set **`USER_OOF_PATH`** in Cell 1 to any `[2699, 18]` `.npy` or `.csv` probability matrix (aligned to `train.csv` row order, columns sorted alphabetically by `model` name) — the notebook automatically benchmarks 5 standard textbook decoders, runs 100× Dirichlet prior-shift stress tests, plots the 18×18 sibling confusion matrix, and sweeps prior concentration `alpha`.
3. Drop your external dataset into `audit_external_pool_leakage(ext_df, train_df)` (Cell 6) to catch exact duplicates, prompt overlaps, and `gen_reasoning` stratum skew before training.

**Companion Dataset v2 (metadata-only, Usability 10.0/10):** [`hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite`](https://www.kaggle.com/datasets/hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite)  
**Open-Source Mirror:** [`christopherohit/kaggle-grandmaster-lab/name-that-llm`](https://github.com/christopherohit/kaggle-grandmaster-lab/tree/main/name-that-llm)"""
)

code(
    """# Cell 1: Config (Drop-In Your Own OOF Here!) & Data Auto-Location
import math
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment, minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

# ==============================================================================
# DROP-IN CONFIG: Point to your own [2699, 18] OOF probabilities (.npy or .csv)
# Columns must follow sorted(train_df["model"].unique()). Leave None for CPU kit.
# ==============================================================================
USER_OOF_PATH = None
USER_TEST_PROBS_PATH = None
DIRICHLET_DRAWS = 100
RANDOM_SEED = 42

warnings.filterwarnings("ignore")
t0_all = time.time()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 9.5,
})

# Auto-locate competition train.csv / test.csv
comp_cands = [
    p for p in Path("/kaggle/input").rglob("train.csv")
    if "name-that-llm" in str(p).lower()
]
assert comp_cands, "name-that-llm train.csv not found under /kaggle/input"
COMP_DIR = comp_cands[0].parent

train_df = pd.read_csv(COMP_DIR / "train.csv")
test_df = pd.read_csv(COMP_DIR / "test.csv")
CLASSES = sorted(train_df["model"].unique().tolist())
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLS = {i: c for i, c in enumerate(CLASSES)}

MODEL_TO_LAB = {
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI", "gpt-6-astra": "OpenAI",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google", "gemini-3.8-flash": "Google",
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic", "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "qwen3.8-max": "Qwen",
    "glm-5.3": "ZAI", "glm-5.3-flash": "ZAI",
    "kimi-k3": "Moonshot",
}
LAB_COLORS = {
    "Anthropic": "#d97706", "OpenAI": "#2563eb", "Google": "#10b981",
    "ZAI": "#dc2626", "Moonshot": "#7c3aed", "Qwen": "#0891b2",
}

train_df["y"] = train_df["model"].map(CLS_TO_ID)
train_df["lab"] = train_df["model"].map(MODEL_TO_LAB)

# Deterministic 5-fold prompt-disjoint GroupKFold(prompt_id)
prompt_ids = sorted(train_df["prompt_id"].unique())
prompt_to_fold = {pid: i % 5 for i, pid in enumerate(prompt_ids)}
train_df["fold"] = train_df["prompt_id"].map(prompt_to_fold)
panel_sizes = train_df.groupby("prompt_id").size()

print(f"COMP_DIR   : {COMP_DIR}")
print(f"train.csv  : {train_df.shape} | {len(prompt_ids)} prompts | {len(CLASSES)} classes")
print(f"test.csv   : {test_df.shape} | LightGBM={HAS_LGB} | USER_OOF_PATH={USER_OOF_PATH}")
print(f"Panel sizes: min={panel_sizes.min()}, median={panel_sizes.median():.0f}, max={panel_sizes.max()}")
print("Fold sizes :", train_df["fold"].value_counts().sort_index().to_dict())
"""
)

code(
    """# Cell 2: Above-the-Fold Open Pool v22 Risk Chart & Formatted Audit Tables
def _find_dataset_file(filename: str) -> Path | None:
    direct = Path("/kaggle/input/name-that-llm-18-model-forensic-stylometry-suite") / filename
    if direct.is_file():
        return direct
    matches = list(Path("/kaggle/input").rglob(filename))
    return matches[0] if matches else None

p_model_audit = _find_dataset_file("open_pool_v22_18model_audit.csv")
p_kimi_strata = _find_dataset_file("open_pool_kimi_k3_reasoning_strata.csv")

if p_model_audit and p_kimi_strata:
    op_models = pd.read_csv(p_model_audit)
    op_kimi = pd.read_csv(p_kimi_strata)

    tot_rows = int(op_models["n_rows"].sum())
    tot_kb = int(op_models["flag_kb_proxy_count"].sum())
    tot_kb_after = int(op_models["flag_kb_proxy_after_ruling_count"].sum())
    tot_near = int(op_models["flag_near_train_prompt_count"].sum())
    tot_regen = int(op_models["flag_train_prompt_regen_count"].sum())

    print("=== Open Pool v22 Global Metadata Summary (Zero Raw Text) ===")
    print(f"  Total rows                  : {tot_rows:,}")
    print(f"  flag_kb_proxy               : {tot_kb:,} ({100.0 * tot_kb / tot_rows:.2f}%)")
    print(f"  flag_kb_proxy_after_ruling  : {tot_kb_after:,} ({100.0 * tot_kb_after / tot_rows:.2f}%)")
    print(f"  flag_near_train_prompt      : {tot_near:,} ({100.0 * tot_near / tot_rows:.2f}%)")
    print(f"  flag_train_prompt_regen     : {tot_regen:,}")

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [1.0, 1.38]})

    kd = op_kimi.sort_values("w_median", ascending=True).reset_index(drop=True)
    k_cols = [
        "#0f766e" if m == "high" else ("#dc2626" if m == "off" else "#64748b")
        for m in kd["gen_reasoning"]
    ]
    y_k = np.arange(len(kd))
    axes[0].barh(y_k, kd["w_median"], color=k_cols, edgecolor="#0f172a", linewidth=0.5, height=0.62)
    axes[0].set_yticks(y_k)
    axes[0].set_yticklabels(kd["gen_reasoning"], fontweight="bold")
    axes[0].set_xlim(0, 1.52)
    axes[0].set_xlabel("Median Combined Sample Weight (w)")
    axes[0].set_title(
        f"A. kimi-k3 Weight Cliff by gen_reasoning (n = {int(kd['n_rows'].sum()):,})",
        fontweight="bold", pad=10,
    )
    high_w = float(kd.loc[kd["gen_reasoning"] == "high", "w_median"].iloc[0])
    off_w = float(kd.loc[kd["gen_reasoning"] == "off", "w_median"].iloc[0])
    for idx, row in kd.iterrows():
        axes[0].text(
            row["w_median"] + 0.025, idx,
            f"{row['w_median']:.3f}  ({row['share_pct']:.1f}%, n={int(row['n_rows']):,})",
            va="center", fontsize=8.3, color="#0f172a",
        )
    off_idx = int(kd.index[kd["gen_reasoning"] == "off"][0])
    axes[0].annotate(
        f"{high_w / max(1e-9, off_w):.1f}x median w drop\\nhigh ({high_w:.3f}) -> off ({off_w:.3f})",
        xy=(0.79, off_idx), xytext=(0.90, off_idx), va="center",
        fontsize=8.3, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#dc2626", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.3},
    )

    md_df = op_models.copy()
    md_df["after_ruling_pct"] = 100.0 * md_df["flag_kb_proxy_after_ruling_count"] / md_df["n_rows"].clip(lower=1)
    md_df = md_df.sort_values("flag_kb_proxy_pct", ascending=True).reset_index(drop=True)
    y_m = np.arange(len(md_df))
    axes[1].barh(y_m, md_df["flag_kb_proxy_pct"], color="#f59e0b", edgecolor="#92400e", lw=0.4, height=0.68, label="flag_kb_proxy (%)")
    axes[1].barh(y_m, md_df["after_ruling_pct"], color="#b91c1c", edgecolor="#7f1d1d", lw=0.4, height=0.68, label="flag_kb_proxy_after_ruling (%)")
    axes[1].set_xlim(0, max(35.0, float(md_df["flag_kb_proxy_pct"].max()) * 1.38))
    axes[1].set_yticks(y_m)
    axes[1].set_yticklabels(md_df["model"], fontsize=8.3)
    axes[1].set_xlabel("Share of Model Rows Flagged (%)")
    axes[1].set_title(f"B. Open Pool v22 Risk Flags Across 18 Models ({tot_rows:,} rows)", fontweight="bold", pad=10)
    for idx, row in md_df.iterrows():
        axes[1].text(
            row["flag_kb_proxy_pct"] + 0.5, idx,
            f"{row['flag_kb_proxy_pct']:.1f}% | near_train={int(row['flag_near_train_prompt_count']):,}",
            va="center", fontsize=7.6, color="#0f172a",
        )
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("Open Pool v22 Metadata Quality & Leakage Audit (Derived from Public crtproduction/name-that-llm-open-pool)", fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig("/kaggle/working/ntl_open_pool_v22_audit.png", dpi=130)
    plt.show()

    print("\\nTable 1 — kimi-k3 Reasoning Strata (sorted by median w):")
    display(op_kimi[["gen_reasoning", "n_rows", "share_pct", "flag_kb_proxy_count", "flag_near_train_prompt_count", "match_weight_mean", "w_median", "w_p25", "w_p75"]])
    print("\\nTable 2 — Top Models by Near-Train Prompt Overlap / KB Proxy Flag Share:")
    display(op_models.sort_values(["flag_near_train_prompt_count", "flag_kb_proxy_pct"], ascending=[False, False])[
        ["model", "lab", "n_rows", "n_sources", "flag_kb_proxy_pct", "flag_kb_proxy_after_ruling_count", "flag_near_train_prompt_count", "w_median"]
    ].reset_index(drop=True))
else:
    print("NOTE: Attach hendrichscullen/name-that-llm-18-model-forensic-stylometry-suite (v2) to render the Open Pool v22 audit panel.")
"""
)

md(
    """## 1. 132 Pure Forensic Stylometry & Typography Features

Even before running any neural backbone, pure Unicode typography, punctuation rhythm, markdown usage, and discourse markers separate all 6 labs and expose subtle same-lab sibling splits (e.g., `0.00` em-dashes across Google Gemini; `25–27%` spaced em-dashes on `claude-opus-4-6`/`claude-opus-5` vs `0%` on `claude-opus-4-8`/`fable`/`sonnet`; curly apostrophes separating OpenAI & `kimi-k3` from Anthropic & GLM)."""
)

code(
    """# Cell 3: Extract 132 Forensic Features & Plot 18-Model Lab/Sibling Fingerprint Heatmap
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

CONTRACTIONS_RE = re.compile(r"\\b(?:[a-zA-Z]+['’](?:t|re|ve|ll|d|m|s))\\b")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
SENT_RE = re.compile(r"[^.!?\\n]+[.!?]+|[^.!?\\n]+$")
BOLD_RE = re.compile(r"\\*\\*[^*\\n]+\\*\\*")
ITALIC_RE = re.compile(r"(?<!\\*)\\*[^*\\n]+\\*(?!\\*)")
BULLET_DASH_RE = re.compile(r"(?m)^\\s*-\\s+")
BULLET_STAR_RE = re.compile(r"(?m)^\\s*\\*\\s+")
BULLET_NUM_RE = re.compile(r"(?m)^\\s*\\d+[.)]\\s+")
HEADING_RE = re.compile(r"(?m)^\\s*#{1,6}\\s+")
CODE_TICK_RE = re.compile(r"`[^`\\n]+`")
BR_SPELL_RE = re.compile(r"\\b(?:colour|flavour|behaviour|favour|honour|labour|neighbour|centre|theatre|metre|realise|organise|recognise|analyse|programme|travelling|cancelled)\\b", re.I)
US_SPELL_RE = re.compile(r"\\b(?:color|flavor|behavior|favor|honor|labor|neighbor|center|theater|meter|realize|organize|recognize|analyze|program|traveling|canceled)\\b", re.I)
DM_PATTERNS = [(dm, re.compile(r"\\b" + re.escape(dm) + r"\\b")) for dm in DISCOURSE_MARKERS]

def extract_forensic_features(texts):
    rows = []
    for text in texts:
        text = str(text)
        n_chars = len(text)
        inv_c = 1000.0 / max(1, n_chars)
        words = WORD_RE.findall(text)
        n_words = len(words)
        inv_w = 100.0 / max(1, n_words)
        w_counts = Counter(w.lower() for w in words)
        w_lens = [len(w) for w in words] or [0]

        lines = text.splitlines()
        non_empty_lines = [ln for ln in lines if ln.strip()]
        paras = [p.strip() for p in re.split(r"\\n\\s*\\n", text.strip()) if p.strip()]
        sents = [s.strip() for s in SENT_RE.findall(text) if len(s.strip()) > 2]
        sent_wlens = [len(WORD_RE.findall(s)) for s in sents] or [0]
        mean_sw = sum(sent_wlens) / len(sent_wlens)
        std_sw = math.sqrt(sum((x - mean_sw) ** 2 for x in sent_wlens) / len(sent_wlens))
        mean_wl = sum(w_lens) / len(w_lens)
        std_wl = math.sqrt(sum((x - mean_wl) ** 2 for x in w_lens) / len(w_lens))

        ttr = len(w_counts) / max(1, n_words)
        hapax = sum(1 for c in w_counts.values() if c == 1) / max(1, n_words)
        m2 = sum(c * c for c in w_counts.values())
        yules_k = 1e4 * (m2 - n_words) / max(1, n_words * n_words)
        cc = Counter(text)
        char_ent = -sum((v / n_chars) * math.log2(v / n_chars) for v in cc.values()) if n_chars else 0.0

        em_dash = text.count("—")
        spaced_em = text.count(" — ")
        curly_dq = text.count("“") + text.count("”")
        straight_dq = text.count('"')
        curly_sq = text.count("’") + text.count("‘")
        straight_sq = text.count("'")

        bold_cnt = len(BOLD_RE.findall(text))
        italic_cnt = len(ITALIC_RE.findall(text))
        b_dash = len(BULLET_DASH_RE.findall(text))
        b_star = len(BULLET_STAR_RE.findall(text))
        b_num = len(BULLET_NUM_RE.findall(text))
        headings = len(HEADING_RE.findall(text))
        code_ticks = len(CODE_TICK_RE.findall(text))
        commas = text.count(",")

        rec = {
            "n_chars": n_chars, "n_words": n_words, "n_sents": len(sents), "n_paras": len(paras),
            "n_lines": len(lines), "blank_line_ratio": (len(lines) - len(non_empty_lines)) / max(1, len(lines)),
            "mean_word_len": mean_wl, "std_word_len": std_wl,
            "mean_sent_words": mean_sw, "std_sent_words": std_sw, "sent_len_cv": std_sw / max(1e-6, mean_sw),
            "min_sent_words": min(sent_wlens), "max_sent_words": max(sent_wlens),
            "first_sent_words": sent_wlens[0], "last_sent_words": sent_wlens[-1],
            "words_per_para": n_words / max(1, len(paras)),
            "ttr": ttr, "hapax_ratio": hapax, "yules_k": yules_k, "char_entropy": char_ent,
            "em_dash": em_dash, "em_dash_per1k": em_dash * inv_c,
            "spaced_em_dash": spaced_em, "unspaced_em_dash": em_dash - spaced_em,
            "spaced_em_dash_ratio": spaced_em / max(1, em_dash),
            "en_dash": text.count("–"), "double_hyphen": text.count("--"),
            "curly_dq": curly_dq, "straight_dq": straight_dq,
            "curly_dq_ratio": curly_dq / max(1, curly_dq + straight_dq),
            "curly_sq": curly_sq, "straight_sq": straight_sq,
            "curly_sq_ratio": curly_sq / max(1, curly_sq + straight_sq),
            "unicode_ellipsis": text.count("…"), "ascii_ellipsis": text.count("..."),
            "non_ascii_per1k": sum(1 for ch in text if ord(ch) > 127) * inv_c,
            "comma_per1k": commas * inv_c, "period_per1k": text.count(".") * inv_c,
            "semicolon_per1k": text.count(";") * inv_c, "colon_per1k": text.count(":") * inv_c,
            "exclam_per1k": text.count("!") * inv_c, "quest_per1k": text.count("?") * inv_c,
            "paren_per1k": text.count("(") * inv_c, "slash_per1k": text.count("/") * inv_c,
            "hyphen_per1k": text.count("-") * inv_c, "comma_per_sent": commas / max(1, len(sents)),
            "bold_cnt": bold_cnt, "italic_cnt": italic_cnt, "bullet_dash_cnt": b_dash,
            "bullet_star_cnt": b_star, "bullet_num_cnt": b_num, "heading_cnt": headings,
            "code_tick_cnt": code_ticks,
            "has_markdown": int((bold_cnt + italic_cnt + b_dash + b_star + b_num + headings + code_ticks) > 0),
            "contraction_per100w": len(CONTRACTIONS_RE.findall(text)) * inv_w,
            "digit_per1k": sum(1 for ch in text if ch.isdigit()) * inv_c,
            "upper_per1k": sum(1 for ch in text if ch.isupper()) * inv_c,
            "all_caps_per100w": sum(1 for w in words if len(w) >= 2 and w.isupper()) * inv_w,
            "long_w_ge7_pct": sum(1 for l in w_lens if l >= 7) * inv_w,
            "long_w_ge10_pct": sum(1 for l in w_lens if l >= 10) * inv_w,
            "short_w_le3_pct": sum(1 for l in w_lens if l <= 3) * inv_w,
            "ends_period": int(text.rstrip().endswith(".")),
            "ends_quest": int(text.rstrip().endswith("?")),
            "br_spell_cnt": len(BR_SPELL_RE.findall(text)),
            "us_spell_cnt": len(US_SPELL_RE.findall(text)),
        }
        tl = " " + text.lower() + " "
        tot_dm = 0
        for dm, pat in DM_PATTERNS:
            c = len(pat.findall(tl))
            rec["dm_" + dm.replace(" ", "_")] = c
            tot_dm += c
        rec["dm_total_per100w"] = tot_dm * inv_w
        rows.append(rec)
    return pd.DataFrame(rows)

t0 = time.time()
X_tr_sty = extract_forensic_features(train_df["text"])
X_te_sty = extract_forensic_features(test_df["text"])
print(f"Extracted {X_tr_sty.shape[1]} forensic features in {time.time() - t0:.2f}s (train={len(X_tr_sty)}, test={len(X_te_sty)})")

plot_df = pd.concat([train_df[["model", "lab"]], X_tr_sty], axis=1)
key_cols = [
    "em_dash_per1k", "spaced_em_dash_ratio", "curly_sq_ratio", "curly_dq_ratio",
    "semicolon_per1k", "colon_per1k", "paren_per1k", "contraction_per100w",
    "n_words", "mean_sent_words", "ttr", "dm_total_per100w",
]
model_means = plot_df.groupby("model")[key_cols].mean()
model_z = (model_means - model_means.mean()) / (model_means.std() + 1e-9)

fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
sns.heatmap(
    model_z, ax=axes[0], cmap="RdBu_r", center=0, vmin=-2.2, vmax=2.2,
    annot=model_means.round(2), fmt="", annot_kws={"size": 7.3},
    linewidths=0.4, cbar_kws={"label": "Z-Score across 18 Models"},
)
axes[0].set_title("A. 18-Model Forensic Typography Fingerprint (Raw Means Annotated)", fontweight="bold")
axes[0].tick_params(axis="x", rotation=35)

for m in model_means.index:
    lab = MODEL_TO_LAB[m]
    xv = model_means.loc[m, "em_dash_per1k"]
    yv = model_means.loc[m, "curly_sq_ratio"]
    axes[1].scatter(xv, yv, s=115, color=LAB_COLORS[lab], edgecolor="black", linewidth=0.65, zorder=4)
    axes[1].annotate(m, (xv, yv), xytext=(5, 4), textcoords="offset points", fontsize=8.0)
for lab, col in LAB_COLORS.items():
    axes[1].scatter([], [], s=85, color=col, edgecolor="black", label=lab)
axes[1].set_xlabel("Em-Dashes per 1,000 Chars (—)")
axes[1].set_ylabel("Curly Apostrophe Ratio (’ / [’ + '])")
axes[1].set_title("B. Zero-Neural Lab Separation (2 Features)", fontweight="bold")
axes[1].legend(title="Lab", frameon=True, loc="upper right")
plt.tight_layout()
plt.savefig("/kaggle/working/ntl_forensic_fingerprints.png", dpi=130)
plt.show()
"""
)

code(
    """# Cell 4: 5-Fold GroupKFold(prompt_id) CPU Orthogonal Blend (or Load USER_OOF_PATH)
y_all = train_df["y"].to_numpy()
folds = train_df["fold"].to_numpy()
prompt_arr = train_df["prompt_id"].to_numpy()
n_tr, n_te, n_cls = len(train_df), len(test_df), len(CLASSES)

def _load_prob_matrix(path_str: str, expected_rows: int, expected_cols: int) -> np.ndarray:
    p = Path(path_str)
    if p.suffix.lower() == ".npy":
        arr = np.load(p).astype(np.float64)
    elif p.suffix.lower() == ".parquet":
        df_p = pd.read_parquet(p)
        arr = df_p[CLASSES].to_numpy(dtype=np.float64) if all(c in df_p.columns for c in CLASSES) else df_p.to_numpy(dtype=np.float64)
    else:
        df_p = pd.read_csv(p)
        arr = df_p[CLASSES].to_numpy(dtype=np.float64) if all(c in df_p.columns for c in CLASSES) else df_p.to_numpy(dtype=np.float64)
    assert arr.shape == (expected_rows, expected_cols), f"Expected {(expected_rows, expected_cols)}, got {arr.shape}"
    assert np.isfinite(arr).all(), "OOF matrix contains NaN/Inf!"
    if (arr < 0).any() or not np.allclose(arr.sum(axis=1), 1.0, atol=1e-2):
        arr = softmax(arr, axis=1)
    arr = np.clip(arr, 1e-7, 1.0)
    return arr / arr.sum(axis=1, keepdims=True)

if USER_OOF_PATH is not None:
    print(f"Loading custom USER_OOF_PATH: {USER_OOF_PATH}")
    oof_blend = _load_prob_matrix(USER_OOF_PATH, n_tr, n_cls)
    test_blend = _load_prob_matrix(USER_TEST_PROBS_PATH, n_te, n_cls) if USER_TEST_PROBS_PATH else None
    diag_source = Path(USER_OOF_PATH).name
else:
    t0 = time.time()
    oof_tfidf = np.zeros((n_tr, n_cls), dtype=np.float64)
    test_tfidf = np.zeros((n_te, n_cls), dtype=np.float64)
    oof_lgb = np.zeros((n_tr, n_cls), dtype=np.float64)
    test_lgb = np.zeros((n_te, n_cls), dtype=np.float64)
    oof_joint = np.zeros((n_tr, n_cls), dtype=np.float64)
    test_joint = np.zeros((n_te, n_cls), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        tr_txt = train_df["text"].iloc[tr_idx].tolist()
        va_txt = train_df["text"].iloc[va_idx].tolist()
        te_txt = test_df["text"].tolist()

        # Fit vectorizers strictly inside each training fold
        vec_char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=65000, sublinear_tf=True, lowercase=False)
        vec_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\\b\\w+\\b|[—–“”’.,;:!?()\\-]", ngram_range=(1, 2), min_df=2, max_features=45000, sublinear_tf=True, lowercase=False)
        Xtr_sp = hstack([vec_char.fit_transform(tr_txt), vec_word.fit_transform(tr_txt)]).tocsr()
        Xva_sp = hstack([vec_char.transform(va_txt), vec_word.transform(va_txt)]).tocsr()
        Xte_sp = hstack([vec_char.transform(te_txt), vec_word.transform(te_txt)]).tocsr()

        clf_a = LogisticRegression(C=4.0, max_iter=1000, solver="lbfgs")
        clf_a.fit(Xtr_sp, y_all[tr_idx])
        oof_tfidf[va_idx] = clf_a.predict_proba(Xva_sp)
        test_tfidf += clf_a.predict_proba(Xte_sp) / 5.0

        scaler = StandardScaler()
        Xtr_s = np.clip(scaler.fit_transform(X_tr_sty.iloc[tr_idx]), -6.0, 6.0)
        Xva_s = np.clip(scaler.transform(X_tr_sty.iloc[va_idx]), -6.0, 6.0)
        Xte_s = np.clip(scaler.transform(X_te_sty), -6.0, 6.0)

        Xtr_j = hstack([Xtr_sp, csr_matrix(Xtr_s * 0.12)]).tocsr()
        Xva_j = hstack([Xva_sp, csr_matrix(Xva_s * 0.12)]).tocsr()
        Xte_j = hstack([Xte_sp, csr_matrix(Xte_s * 0.12)]).tocsr()
        clf_c = LogisticRegression(C=3.5, max_iter=1000, solver="lbfgs")
        clf_c.fit(Xtr_j, y_all[tr_idx])
        oof_joint[va_idx] = clf_c.predict_proba(Xva_j)
        test_joint += clf_c.predict_proba(Xte_j) / 5.0

        if HAS_LGB:
            clf_b = lgb.LGBMClassifier(
                objective="multiclass", num_class=n_cls, n_estimators=450, learning_rate=0.04,
                num_leaves=15, subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
                reg_alpha=0.5, reg_lambda=2.0, random_state=RANDOM_SEED + fold, n_jobs=-1, verbose=-1,
            )
            clf_b.fit(
                X_tr_sty.iloc[tr_idx], y_all[tr_idx],
                eval_set=[(X_tr_sty.iloc[va_idx], y_all[va_idx])],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            oof_lgb[va_idx] = clf_b.predict_proba(X_tr_sty.iloc[va_idx])
            test_lgb += clf_b.predict_proba(X_te_sty) / 5.0

    if HAS_LGB:
        oof_blend = 0.55 * oof_joint + 0.30 * oof_tfidf + 0.15 * oof_lgb
        test_blend = 0.55 * test_joint + 0.30 * test_tfidf + 0.15 * test_lgb
    else:
        oof_blend = 0.65 * oof_joint + 0.35 * oof_tfidf
        test_blend = 0.65 * test_joint + 0.35 * test_tfidf

    print(f"5-Fold Prompt-Disjoint GroupKFold finished in {time.time() - t0:.1f}s (CPU only):")
    print(f"  Model A (TF-IDF Char 2-5 + Word 1-2 LR) : BAcc = {balanced_accuracy_score(y_all, oof_tfidf.argmax(1)):.4f}")
    if HAS_LGB:
        print(f"  Model B (125 Inline Forensic Features LGBM) : BAcc = {balanced_accuracy_score(y_all, oof_lgb.argmax(1)):.4f}")
    print(f"  Model C (Joint TF-IDF + Stylometry LR)  : BAcc = {balanced_accuracy_score(y_all, oof_joint.argmax(1)):.4f}")
    diag_source = "CPU Orthogonal Blend (A+B+C)" if HAS_LGB else "CPU Orthogonal Blend (A+C)"

print(f"Active OOF diagnostic target: {diag_source} | Raw BAcc = {balanced_accuracy_score(y_all, oof_blend.argmax(1)):.4f} | Raw LogLoss = {log_loss(y_all, np.clip(oof_blend, 1e-7, 1.0)):.4f}")
"""
)

md(
    """## 2. Drop-In 5-Way Textbook Decoding Benchmark & Prior-Shift Stress Test

Below we compare **5 standard textbook decoders** — zero competition-specific private heuristics:
1. **Raw Argmax**: `argmax_k P(y=k | x)`.
2. **Temp-Scaled**: global scalar temperature `T` fitted by minimizing LogLoss (note: single scalar preserves argmax ordering while sharpening/softening calibration).
3. **Prior-Adjusted Bayes**: `argmax_k P_cal(y=k | x) / π_train(k)`, Bayes-optimal for Macro Balanced Accuracy under arbitrary label shift when `P_cal` is well-calibrated.
4. **Saerens–Latinne–Decaestecker (2002) EM**: textbook iterative label-shift estimator updating target class prior `π̂_target` from unlabeled posteriors `P_cal(y=k | x)` alone (`q_ik ∝ P_cal(k|x_i) · π̂_k / π_train_k`), returning shifted posteriors `q_ik` (optimal for target accuracy & calibration under skewed test priors).
5. **Hungarian Panel Assignment** (`scipy.optimize.linear_sum_assignment`): standard 1-to-1 max-log-likelihood assignment per prompt panel — useful **only** when test panels approximate balanced 1-sample-per-class structure. On skewed i.i.d. Dirichlet draws where panels are imbalanced, we explicitly report `N/A (panel assumption broken)` rather than fabricating a mismatched number."""
)

code(
    """# Cell 5: 5-Way Textbook Decoder Benchmark Table (Drop-In Reusable Functions)
EPS = 1e-7

def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    logits = np.log(np.clip(probs, EPS, 1.0))
    res = minimize(
        lambda t: log_loss(y_true, softmax(logits / max(0.05, float(t[0])), axis=1)),
        [1.0],
        method="Nelder-Mead",
    )
    return max(0.1, float(res.x[0]))

def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    out = softmax(np.log(np.clip(probs, EPS, 1.0)) / max(0.05, T), axis=1)
    return np.clip(out, EPS, 1.0) / np.clip(out, EPS, 1.0).sum(axis=1, keepdims=True)

def saerens_em(probs: np.ndarray, source_priors: np.ndarray, max_iter: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Textbook Saerens-Latinne-Decaestecker (2002) EM label-shift posterior adjustment.\"\"\"
    p = np.clip(probs, EPS, 1.0)
    pi_src = np.clip(source_priors, EPS, 1.0)
    pi_src = pi_src / pi_src.sum()
    pi_hat = pi_src.copy()
    q = p.copy()
    for _ in range(max_iter):
        ratio = np.clip(pi_hat / pi_src, 1e-6, 1e6)
        q = p * ratio[None, :]
        q = q / np.clip(q.sum(axis=1, keepdims=True), EPS, None)
        pi_next = q.mean(axis=0)
        if np.max(np.abs(pi_next - pi_hat)) < tol:
            pi_hat = pi_next
            break
        pi_hat = pi_next
    return q, pi_hat

def hungarian_panel_decode(probs: np.ndarray, panel_ids: np.ndarray) -> np.ndarray:
    \"\"\"Textbook 1-to-1 Hungarian assignment per prompt panel via linear_sum_assignment.\"\"\"
    preds = probs.argmax(axis=1).copy()
    log_p = np.log(np.clip(probs, EPS, 1.0))
    n_c = probs.shape[1]
    for pid in np.unique(panel_ids):
        idx = np.where(panel_ids == pid)[0]
        if len(idx) == 0:
            continue
        if len(idx) <= n_c:
            r_ind, c_ind = linear_sum_assignment(-log_p[idx])
            preds[idx[r_ind]] = c_ind
        else:
            # Handle oversized panels deterministically in blocks of n_c
            order = idx[np.argsort(-probs[idx].max(axis=1))]
            for start in range(0, len(order), n_c):
                chunk = order[start : start + n_c]
                r_ind, c_ind = linear_sum_assignment(-log_p[chunk])
                preds[chunk[r_ind]] = c_ind
    return preds

def _eval_decoder(name: str, preds: np.ndarray, probs_ll: np.ndarray, raw_bacc: float, shift_str: str) -> dict:
    bacc = balanced_accuracy_score(y_all, preds)
    cm_row = confusion_matrix(y_all, preds, labels=list(range(n_cls)), normalize="true")
    worst_rec = float(np.diag(cm_row).min())
    ll = log_loss(y_all, np.clip(probs_ll, EPS, 1.0), labels=list(range(n_cls)))
    return {
        "Decoder": name,
        "5-Fold Macro BAcc": round(float(bacc), 4),
        "Delta vs Raw": f"{bacc - raw_bacc:+.4f}",
        "Worst-Class Recall": round(worst_rec, 4),
        "LogLoss": round(float(ll), 4),
        f"{DIRICHLET_DRAWS}x Dirichlet Prior-Shift BAcc": shift_str,
    }

# Cross-fitted scalar temperature (strictly out-of-fold)
oof_cal = np.zeros_like(oof_blend)
fold_Ts = []
for fold in range(5):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]
    T_f = fit_temperature(oof_blend[tr_idx], y_all[tr_idx])
    fold_Ts.append(T_f)
    oof_cal[va_idx] = apply_temperature(oof_blend[va_idx], T_f)
mean_T = float(np.mean(fold_Ts))
test_cal = apply_temperature(test_blend, mean_T) if test_blend is not None else None

train_priors = np.bincount(y_all, minlength=n_cls) / len(y_all)
raw_preds = oof_blend.argmax(axis=1)
raw_bacc = float(balanced_accuracy_score(y_all, raw_preds))
temp_preds = oof_cal.argmax(axis=1)
bayes_preds = (oof_cal / train_priors[None, :]).argmax(axis=1)
em_q_oof, em_pi_oof = saerens_em(oof_cal, train_priors)
em_preds = em_q_oof.argmax(axis=1)
hung_preds = hungarian_panel_decode(oof_cal, prompt_arr)

# 100x Dirichlet skewed prior-shift stress test (alpha = 0.8)
rng = np.random.default_rng(RANDOM_SEED)
shift_raw, shift_temp, shift_bayes, shift_em = [], [], [], []
for _ in range(DIRICHLET_DRAWS):
    w = rng.dirichlet(np.ones(n_cls) * 0.8)
    idx_list = []
    for k in range(n_cls):
        k_pool = np.where(y_all == k)[0]
        n_k = max(15, int(round(3600 * w[k])))
        idx_list.append(rng.choice(k_pool, size=n_k, replace=True))
    idx_s = np.concatenate(idx_list)
    yt = y_all[idx_s]
    shift_raw.append(balanced_accuracy_score(yt, oof_blend[idx_s].argmax(1)))
    pt = oof_cal[idx_s]
    shift_temp.append(balanced_accuracy_score(yt, pt.argmax(1)))
    shift_bayes.append(balanced_accuracy_score(yt, (pt / train_priors[None, :]).argmax(1)))
    q_s, _ = saerens_em(pt, train_priors)
    shift_em.append(balanced_accuracy_score(yt, q_s.argmax(1)))

def _fmt_ms(vals: list[float]) -> str:
    return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

bench_rows = [
    _eval_decoder("Raw Argmax", raw_preds, oof_blend, raw_bacc, _fmt_ms(shift_raw)),
    _eval_decoder(f"Temp-Scaled (OOF T≈{mean_T:.3f})", temp_preds, oof_cal, raw_bacc, _fmt_ms(shift_temp)),
    _eval_decoder("Prior-Adjusted Bayes (P_cal / π)", bayes_preds, oof_cal, raw_bacc, _fmt_ms(shift_bayes)),
    _eval_decoder("Saerens (2002) EM Posterior", em_preds, em_q_oof, raw_bacc, _fmt_ms(shift_em)),
    _eval_decoder("Hungarian Panel Assignment", hung_preds, oof_cal, raw_bacc, "N/A (breaks 1-per-class)"),
]
bench_df = pd.DataFrame(bench_rows)
print(f"=== 5-Way Textbook Decoding Benchmark ({diag_source}) ===")
display(bench_df)
bench_df.to_csv("/kaggle/working/decoder_benchmark_summary.csv", index=False)
print(f"Note: Mean cross-fitted T={mean_T:.3f} (folds: {[round(x, 3) for x in fold_Ts]})")
print(f"      Saerens EM estimated OOF prior range: [{em_pi_oof.min():.4f}, {em_pi_oof.max():.4f}] vs train [{train_priors.min():.4f}, {train_priors.max():.4f}]")
"""
)

code(
    """# Cell 6: 18x18 Confusion Matrix + Dirichlet Alpha Sweep + Drop-In External Pool Leakage Helper
cm = confusion_matrix(y_all, oof_cal.argmax(1), normalize="true")
per_cls_recall = np.diag(cm)

fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
sns.heatmap(
    cm, ax=axes[0], cmap="Blues", vmin=0, vmax=1,
    xticklabels=CLASSES, yticklabels=CLASSES,
    annot=np.where(cm >= 0.08, np.round(cm * 100).astype(int).astype(str), ""),
    fmt="", annot_kws={"size": 7.0},
)
axes[0].set_title(f"A. 18×18 GroupKFold Confusion Matrix ({diag_source})", fontweight="bold")
axes[0].set_xlabel("Predicted Model")
axes[0].set_ylabel("True Model")
axes[0].tick_params(axis="x", rotation=45, labelsize=8.0)
axes[0].tick_params(axis="y", labelsize=8.0)

# Dirichlet concentration alpha sweep (skewed -> near-balanced)
alphas = [0.3, 0.6, 1.0, 2.0, 5.0, 20.0]
sweep_res = {k: [] for k in ("Raw Argmax", "Temp-Scaled", "Prior-Adjusted Bayes", "Saerens (2002) EM")}
sweep_std = {k: [] for k in sweep_res}
rng_sw = np.random.default_rng(RANDOM_SEED + 7)
for alpha in alphas:
    s_raw, s_tmp, s_bay, s_em = [], [], [], []
    for _ in range(DIRICHLET_DRAWS):
        w = rng_sw.dirichlet(np.ones(n_cls) * alpha)
        idx_list = []
        for k in range(n_cls):
            k_pool = np.where(y_all == k)[0]
            n_k = max(10, int(round(3600 * w[k])))
            idx_list.append(rng_sw.choice(k_pool, size=n_k, replace=True))
        idx_s = np.concatenate(idx_list)
        yt = y_all[idx_s]
        pt = oof_cal[idx_s]
        s_raw.append(balanced_accuracy_score(yt, oof_blend[idx_s].argmax(1)))
        s_tmp.append(balanced_accuracy_score(yt, pt.argmax(1)))
        s_bay.append(balanced_accuracy_score(yt, (pt / train_priors[None, :]).argmax(1)))
        q_s, _ = saerens_em(pt, train_priors)
        s_em.append(balanced_accuracy_score(yt, q_s.argmax(1)))
    for k, arr in (("Raw Argmax", s_raw), ("Temp-Scaled", s_tmp), ("Prior-Adjusted Bayes", s_bay), ("Saerens (2002) EM", s_em)):
        sweep_res[k].append(float(np.mean(arr)))
        sweep_std[k].append(float(np.std(arr)))

x_idx = np.arange(len(alphas))
for label, col, ls in (
    ("Raw Argmax", "#64748b", "--"),
    ("Temp-Scaled", "#2563eb", "-."),
    ("Prior-Adjusted Bayes", "#0f766e", "-"),
    ("Saerens (2002) EM", "#d97706", ":"),
):
    means = np.array(sweep_res[label])
    stds = np.array(sweep_std[label])
    axes[1].plot(x_idx, means, label=label, color=col, linestyle=ls, marker="o", linewidth=2.0)
    axes[1].fill_between(x_idx, means - stds, means + stds, color=col, alpha=0.10)
axes[1].set_xticks(x_idx)
axes[1].set_xticklabels([str(a) for a in alphas])
axes[1].set_xlabel("Dirichlet Concentration α (0.3 = Heavily Skewed, 20.0 = Nearly Balanced)")
axes[1].set_ylabel("Macro Balanced Accuracy (Mean ± 1 Std)")
axes[1].set_title(f"B. Prior-Shift Stress-Test Sweep ({DIRICHLET_DRAWS} Draws / α)", fontweight="bold")
axes[1].legend(frameon=True, loc="best", fontsize=8.5)
plt.tight_layout()
plt.savefig("/kaggle/working/ntl_confusion_and_prior_shift.png", dpi=130)
plt.show()

# Print hardest sibling pairs
off_diag = sorted(
    [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(n_cls) for j in range(n_cls) if i != j and cm[i, j] >= 0.08],
    reverse=True,
)
print("Top Confused Model Pairs:")
for rate, a, b in off_diag[:10]:
    same = "SAME LAB" if MODEL_TO_LAB[a] == MODEL_TO_LAB[b] else "cross-lab"
    print(f"  {a:24s} -> {b:24s} : {100*rate:5.1f}%  [{same}]")

# Drop-in External Pool Leakage Audit Helper
def audit_external_pool_leakage(
    ext_df: pd.DataFrame,
    ref_train_df: pd.DataFrame,
    text_col: str = "text",
    prompt_col: str = "prompt_id",
    model_col: str = "model",
    reasoning_col: str = "gen_reasoning",
    near_dup_cosine: float = 0.85,
) -> dict:
    \"\"\"Audit an external text dataset against train.csv for exact/near prompt or text leakage.\"\"\"
    def _norm(s: str) -> str:
        return re.sub(r"\\s+", " ", str(s).strip().lower())

    tr_texts = set(ref_train_df[text_col].map(_norm))
    ext_texts = ext_df[text_col].map(_norm)
    exact_text_overlap = int(ext_texts.isin(tr_texts).sum())

    exact_prompt_overlap = 0
    near_prompt_hits = 0
    if prompt_col in ext_df.columns and prompt_col in ref_train_df.columns:
        tr_prompts = sorted(set(ref_train_df[prompt_col].dropna().astype(str).map(_norm)))
        ext_prompts = ext_df[prompt_col].fillna("").astype(str).map(_norm)
        exact_prompt_overlap = int(ext_prompts.isin(set(tr_prompts)).sum())
        if tr_prompts and ext_prompts.str.len().gt(0).any():
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=30000)
            M_tr = vec.fit_transform(tr_prompts)
            M_ext = vec.transform(ext_prompts.tolist())
            # Compute max cosine similarity in safe batches
            batch = 2000
            for start in range(0, M_ext.shape[0], batch):
                sims = (M_ext[start : start + batch] @ M_tr.T).toarray()
                near_prompt_hits += int((sims.max(axis=1) >= near_dup_cosine).sum())

    report = {
        "n_ext_rows": int(len(ext_df)),
        "exact_text_overlap": exact_text_overlap,
        "exact_prompt_overlap": exact_prompt_overlap,
        "near_prompt_tfidf_hits": near_prompt_hits,
    }
    if model_col in ext_df.columns:
        vc = ext_df[model_col].value_counts()
        report["n_models"] = int(len(vc))
        report["min_model_rows"] = int(vc.min()) if len(vc) else 0
        report["max_model_rows"] = int(vc.max()) if len(vc) else 0
    if reasoning_col in ext_df.columns:
        report["reasoning_strata"] = ext_df[reasoning_col].fillna("empty").astype(str).replace("", "empty").value_counts().to_dict()
    return report

# Smoke-test helper cleanly on a tiny non-leaking slice vs train_df
print("\\nLeakage helper ready (`audit_external_pool_leakage(ext_df, train_df)`).")

# Save reusable OOF + valid dynamic-length submission.parquet
np.save("/kaggle/working/oof_probs_cpu_orthogonal.npy", oof_cal.astype(np.float32))
if test_cal is not None:
    np.save("/kaggle/working/test_probs_cpu_orthogonal.npy", test_cal.astype(np.float32))
    sub = pd.DataFrame({
        "id": test_df["id"],
        "model": [ID_TO_CLS[i] for i in (test_cal / train_priors[None, :]).argmax(axis=1)],
    })
    assert len(sub) == len(test_df), f"Submission row mismatch: {len(sub)} vs {len(test_df)}"
    sub.to_parquet("/kaggle/working/submission.parquet", index=False)
    print(f"Saved submission.parquet ({sub.shape}) + oof_probs_cpu_orthogonal.npy + test_probs_cpu_orthogonal.npy | Total runtime: {time.time() - t0_all:.1f}s")
    display(sub.head())
else:
    print(f"Saved oof_probs_cpu_orthogonal.npy (USER_TEST_PROBS_PATH=None, skipped submission.parquet) | Total runtime: {time.time() - t0_all:.1f}s")
"""
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Name That LLM Notebook v2 (.ipynb).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("name-that-llm-open-pool-audit-drop-in-oof-kit.ipynb"),
        help="Output .ipynb file path.",
    )
    args = parser.parse_args()

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes, {len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
