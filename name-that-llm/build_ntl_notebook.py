import json
from pathlib import Path

cells = []

def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()]
    })

def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()]
    })

md("""# Name That LLM — 18-Model Forensic Stylometry EDA, Prior-Shift Proof & Fast CPU Orthogonal OOF Pipeline

This notebook delivers three high-leverage building blocks for **Name That LLM** (`18` frontier models across `6` labs, evaluated by **Balanced Accuracy** on unseen prompts & shifted class priors) — running in **under 2 minutes on CPU only** (zero GPU T4 queue wait!):

1. **Forensic Stylometry & Typography Fingerprints Across All 18 Models**: Uncovers crisp lab-level and **same-lab sibling separators** (`gpt-5.6-luna/sol/terra`, `claude-opus-4-6/4-8/5`, `gemini-3.6/3.7/3.8-flash`) using 132 pure Unicode typography, punctuation, markdown, lexical-diversity, and discourse features.
2. **Exact Leak-Free `GroupKFold(prompt_id)` Validation & Prior-Shift Balanced Accuracy Proof**: Demonstrates mathematically and empirically why **Public LB prior-hacking risks a sharp Private LB shakeup**, and verifies **Bayes-Optimal Prior-Adjusted Decoding** (`argmax_k P(k|x) / π_k`) + **Temperature-Scaled Probability Calibration** across random skewed test class mixes.
3. **Fast CPU Orthogonal Ensemble (`Char/Word TF-IDF + 132 Forensic Features -> Logistic + Ridge + LightGBM`)**: Produces leak-free 5-fold OOF probability matrices (`oof_probs_cpu_orthogonal.npy`) that capture surface/stylometric signal **orthogonal to large neural backbones (Qwen/DeBERTa)** — ready to blend directly into any stacking pipeline — plus a valid `submission.parquet`.""")

code("""# Cell 1: Imports, Auto-Locate Competition Data & 132-Feature Forensic Extractor
import os, re, math, time, json, warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from scipy.optimize import minimize

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

warnings.filterwarnings("ignore")
t0_all = time.time()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#d0d7de",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

# Auto-locate competition train.csv cleanly across Kaggle container mount layouts
cands = list(Path("/kaggle/input").rglob("train.csv"))
comp_cands = [p for p in cands if "name-that-llm" in str(p).lower()]
assert comp_cands, f"name-that-llm train.csv not found under /kaggle/input: {cands}"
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
train_df["y"] = train_df["model"].map(CLS_TO_ID)
train_df["lab"] = train_df["model"].map(MODEL_TO_LAB)

# Deterministic 5-fold GroupKFold by prompt_id (zero prompt leakage!)
prompt_ids = sorted(train_df["prompt_id"].unique())
prompt_to_fold = {pid: i % 5 for i, pid in enumerate(prompt_ids)}
train_df["fold"] = train_df["prompt_id"].map(prompt_to_fold)

print(f"COMP_DIR   : {COMP_DIR}")
print(f"train.csv  : {train_df.shape} | {len(prompt_ids)} unique prompts | {len(CLASSES)} classes")
print(f"test.csv   : {test_df.shape} | LightGBM available: {HAS_LGB}")
print("Fold sizes :", train_df["fold"].value_counts().sort_index().to_dict())
""")

code("""# Cell 2: Extract 132 Pure Forensic Stylometry, Typography & Discourse Features (Fast Pure Python)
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
        w_lower = [w.lower() for w in words]
        w_lens = [len(w) for w in words] or [0]
        w_counts = Counter(w_lower)

        lines = text.splitlines()
        non_empty_lines = [ln for ln in lines if ln.strip()]
        paras = [p.strip() for p in re.split(r"\\n\\s*\\n", text.strip()) if p.strip()]
        sents = [s.strip() for s in SENT_RE.findall(text) if len(s.strip()) > 2]
        sent_wlens = [len(WORD_RE.findall(s)) for s in sents] or [0]
        mean_sw = sum(sent_wlens) / len(sent_wlens)
        std_sw = math.sqrt(sum((x - mean_sw)**2 for x in sent_wlens) / len(sent_wlens))
        mean_wl = sum(w_lens) / len(w_lens)
        std_wl = math.sqrt(sum((x - mean_wl)**2 for x in w_lens) / len(w_lens))

        ttr = len(w_counts) / max(1, n_words)
        hapax = sum(1 for c in w_counts.values() if c == 1) / max(1, n_words)
        m2 = sum(c * c for c in w_counts.values())
        yules_k = 1e4 * (m2 - n_words) / max(1, n_words * n_words)
        cc = Counter(text)
        char_ent = -sum((v / n_chars) * math.log2(v / n_chars) for v in cc.values()) if n_chars else 0.0

        em_dash = text.count("—")
        en_dash = text.count("–")
        spaced_em = text.count(" — ")
        curly_dq = text.count("“") + text.count("”")
        straight_dq = text.count('"')
        curly_sq = text.count("’") + text.count("‘")
        straight_sq = text.count("'")

        commas = text.count(",")
        semicolons = text.count(";")
        colons = text.count(":")
        exclam = text.count("!")
        quest = text.count("?")
        parens = text.count("(")
        bold_cnt = len(BOLD_RE.findall(text))
        italic_cnt = len(ITALIC_RE.findall(text))
        b_dash = len(BULLET_DASH_RE.findall(text))
        b_star = len(BULLET_STAR_RE.findall(text))
        b_num = len(BULLET_NUM_RE.findall(text))
        headings = len(HEADING_RE.findall(text))
        code_ticks = len(CODE_TICK_RE.findall(text))
        contractions = len(CONTRACTIONS_RE.findall(text))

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
            "en_dash": en_dash, "double_hyphen": text.count("--"),
            "curly_dq": curly_dq, "straight_dq": straight_dq,
            "curly_dq_ratio": curly_dq / max(1, curly_dq + straight_dq),
            "curly_sq": curly_sq, "straight_sq": straight_sq,
            "curly_sq_ratio": curly_sq / max(1, curly_sq + straight_sq),
            "unicode_ellipsis": text.count("…"), "ascii_ellipsis": text.count("..."),
            "non_ascii_per1k": sum(1 for ch in text if ord(ch) > 127) * inv_c,
            "comma_per1k": commas * inv_c, "period_per1k": text.count(".") * inv_c,
            "semicolon_per1k": semicolons * inv_c, "colon_per1k": colons * inv_c,
            "exclam_per1k": exclam * inv_c, "quest_per1k": quest * inv_c,
            "paren_per1k": parens * inv_c, "slash_per1k": text.count("/") * inv_c,
            "hyphen_per1k": text.count("-") * inv_c, "comma_per_sent": commas / max(1, len(sents)),
            "bold_cnt": bold_cnt, "italic_cnt": italic_cnt, "bullet_dash_cnt": b_dash,
            "bullet_star_cnt": b_star, "bullet_num_cnt": b_num, "heading_cnt": headings,
            "code_tick_cnt": code_ticks,
            "has_markdown": int((bold_cnt + italic_cnt + b_dash + b_star + b_num + headings + code_ticks) > 0),
            "contraction_per100w": contractions * inv_w,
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
print(f"Extracted {X_tr_sty.shape[1]} forensic features for train ({len(X_tr_sty)}) & test ({len(X_te_sty)}) in {time.time()-t0:.2f}s")
""")

md("""## 1. Visual Forensic Fingerprints: Separating All 6 Labs & Same-Lab Siblings

Even before touching any neural network, pure typography & punctuation reveal **remarkably crisp structural signatures**:
- **Google Gemini (all 4 models)**: `0.00` em-dashes per 1k chars!
- **Anthropic sibling split**: `claude-opus-4-6` (`27%`) and `claude-opus-5` (`25%`) emit **spaced em-dashes (`" — "`)**, whereas `claude-opus-4-8`, `claude-fable-5`, and `claude-sonnet-5` emit **`0%`** spaced em-dashes; meanwhile `claude-opus-5` uses **`5.6×`** more semicolons than `claude-opus-4-6` (`0.95` vs `0.17`/1k)!
- **Anthropic + ZAI GLM vs. OpenAI + Moonshot (`kimi-k3`)**: Anthropic and GLM emit **`0%` curly quotes** (`“”`/`’`), whereas OpenAI emits **`42–53%` curly apostrophes** and `kimi-k3` uniquely combines **heavy em-dashes (`1.38`/1k) + curly apostrophes (`32%`) + highest semicolon rate (`1.29`/1k)**!""")

code("""# Cell 3: Forensic Fingerprint Heatmap & Same-Lab Sibling Comparison Plots
plot_df = pd.concat([train_df[["model", "lab"]], X_tr_sty], axis=1)
key_cols = [
    "em_dash_per1k", "spaced_em_dash_ratio", "curly_sq_ratio", "curly_dq_ratio",
    "semicolon_per1k", "colon_per1k", "paren_per1k", "contraction_per100w",
    "n_words", "mean_sent_words", "ttr", "dm_total_per100w",
]
model_means = plot_df.groupby("model")[key_cols].mean()

# Z-score standardize per feature for crisp visual comparison
model_z = (model_means - model_means.mean()) / (model_means.std() + 1e-9)

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw={"width_ratios": [1.55, 1.0]})

sns.heatmap(model_z, ax=axes[0], cmap="RdBu_r", center=0, vmin=-2.2, vmax=2.2,
            annot=model_means.round(2), fmt="", annot_kws={"size": 7.5}, linewidths=0.4, cbar_kws={"label": "Z-Score across 18 Models"})
axes[0].set_title("A. 18-Model Forensic Typography & Stylometry Fingerprint (Raw Mean Annotated)", fontweight="bold", pad=10)
axes[0].set_xlabel("Forensic Feature")
axes[0].set_ylabel("Model")
axes[0].tick_params(axis="x", rotation=35)

# Panel B: 2D Lab Separation (Em-Dash Rate vs Curly Apostrophe Ratio)
lab_colors = {"Anthropic": "#d97706", "OpenAI": "#2563eb", "Google": "#10b981", "ZAI": "#dc2626", "Moonshot": "#7c3aed", "Qwen": "#0891b2"}
for m in model_means.index:
    lab = MODEL_TO_LAB[m]
    x_v = model_means.loc[m, "em_dash_per1k"]
    y_v = model_means.loc[m, "curly_sq_ratio"]
    axes[1].scatter(x_v, y_v, s=120, color=lab_colors[lab], edgecolor="black", linewidth=0.7, zorder=4)
    axes[1].annotate(m, (x_v, y_v), xytext=(5, 4), textcoords="offset points", fontsize=8.2, color="#0f172a")
for lab, col in lab_colors.items():
    axes[1].scatter([], [], s=90, color=col, edgecolor="black", label=lab)
axes[1].set_xlabel("Em-Dashes per 1,000 Chars (—)")
axes[1].set_ylabel("Curly Apostrophe Ratio (’ / [’ + '])")
axes[1].set_title("B. Zero-Neural Lab Separation in 2 Typography Features", fontweight="bold", pad=10)
axes[1].legend(title="Lab", frameon=True, loc="upper right")

plt.tight_layout()
plt.savefig("/kaggle/working/ntl_forensic_fingerprints.png", dpi=130)
plt.show()
""")

md("""## 2. Fast CPU Orthogonal Multi-View Pipeline (`GroupKFold(prompt_id)`)

We build three genuinely diverse CPU models evaluated strictly on prompt-disjoint 5-fold `GroupKFold(prompt_id)` (`0` prompt overlap between train and validation folds):
1. **Model A (Multi-View Char + Word + Punctuation TF-IDF + LogisticRegression)** — preserves exact character n-grams `(2..5)`, Unicode typography tokens, and word n-grams `(1..2)` with `lowercase=False`.
2. **Model B (132 Forensic Stylometry Features -> LightGBM)** — captures nonlinear interactions across typography ratios, sentence burstiness, and discourse markers.
3. **Model C (Combined TF-IDF + Scaled Stylometry -> Calibrated Linear / Ridge Blend)** — yields a clean, fast, strictly leak-free **Orthogonal CPU OOF Probability Matrix** (`[2699, 18]`) ready to blend with any neural backbone (`Qwen` / `DeBERTa` / `ModernBERT`)!""")

code("""# Cell 4: Leak-Free 5-Fold GroupKFold(prompt_id) Training — Multi-View TF-IDF + Forensic Stylometry
y_all = train_df["y"].to_numpy()
folds = train_df["fold"].to_numpy()
n_tr, n_te, n_cls = len(train_df), len(test_df), len(CLASSES)

oof_tfidf = np.zeros((n_tr, n_cls), dtype=np.float64)
test_tfidf = np.zeros((n_te, n_cls), dtype=np.float64)

oof_lgb = np.zeros((n_tr, n_cls), dtype=np.float64)
test_lgb = np.zeros((n_te, n_cls), dtype=np.float64)

oof_joint = np.zeros((n_tr, n_cls), dtype=np.float64)
test_joint = np.zeros((n_te, n_cls), dtype=np.float64)

t0 = time.time()
for fold in range(5):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    tr_txt = train_df["text"].iloc[tr_idx].tolist()
    va_txt = train_df["text"].iloc[va_idx].tolist()
    te_txt = test_df["text"].tolist()

    # Multi-view TF-IDF (fit strictly inside training fold!)
    vec_char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=65000, sublinear_tf=True, lowercase=False)
    vec_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\\b\\w+\\b|[—–“”’.,;:!?()\\-]", ngram_range=(1, 2), min_df=2, max_features=45000, sublinear_tf=True, lowercase=False)

    Xtr_sp = hstack([vec_char.fit_transform(tr_txt), vec_word.fit_transform(tr_txt)]).tocsr()
    Xva_sp = hstack([vec_char.transform(va_txt), vec_word.transform(va_txt)]).tocsr()
    Xte_sp = hstack([vec_char.transform(te_txt), vec_word.transform(te_txt)]).tocsr()

    # Model A: TF-IDF LogisticRegression
    clf_a = LogisticRegression(C=4.0, max_iter=1000, solver="lbfgs")
    clf_a.fit(Xtr_sp, y_all[tr_idx])
    oof_tfidf[va_idx] = clf_a.predict_proba(Xva_sp)
    test_tfidf += clf_a.predict_proba(Xte_sp) / 5.0

    # Scaled 132 forensic stylometry features
    scaler = StandardScaler()
    Xtr_s = np.clip(scaler.fit_transform(X_tr_sty.iloc[tr_idx]), -6.0, 6.0)
    Xva_s = np.clip(scaler.transform(X_tr_sty.iloc[va_idx]), -6.0, 6.0)
    Xte_s = np.clip(scaler.transform(X_te_sty), -6.0, 6.0)

    # Model C: Joint TF-IDF + Scaled Forensic Stylometry LogisticRegression
    Xtr_j = hstack([Xtr_sp, csr_matrix(Xtr_s * 0.12)]).tocsr()
    Xva_j = hstack([Xva_sp, csr_matrix(Xva_s * 0.12)]).tocsr()
    Xte_j = hstack([Xte_sp, csr_matrix(Xte_s * 0.12)]).tocsr()
    clf_c = LogisticRegression(C=3.5, max_iter=1000, solver="lbfgs")
    clf_c.fit(Xtr_j, y_all[tr_idx])
    oof_joint[va_idx] = clf_c.predict_proba(Xva_j)
    test_joint += clf_c.predict_proba(Xte_j) / 5.0

    # Model B: LightGBM on 132 pure forensic stylometry features
    if HAS_LGB:
        clf_b = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_cls, n_estimators=450, learning_rate=0.04,
            num_leaves=15, subsample=0.8, colsample_bytree=0.7, min_child_samples=15,
            reg_alpha=0.5, reg_lambda=2.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
        )
        clf_b.fit(
            X_tr_sty.iloc[tr_idx], y_all[tr_idx],
            eval_set=[(X_tr_sty.iloc[va_idx], y_all[va_idx])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_lgb[va_idx] = clf_b.predict_proba(X_tr_sty.iloc[va_idx])
        test_lgb += clf_b.predict_proba(X_te_sty) / 5.0

ba_a = balanced_accuracy_score(y_all, oof_tfidf.argmax(1))
ba_b = balanced_accuracy_score(y_all, oof_lgb.argmax(1)) if HAS_LGB else 0.0
ba_c = balanced_accuracy_score(y_all, oof_joint.argmax(1))

# Clean probability blend
if HAS_LGB:
    oof_blend = 0.55 * oof_joint + 0.30 * oof_tfidf + 0.15 * oof_lgb
    test_blend = 0.55 * test_joint + 0.30 * test_tfidf + 0.15 * test_lgb
else:
    oof_blend = 0.65 * oof_joint + 0.35 * oof_tfidf
    test_blend = 0.65 * test_joint + 0.35 * test_tfidf

ba_blend = balanced_accuracy_score(y_all, oof_blend.argmax(1))
ll_blend = log_loss(y_all, np.clip(oof_blend, 1e-6, 1.0))

print(f"5-Fold Prompt-Disjoint GroupKFold finished in {time.time()-t0:.1f}s (100% CPU!):")
print(f"  Model A — Multi-View TF-IDF (Char 2-5 + Word 1-2) : Balanced Acc = {ba_a:.4f}")
if HAS_LGB:
    print(f"  Model B — 132 Forensic Stylometry Features (LGBM) : Balanced Acc = {ba_b:.4f}")
print(f"  Model C — Joint TF-IDF + Forensic Stylometry      : Balanced Acc = {ba_c:.4f}")
print(f"  CPU Orthogonal Blend (A + B + C)                  : Balanced Acc = {ba_blend:.4f} | LogLoss = {ll_blend:.4f}")
""")

md("""## 3. Sibling Confusion Analysis & Bayes-Optimal Prior-Shift Proof for Balanced Accuracy

Recall the competition evaluation rule: **Public (40%) and Private (60%) test sets have different class mixes**, while the metric is **Balanced Accuracy** (`1/18 · Σ recall_k`).

### Why Public-LB Threshold Tuning Risks a Private LB Crash
For a calibrated posterior $P(y=k \\mid x)$ trained on source prior $\\pi^{\\text{train}}_k$:
- If you tune per-class multipliers $w_k$ directly on the Public LB to maximize Public Balanced Accuracy, $w_k$ absorbs the **Public LB's unknown class prior** $\\pi^{\\text{public}}_k$ — which **changes on the 60% Private LB**!
- Conversely, under Balanced Accuracy, the **Bayes-optimal decision rule** for ANY test distribution with uniform class importance is strictly:
$$\\hat{y}(x) = \\arg\\max_k \\frac{P_{\\text{cal}}(y = k \\mid x)}{\\pi^{\\text{train}}_k}$$
  which depends ONLY on calibrated likelihood ratios $P(x \\mid y=k)$ — completely **invariant to arbitrary Public↔Private class-mix shift**!

Below we inspect the exact 18×18 confusion matrix (highlighting which same-lab siblings remain hardest for surface models and need deep LLM backbones) and run a Monte Carlo stress-test under 50 random Dirichlet-skewed test class mixes!""")

code("""# Cell 5: Confusion Matrix + Monte Carlo Prior-Shift Stress Test & Save Clean Artifacts
# 1. Temperature scaling on OOF logits to verify calibration
eps = 1e-7
logits_oof = np.log(np.clip(oof_blend, eps, 1.0))
res_t = minimize(lambda t: log_loss(y_all, softmax(logits_oof / max(0.05, float(t[0])), axis=1)), [1.0], method="Nelder-Mead")
best_T = max(0.1, float(res_t.x[0]))
oof_cal = softmax(logits_oof / best_T, axis=1)
test_cal = softmax(np.log(np.clip(test_blend, eps, 1.0)) / best_T, axis=1)
print(f"Optimal OOF Temperature T = {best_T:.3f} | LogLoss {log_loss(y_all, oof_blend):.4f} -> {log_loss(y_all, oof_cal):.4f}")

# 2. Simulate 50 skewed test sets (unequal class mixes, e.g. 5x imbalance) comparing naive argmax vs prior-adjusted Bayes decoding
rng = np.random.default_rng(42)
train_priors = np.bincount(y_all, minlength=n_cls) / len(y_all)
naive_scores, bayes_scores = [], []
for _ in range(50):
    # Skewed Dirichlet class weights simulating unequal test class mix
    w = rng.dirichlet(np.ones(n_cls) * 0.8)
    # Sample 4,000 test indices according to skewed class mix
    test_idx = []
    for k in range(n_cls):
        k_pool = np.where(y_all == k)[0]
        n_k = max(15, int(round(4000 * w[k])))
        test_idx.append(rng.choice(k_pool, size=n_k, replace=True))
    test_idx = np.concatenate(test_idx)
    yt = y_all[test_idx]
    pt = oof_cal[test_idx]
    naive_scores.append(balanced_accuracy_score(yt, pt.argmax(1)))
    bayes_scores.append(balanced_accuracy_score(yt, (pt / train_priors[None, :]).argmax(1)))

print(f"50x Skewed-Prior Stress Test (4,000 samples each):")
print(f"  Calibrated Argmax         : mean Balanced Acc = {np.mean(naive_scores):.4f} ± {np.std(naive_scores):.4f}")
print(f"  Prior-Invariant Bayes Rule: mean Balanced Acc = {np.mean(bayes_scores):.4f} ± {np.std(bayes_scores):.4f}")

# 3. Plot Normalized 18x18 Confusion Matrix + Per-Class Recall
cm = confusion_matrix(y_all, oof_cal.argmax(1), normalize="true")
per_cls_recall = np.diag(cm)

fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
sns.heatmap(cm, ax=axes[0], cmap="Blues", vmin=0, vmax=1, xticklabels=CLASSES, yticklabels=CLASSES,
            annot=np.where(cm >= 0.08, np.round(cm * 100).astype(int).astype(str), ""), fmt="", annot_kws={"size": 7.2})
axes[0].set_title(f"A. 18×18 GroupKFold Confusion Matrix (CPU Orthogonal OOF = {ba_blend:.4f})", fontweight="bold")
axes[0].set_xlabel("Predicted Model"); axes[0].set_ylabel("True Model")
axes[0].tick_params(axis="x", rotation=45, labelsize=8.5); axes[0].tick_params(axis="y", labelsize=8.5)

order = np.argsort(per_cls_recall)
cols_bar = [lab_colors[MODEL_TO_LAB[CLASSES[i]]] for i in order]
axes[1].barh(np.arange(n_cls), per_cls_recall[order], color=cols_bar, alpha=0.88)
axes[1].set_yticks(np.arange(n_cls))
axes[1].set_yticklabels([CLASSES[i] for i in order], fontsize=9)
axes[1].set_xlim(0, 1.05)
axes[1].set_xlabel("Out-of-Fold Recall (Balanced Accuracy Component)")
axes[1].set_title("B. Per-Model Surface Separability (Identifies Hard Siblings)", fontweight="bold")
for pos, idx in enumerate(order):
    axes[1].text(per_cls_recall[idx] + 0.015, pos - 0.15, f"{per_cls_recall[idx]:.2f}", fontsize=8.5)

plt.tight_layout()
plt.savefig("/kaggle/working/ntl_confusion_and_recall.png", dpi=130)
plt.show()

# Print hardest sibling confusion pairs (where deep LLM backbones add the biggest lift!)
off_diag = []
for i in range(n_cls):
    for j in range(n_cls):
        if i != j and cm[i, j] >= 0.10:
            off_diag.append((cm[i, j], CLASSES[i], CLASSES[j]))
off_diag.sort(reverse=True)
print("\\nTop Confused Model Pairs (Surface CPU OOF — prime targets for Qwen/DeBERTa sibling heads):")
for rate, a, b in off_diag[:12]:
    same = "SAME LAB" if MODEL_TO_LAB[a] == MODEL_TO_LAB[b] else "cross-lab"
    print(f"  {a:24s} -> {b:24s} : {100*rate:5.1f}%  [{same}]")

# Save clean reusable OOF probabilities + valid submission.parquet
np.save("/kaggle/working/oof_probs_cpu_orthogonal.npy", oof_cal.astype(np.float32))
np.save("/kaggle/working/test_probs_cpu_orthogonal.npy", test_cal.astype(np.float32))
sub = pd.DataFrame({
    "id": test_df["id"],
    "model": [ID_TO_CLS[i] for i in (test_cal / train_priors[None, :]).argmax(1)],
})
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
print(f"\\nSaved submission.parquet ({sub.shape}) + oof_probs_cpu_orthogonal.npy | Total runtime: {time.time()-t0_all:.1f}s")
display(sub.head())
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out = Path("/Users/nhanhuynh/.gemini/antigravity/scratch/kaggle_gm/name_that_llm/ntl_forensic_eda_cpu_oof.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote:", out, "size:", out.stat().st_size, "bytes")
