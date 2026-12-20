"""
Build 'Santa 2026: 1,000-Puzzle Structural & Algebraic Complexity Atlas'
Zero solution leakage — pure mathematical & structural features for all 200 practice + 1,000 scored puzzles,
plus 5-fold CV family & lower-bound prediction models trained on practice_puzzles.csv.
"""
import argparse, csv, json, math, random, time
from collections import Counter
from pathlib import Path

t0 = time.time()
_ap = argparse.ArgumentParser(description="Build Santa 2026 algebraic complexity atlas.")
_ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing Santa 2026 CSVs.")
_ap.add_argument("--out-dir", type=Path, default=Path("atlas_dataset"), help="Output directory for atlas artifacts.")
_args = _ap.parse_args()
DATA_DIR = _args.data_dir
OUT_DIR = _args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fast deterministic Miller-Rabin + Pollard-Rho for 64-bit integers (up to 10^18)
def is_prime(n: int) -> bool:
    if n < 2: return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p: return True
        if n % p == 0: return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def pollard_rho(n: int) -> int:
    if n % 2 == 0: return 2
    if n % 3 == 0: return 3
    for c in range(1, 20):
        x, y, d = 2, 2, 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            if d == n: break
        if 1 < d < n:
            return d
    return n

def factorize(n: int):
    """Return sorted list of prime factors (with multiplicity) for positive 64-bit integer."""
    if n <= 1: return []
    out = []
    # Quick trial division by small primes up to 100
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        while n % p == 0:
            out.append(p)
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1: continue
        if is_prime(m):
            out.append(m)
            continue
        d = pollard_rho(m)
        if d == m:
            out.append(m)
        else:
            stack.append(d)
            stack.append(m // d)
    out.sort()
    return out

def wnaf_weight(n: int) -> int:
    """Standard NAF (non-adjacent form) Hamming weight of positive integer."""
    w = 0
    while n > 0:
        if n & 1:
            z = 2 - (n & 3)
            n -= z
            w += 1
        n >>= 1
    return w

def analyze_puzzle(row, split_name):
    pid = row["id"]
    starts = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    vlim = int(row["value_limit"])
    regs = int(row["registers"])
    n_starts = len(starts)
    n_targets = len(targets)

    t_sorted = sorted(targets)
    bits = [t.bit_length() for t in t_sorted]
    popcounts = [t.bit_count() for t in t_sorted]
    nafs = [wnaf_weight(t) for t in t_sorted]
    max_start = max(starts)
    min_start = min(starts)

    # Exact prime factorization of every target!
    factors_list = [factorize(t) for t in t_sorted]
    n_prime_targets = sum(1 for fs in factors_list if len(fs) == 1)
    n_smooth_1k = sum(1 for fs in factors_list if fs and fs[-1] <= 1000)
    n_smooth_1m = sum(1 for fs in factors_list if fs and fs[-1] <= 1_000_000)
    mean_n_factors = sum(len(fs) for fs in factors_list) / max(1, n_targets)
    mean_max_pf_bits = sum((fs[-1].bit_length() if fs else 0) for fs in factors_list) / max(1, n_targets)
    mean_min_pf_bits = sum((fs[0].bit_length() if fs else 0) for fs in factors_list) / max(1, n_targets)

    # Shared prime factor structure across targets (huge signal for multiplicative & shared families!)
    pf_doc_freq = Counter()
    all_distinct_pfs = set()
    big_pfs_gt100 = Counter()
    for fs in factors_list:
        sfs = set(fs)
        all_distinct_pfs.update(sfs)
        for p in sfs:
            pf_doc_freq[p] += 1
            if p > 100:
                big_pfs_gt100[p] += 1
    shared_big_pfs = sum(1 for p, c in big_pfs_gt100.items() if c >= 2)
    max_big_pf_share = max((c for c in big_pfs_gt100.values()), default=0)
    frac_targets_sharing_big_pf = sum(
        1 for fs in factors_list if any(big_pfs_gt100[p] >= 2 for p in set(fs))
    ) / max(1, n_targets)

    # Pairwise GCD & divisibility & small-difference graph across targets
    pair_cnt = max(1, n_targets * (n_targets - 1) // 2)
    gcd_gt100_pairs = 0
    gcd_gt1e4_pairs = 0
    exact_div_pairs = 0
    small_diff_1e4_pairs = 0
    small_diff_1e6_pairs = 0
    small_ratio_close_pairs = 0
    max_gcd_bits = 0
    sum_gcd_bits = 0
    adj_diff_bits = []

    for i in range(n_targets):
        ti = t_sorted[i]
        if i + 1 < n_targets:
            d_adj = t_sorted[i + 1] - ti
            adj_diff_bits.append(d_adj.bit_length() if d_adj > 0 else 0)
        for j in range(i + 1, n_targets):
            tj = t_sorted[j]
            g = math.gcd(ti, tj)
            gb = g.bit_length()
            sum_gcd_bits += gb
            if gb > max_gcd_bits: max_gcd_bits = gb
            if g > 100: gcd_gt100_pairs += 1
            if g > 10_000: gcd_gt1e4_pairs += 1
            if tj % ti == 0: exact_div_pairs += 1
            diff = tj - ti
            if diff <= 10_000: small_diff_1e4_pairs += 1
            if diff <= 1_000_000: small_diff_1e6_pairs += 1
            q, rem = divmod(tj, ti)
            if q <= 64 and (rem <= 10_000 or (ti - rem) <= 10_000):
                small_ratio_close_pairs += 1

    # Check if targets share common residue or small quotient/remainder against each other or starting values
    start_div_targets = sum(1 for t in t_sorted if any(t % s == 0 for s in starts if s > 1))
    # Bit-span and headroom vs value_limit
    vlim_bits = vlim.bit_length()
    max_t_bits = max(bits)
    min_t_bits = min(bits)
    mean_t_bits = sum(bits) / n_targets
    vlim_headroom_bits = vlim_bits - max_t_bits
    reg_pressure_ratio = n_targets / max(1, regs - n_starts)

    # Naive binary-chain cost estimate & information-theoretic rough lower bound
    est_indep_chain = sum(b + w for b, w in zip(bits, nafs))
    # Exact doubling lower bound for largest target from max_start
    lb_doubling = max(n_targets, math.ceil(math.log2(max(1.0, t_sorted[-1] / max(1, max_start)))))

    return {
        "id": pid,
        "split": split_name,
        "n_starts": n_starts,
        "n_targets": n_targets,
        "registers": regs,
        "value_limit_bits": vlim_bits,
        "vlim_headroom_bits": vlim_headroom_bits,
        "min_start": min_start,
        "max_start": max_start,
        "min_target_bits": min_t_bits,
        "median_target_bits": bits[n_targets // 2],
        "mean_target_bits": round(mean_t_bits, 3),
        "max_target_bits": max_t_bits,
        "target_bit_span": max_t_bits - min_t_bits,
        "mean_popcount": round(sum(popcounts) / n_targets, 3),
        "mean_naf_weight": round(sum(nafs) / n_targets, 3),
        "n_prime_targets": n_prime_targets,
        "frac_prime_targets": round(n_prime_targets / n_targets, 4),
        "frac_smooth_1k": round(n_smooth_1k / n_targets, 4),
        "frac_smooth_1m": round(n_smooth_1m / n_targets, 4),
        "mean_n_prime_factors": round(mean_n_factors, 3),
        "mean_max_pf_bits": round(mean_max_pf_bits, 3),
        "mean_min_pf_bits": round(mean_min_pf_bits, 3),
        "n_distinct_primes": len(all_distinct_pfs),
        "shared_big_primes_gt100": shared_big_pfs,
        "max_big_pf_share": max_big_pf_share,
        "frac_targets_sharing_big_pf": round(frac_targets_sharing_big_pf, 4),
        "mean_pair_gcd_bits": round(sum_gcd_bits / pair_cnt, 3),
        "max_pair_gcd_bits": max_gcd_bits,
        "frac_pairs_gcd_gt100": round(gcd_gt100_pairs / pair_cnt, 4),
        "frac_pairs_gcd_gt1e4": round(gcd_gt1e4_pairs / pair_cnt, 4),
        "exact_div_pairs": exact_div_pairs,
        "small_diff_1e4_pairs": small_diff_1e4_pairs,
        "small_diff_1e6_pairs": small_diff_1e6_pairs,
        "small_ratio_close_pairs": small_ratio_close_pairs,
        "min_adj_diff_bits": min(adj_diff_bits) if adj_diff_bits else 0,
        "median_adj_diff_bits": sorted(adj_diff_bits)[len(adj_diff_bits) // 2] if adj_diff_bits else 0,
        "frac_div_by_start": round(start_div_targets / n_targets, 4),
        "reg_pressure_ratio": round(reg_pressure_ratio, 4),
        "est_indep_naf_steps": est_indep_chain,
        "doubling_lower_bound": lb_doubling,
        "true_family": row.get("family", ""),
        "true_design_tier": row.get("design_tier", ""),
        "true_lower_bound": int(row["lower_bound"]) if row.get("lower_bound") else -1,
    }

with open(DATA_DIR / "practice_puzzles.csv", newline="", encoding="utf-8") as f:
    prac_raw = list(csv.DictReader(f))
with open(DATA_DIR / "puzzles.csv", newline="", encoding="utf-8") as f:
    scored_raw = list(csv.DictReader(f))
with open(DATA_DIR / "sample_submission.csv", newline="", encoding="utf-8") as f:
    sample_sub = {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(f)}

print(f"Analyzing {len(prac_raw)} practice + {len(scored_raw)} scored puzzles (exact 64-bit prime factorization + GCD/diff graphs)...")
prac_feats = [analyze_puzzle(r, "practice") for r in prac_raw]
scored_feats = [analyze_puzzle(r, "scored") for r in scored_raw]
for r in scored_feats:
    r["sample_sub_steps"] = sample_sub.get(r["id"], -1)
for r in prac_feats:
    r["sample_sub_steps"] = -1

print(f"Factorization & structural analysis finished in {time.time()-t0:.1f}s!")

# Print per-family signature on practice_puzzles.csv!
print("\n=== PRACTICE PUZZLE FAMILY SIGNATURES (200 puzzles) ===")
by_fam = {}
for r in prac_feats:
    by_fam.setdefault(r["true_family"], []).append(r)
for fam, items in sorted(by_fam.items()):
    n = len(items)
    def avg(k): return sum(x[k] for x in items) / n
    print(f"  {fam:15s} (n={n:2d}) | n_t={avg('n_targets'):4.1f} | max_b={avg('max_target_bits'):4.1f} | "
          f"smooth1m={avg('frac_smooth_1m'):.2f} | share_pf={avg('frac_targets_sharing_big_pf'):.2f} | "
          f"gcd>1e4={avg('frac_pairs_gcd_gt1e4'):.2f} | sdiff1e6={avg('small_diff_1e6_pairs'):5.1f} | "
          f"min_adj_b={avg('min_adj_diff_bits'):4.1f} | lb={avg('true_lower_bound'):4.1f}")

# Simple pure-Python standardized k-NN / nearest-centroid + distance-weighted kNN (k=7) classifier with 5-fold CV
num_keys = [
    "n_starts", "n_targets", "value_limit_bits", "vlim_headroom_bits", "min_start", "max_start",
    "min_target_bits", "median_target_bits", "mean_target_bits", "max_target_bits", "target_bit_span",
    "mean_popcount", "mean_naf_weight", "frac_prime_targets", "frac_smooth_1k", "frac_smooth_1m",
    "mean_n_prime_factors", "mean_max_pf_bits", "mean_min_pf_bits", "shared_big_primes_gt100",
    "max_big_pf_share", "frac_targets_sharing_big_pf", "mean_pair_gcd_bits", "max_pair_gcd_bits",
    "frac_pairs_gcd_gt100", "frac_pairs_gcd_gt1e4", "exact_div_pairs", "small_diff_1e4_pairs",
    "small_diff_1e6_pairs", "small_ratio_close_pairs", "min_adj_diff_bits", "median_adj_diff_bits",
    "frac_div_by_start",
]

# Standardize using practice stats
means = {k: sum(r[k] for r in prac_feats) / len(prac_feats) for k in num_keys}
stds = {k: max(1e-6, math.sqrt(sum((r[k] - means[k])**2 for r in prac_feats) / len(prac_feats))) for k in num_keys}
def vec(r): return [(r[k] - means[k]) / stds[k] for k in num_keys]

p_vecs = [vec(r) for r in prac_feats]
p_fams = [r["true_family"] for r in prac_feats]
p_lbs = [r["true_lower_bound"] for r in prac_feats]

def knn_predict(v, train_vs, train_ys, train_lbs, k=7):
    dists = []
    for tv, ty, tlb in zip(train_vs, train_ys, train_lbs):
        d = math.sqrt(sum((a - b)**2 for a, b in zip(v, tv)))
        dists.append((d, ty, tlb))
    dists.sort(key=lambda x: x[0])
    top = dists[:k]
    w_cls = Counter()
    w_lb_num, w_lb_den = 0.0, 0.0
    for d, ty, tlb in top:
        w = 1.0 / (d + 0.15)
        w_cls[ty] += w
        w_lb_num += w * tlb
        w_lb_den += w
    best_cls, best_w = w_cls.most_common(1)[0]
    conf = best_w / sum(w_cls.values())
    return best_cls, round(conf, 4), round(w_lb_num / w_lb_den, 1)

# 5-fold CV on practice_puzzles
idxs = list(range(len(prac_feats)))
random.Random(42).shuffle(idxs)
cv_ok = 0
lb_abs_errs = []
for fold in range(5):
    val_i = set(idxs[fold::5])
    tr_v = [p_vecs[i] for i in range(len(prac_feats)) if i not in val_i]
    tr_y = [p_fams[i] for i in range(len(prac_feats)) if i not in val_i]
    tr_lb = [p_lbs[i] for i in range(len(prac_feats)) if i not in val_i]
    for i in val_i:
        pred_f, conf, pred_lb = knn_predict(p_vecs[i], tr_v, tr_y, tr_lb, k=7)
        prac_feats[i]["pred_family"] = pred_f
        prac_feats[i]["pred_family_conf"] = conf
        prac_feats[i]["est_lower_bound"] = pred_lb
        if pred_f == p_fams[i]: cv_ok += 1
        lb_abs_errs.append(abs(pred_lb - p_lbs[i]))

print(f"\n5-Fold CV on practice_puzzles (200): family accuracy = {cv_ok}/{len(prac_feats)} ({100*cv_ok/len(prac_feats):.1f}%), lower_bound MAE = {sum(lb_abs_errs)/len(lb_abs_errs):.2f} steps")

# Predict family + lower_bound on all 1,000 scored puzzles!
for r in scored_feats:
    pred_f, conf, pred_lb = knn_predict(vec(r), p_vecs, p_fams, p_lbs, k=7)
    r["pred_family"] = pred_f
    r["pred_family_conf"] = conf
    r["est_lower_bound"] = pred_lb

pred_counts = Counter(r["pred_family"] for r in scored_feats)
print("\n=== PREDICTED FAMILY DISTRIBUTION ON 1,000 SCORED PUZZLES ===")
for fam, cnt in pred_counts.most_common():
    sub = [r for r in scored_feats if r["pred_family"] == fam]
    print(f"  {fam:15s}: {cnt:4d} puzzles | mean n_targets={sum(x['n_targets'] for x in sub)/cnt:4.1f} | "
          f"mean max_bits={sum(x['max_target_bits'] for x in sub)/cnt:4.1f} | "
          f"mean sample_steps={sum(x['sample_sub_steps'] for x in sub)/cnt:6.1f} | "
          f"mean est_lb={sum(x['est_lower_bound'] for x in sub)/cnt:4.1f}")

# Save clean Atlas CSVs
def write_csv(path, rows):
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

write_csv(OUT_DIR / "scored_puzzles_atlas.csv", scored_feats)
write_csv(OUT_DIR / "practice_puzzles_atlas.csv", prac_feats)

# Save summary JSON
summary = {
    "dataset": "Santa 2026: 1,000-Puzzle Structural & Algebraic Complexity Atlas",
    "n_scored": len(scored_feats),
    "n_practice": len(prac_feats),
    "practice_5fold_family_acc": round(cv_ok / len(prac_feats), 4),
    "practice_5fold_lb_mae": round(sum(lb_abs_errs) / len(lb_abs_errs), 2),
    "scored_predicted_families": dict(pred_counts),
    "scored_total_sample_steps": sum(r["sample_sub_steps"] for r in scored_feats),
    "scored_sum_est_lower_bounds": round(sum(r["est_lower_bound"] for r in scored_feats), 1),
}
(OUT_DIR / "atlas_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\nWrote Santa 2026 Atlas files to:", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name}: {p.stat().st_size:,} bytes")
