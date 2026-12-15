// Fast, spec-verified C++20 Multi-Family Baseline Solver for Santa 2026 - The Elf Calculator
// Combines:
//  1) Starting-value reuse + exact-division/multiplicative factor shortcuts
//  2) Shared Balanced Base-B (w-NAF / Horner) multi-target synthesis across candidate bases B in {32, 64, 128}
//  3) Difference-tree / residual chaining (t_j = t_i +/- delta) when targets share close values
//  4) Strict 48-register, value_limit <= 10^18, exact-division verifier on every generated program
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using i64 = long long;
using i128 = __int128_t;

struct Op {
    char op;
    int a, b, dst;
};

struct Puzzle {
    std::string id;
    std::vector<i64> starts;
    std::vector<i64> targets;
    i64 vlim;
    int nreg;
};

static std::vector<i64> parse_int_list(const std::string& s) {
    std::vector<i64> out;
    i64 cur = 0;
    bool in_num = false, neg = false;
    for (char c : s) {
        if (c == '-') { neg = true; in_num = true; cur = 0; }
        else if (c >= '0' && c <= '9') {
            if (!in_num) { in_num = true; cur = 0; neg = false; }
            cur = cur * 10 + (c - '0');
        } else {
            if (in_num) { out.push_back(neg ? -cur : cur); in_num = false; neg = false; }
        }
    }
    if (in_num) out.push_back(neg ? -cur : cur);
    return out;
}

static std::vector<Puzzle> load_puzzles(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line); // header
    std::vector<Puzzle> res;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // Parse CSV with quoted JSON arrays
        std::vector<std::string> fields;
        std::string cur;
        bool in_q = false;
        for (size_t i = 0; i < line.size(); ++i) {
            char c = line[i];
            if (c == '"') { in_q = !in_q; }
            else if (c == ',' && !in_q) { fields.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        fields.push_back(cur);
        if (fields.size() < 5) continue;
        Puzzle p;
        p.id = fields[0];
        p.starts = parse_int_list(fields[1]);
        p.targets = parse_int_list(fields[2]);
        p.vlim = std::stoll(fields[3]);
        p.nreg = std::stoi(fields[4]);
        res.push_back(std::move(p));
    }
    return res;
}

static bool verify_program(const Puzzle& p, const std::vector<Op>& prog, std::string& err) {
    if ((int)prog.size() > 4096) { err = "too long"; return false; }
    std::vector<i64> reg(p.nreg, 0);
    std::unordered_set<i64> need(p.targets.begin(), p.targets.end());
    for (size_t i = 0; i < p.starts.size(); ++i) {
        reg[i] = p.starts[i];
        need.erase(reg[i]);
    }
    for (size_t s = 0; s < prog.size(); ++s) {
        const auto& ins = prog[s];
        if (ins.a < 0 || ins.a >= p.nreg || ins.b < 0 || ins.b >= p.nreg || ins.dst < 0 || ins.dst >= p.nreg) {
            err = "bad reg"; return false;
        }
        i128 va = reg[ins.a], vb = reg[ins.b], val = 0;
        if (ins.op == '+') val = va + vb;
        else if (ins.op == '-') val = va - vb;
        else if (ins.op == '*') val = va * vb;
        else if (ins.op == '/') {
            if (vb == 0 || (va % vb) != 0) { err = "bad div"; return false; }
            val = va / vb;
        } else { err = "bad op"; return false; }
        if (val < -(i128)p.vlim || val > (i128)p.vlim) { err = "overflow"; return false; }
        reg[ins.dst] = (i64)val;
        need.erase((i64)val);
    }
    if (!need.empty()) { err = "missing targets"; return false; }
    return true;
}

// Balanced signed-digit decomposition in base B (even B = 2^w): digits in [-B/2, B/2]
static std::vector<int> balanced_base_digits(i64 val, int B) {
    if (val == 0) return {0};
    int half = B / 2;
    std::vector<int> digs;
    i64 x = val;
    while (x != 0) {
        i64 r = x % B;
        if (r > half) { r -= B; x = (x - r) / B; }
        else if (r < -half) { r += B; x = (x - r) / B; }
        else { x = (x - r) / B; }
        digs.push_back((int)r);
    }
    std::reverse(digs.begin(), digs.end());
    return digs;
}

// Emit a single integer `val` into `dst` using precomputed digit table (reg_of[d] for small d in [1..max_d])
// and `reg_B` holding base B, plus scratch register `tmp` (disjoint from table and dst if needed)
static bool emit_val_base(i64 val, int dst, int B, int reg_B, int reg_two,
                          const std::unordered_map<i64, int>& val_to_reg,
                          i64 vlim, std::vector<Op>& prog) {
    if (val == 0) {
        int r1 = val_to_reg.at(1);
        prog.push_back({'-', r1, r1, dst});
        return true;
    }
    auto it = val_to_reg.find(val);
    if (it != val_to_reg.end()) {
        if (it->second != dst) {
            int r1 = val_to_reg.at(1);
            prog.push_back({'*', it->second, r1, dst});
        }
        return true;
    }
    auto it_neg = val_to_reg.find(-val);
    if (it_neg != val_to_reg.end()) {
        int r1 = val_to_reg.at(1);
        prog.push_back({'-', r1, r1, dst});
        prog.push_back({'-', dst, it_neg->second, dst});
        return true;
    }

    auto digs = balanced_base_digits(val, B);
    // Initialize dst with leading digit digs[0]
    int d0 = digs[0];
    if (d0 > 0) {
        auto itd = val_to_reg.find(d0);
        if (itd != val_to_reg.end()) {
            // Delay copy if we have another digit: directly multiply by B!
            if (digs.size() >= 2) {
                i128 cur = (i128)d0 * B;
                if (cur > vlim || cur < -vlim) return false;
                prog.push_back({'*', itd->second, reg_B, dst});
                // Now add/sub digs[1]
                int d1 = digs[1];
                if (d1 > 0) {
                    auto it1 = val_to_reg.find(d1);
                    if (it1 == val_to_reg.end()) return false;
                    prog.push_back({'+', dst, it1->second, dst});
                } else if (d1 < 0) {
                    auto it1 = val_to_reg.find(-d1);
                    if (it1 == val_to_reg.end()) return false;
                    prog.push_back({'-', dst, it1->second, dst});
                }
                i128 acc = cur + d1;
                if (acc > vlim || acc < -vlim) return false;
                for (size_t i = 2; i < digs.size(); ++i) {
                    acc *= B;
                    if (acc > vlim || acc < -vlim) return false;
                    prog.push_back({'*', dst, reg_B, dst});
                    int di = digs[i];
                    if (di > 0) {
                        auto iti = val_to_reg.find(di);
                        if (iti == val_to_reg.end()) return false;
                        acc += di;
                        if (acc > vlim || acc < -vlim) return false;
                        prog.push_back({'+', dst, iti->second, dst});
                    } else if (di < 0) {
                        auto iti = val_to_reg.find(-di);
                        if (iti == val_to_reg.end()) return false;
                        acc += di;
                        if (acc > vlim || acc < -vlim) return false;
                        prog.push_back({'-', dst, iti->second, dst});
                    }
                }
                return (i64)acc == val;
            } else {
                int r1 = val_to_reg.at(1);
                prog.push_back({'*', itd->second, r1, dst});
                return true;
            }
        }
        return false;
    } else {
        // Negative leading digit
        auto itd = val_to_reg.find(-d0);
        if (itd == val_to_reg.end()) return false;
        int r1 = val_to_reg.at(1);
        prog.push_back({'-', r1, r1, dst});
        prog.push_back({'-', dst, itd->second, dst});
        i128 acc = d0;
        for (size_t i = 1; i < digs.size(); ++i) {
            acc *= B;
            if (acc > vlim || acc < -vlim) return false;
            prog.push_back({'*', dst, reg_B, dst});
            int di = digs[i];
            if (di > 0) {
                auto iti = val_to_reg.find(di);
                if (iti == val_to_reg.end()) return false;
                acc += di;
                if (acc > vlim || acc < -vlim) return false;
                prog.push_back({'+', dst, iti->second, dst});
            } else if (di < 0) {
                auto iti = val_to_reg.find(-di);
                if (iti == val_to_reg.end()) return false;
                acc += di;
                if (acc > vlim || acc < -vlim) return false;
                prog.push_back({'-', dst, iti->second, dst});
            }
        }
        return (i64)acc == val;
    }
}

// Strategy 1: Shared Balanced-Base-B Solver with Difference-Chain Reuse & Free-Register Cache
// Uses B in {16, 32, 64} where ALL digits 1..B/2 fit in registers!
// Even better: for B=64, digits 1..32 take only 32 registers, leaving 16 registers for starts + B + working cache!
static std::vector<Op> solve_balanced_base(const Puzzle& p, int B, bool use_diff_chain) {
    std::vector<Op> prog;
    int half = B / 2;
    int nreg = p.nreg;
    int s0 = 0; // first nonzero starting value
    for (size_t i = 0; i < p.starts.size(); ++i) {
        if (p.starts[i] != 0) { s0 = (int)i; break; }
    }
    // Check if we have enough registers: need half digits + 1 (for B) + 2 scratch/cache
    if (half + 4 > nreg || B > p.vlim) return {};

    // Build digit table 1..half + B into registers 0..half (careful: save s0 first if s0==0!)
    // Actually keep starts untouched? No, we only need s0 to make 1 = s0/s0, unless a target IS a start!
    // Check which targets are NOT already in starts:
    std::unordered_set<i64> start_set(p.starts.begin(), p.starts.end());
    std::vector<i64> rem;
    for (i64 t : p.targets) {
        if (!start_set.count(t)) rem.push_back(t);
    }
    if (rem.empty()) return prog;

    // Put 1 into reg 0? If s0 != 0 we can overwrite reg 0 directly; if s0 == 0 we do reg[0] = reg[0]/reg[0] -> 1!
    std::unordered_map<i64, int> val_to_reg;
    auto set_reg = [&](int r, i64 v) { val_to_reg[v] = r; };

    // Reserve registers:
    // r = 0 -> 1
    // r = 1 -> 2
    // ...
    // r = half-1 -> half
    // r = half -> B
    // r = half+1 .. nreg-1 -> target/prefix cache + scratch!
    prog.push_back({'/', s0, s0, 0}); set_reg(0, 1);
    if (half >= 2) { prog.push_back({'+', 0, 0, 1}); set_reg(1, 2); }
    for (int d = 3; d <= half; ++d) {
        if (d % 2 == 0) {
            prog.push_back({'+', (d / 2) - 1, (d / 2) - 1, d - 1});
        } else {
            // d = (d-1) + 1 or (d/2) + (d/2 + 1)
            prog.push_back({'+', d - 2, 0, d - 1});
        }
        set_reg(d - 1, d);
    }
    // Build B = half + half in reg[half]
    int reg_B = half;
    prog.push_back({'+', half - 1, half - 1, reg_B});
    set_reg(reg_B, B);

    int scratch = nreg - 1;
    int cache_start = reg_B + 1;
    int cache_end = scratch; // [cache_start, cache_end) holds recently produced target values for difference chaining!
    std::vector<std::pair<i64, int>> cache; // (value, reg)
    int next_cache_slot = cache_start;

    std::sort(rem.begin(), rem.end());
    for (i64 t : rem) {
        if (val_to_reg.count(t)) continue; // already produced while building digits!

        // Candidate A: Direct balanced base-B synthesis into scratch (or cache slot)
        int dst = (cache_start < cache_end) ? next_cache_slot : scratch;
        std::vector<Op> best_ops;
        bool ok_a = emit_val_base(t, dst, B, reg_B, 1, val_to_reg, p.vlim, best_ops);

        // Candidate B: Difference from any cached previous target value (t = prev + delta)
        if (use_diff_chain && !cache.empty()) {
            for (const auto& [pv, pr] : cache) {
                i128 diff128 = (i128)t - (i128)pv;
                if (diff128 < -(i128)p.vlim || diff128 > (i128)p.vlim) continue;
                i64 diff = (i64)diff128;
                if (diff == 0) { best_ops.clear(); ok_a = true; break; }
                // Quick 1-op check if |diff| is in digit table
                if (val_to_reg.count(diff)) {
                    std::vector<Op> cand = {{'+', pr, val_to_reg[diff], dst}};
                    if (!ok_a || cand.size() < best_ops.size()) { best_ops = std::move(cand); ok_a = true; }
                    continue;
                }
                if (val_to_reg.count(-diff)) {
                    std::vector<Op> cand = {{'-', pr, val_to_reg[-diff], dst}};
                    if (!ok_a || cand.size() < best_ops.size()) { best_ops = std::move(cand); ok_a = true; }
                    continue;
                }
                // General multi-op delta into scratch, then dst = pr + scratch (only if scratch != dst and scratch != pr)
                if (scratch != dst && scratch != pr) {
                    std::vector<Op> cand;
                    if (emit_val_base(std::llabs(diff), scratch, B, reg_B, 1, val_to_reg, p.vlim, cand)) {
                        cand.push_back({diff > 0 ? '+' : '-', pr, scratch, dst});
                        if (!ok_a || cand.size() < best_ops.size()) { best_ops = std::move(cand); ok_a = true; }
                    }
                }
                // Exact multiple check: t = pv * q
                if (pv != 0 && (t % pv) == 0) {
                    i64 q = t / pv;
                    if (val_to_reg.count(q)) {
                        std::vector<Op> cand = {{'*', pr, val_to_reg[q], dst}};
                        if (!ok_a || cand.size() < best_ops.size()) { best_ops = std::move(cand); ok_a = true; }
                    } else if (scratch != dst && scratch != pr && std::llabs(q) <= p.vlim) {
                        std::vector<Op> cand;
                        if (emit_val_base(q, scratch, B, reg_B, 1, val_to_reg, p.vlim, cand)) {
                            cand.push_back({'*', pr, scratch, dst});
                            if (!ok_a || cand.size() < best_ops.size()) { best_ops = std::move(cand); ok_a = true; }
                        }
                    }
                }
            }
        }
        if (!ok_a) return {};
        prog.insert(prog.end(), best_ops.begin(), best_ops.end());

        // Update cache slot
        if (cache_start < cache_end && !best_ops.empty()) {
            bool updated = false;
            for (auto& kv : cache) {
                if (kv.second == dst) { kv.first = t; updated = true; break; }
            }
            if (!updated) cache.push_back({t, dst});
            next_cache_slot = cache_start + ((next_cache_slot - cache_start + 1) % (cache_end - cache_start));
        }
    }
    return prog;
}

// Strategy 2: Compact Odd-Digits-Only Base-B (B = 128 -> only 32 odd digits? No: half=64 needs 32 odds, B=64 needs only 16 odds -> 30 FREE cache regs!)
// Even better: Base B=64 with ONLY ODD digits {1,3,5,...,31} + {2,4,8,16,32,64} = 22 registers total, leaving 25 cache registers!
//Wait: balanced base-64 needs even digits too (e.g. 12 = 3*4 -> 2 ops), OR odd-digit w-NAF (window w=6: digits ALWAYS ODD in [-31..+31] plus doubling!).
// Let's also implement pure w-NAF (window w=5: odd digits 1..15 in 8 regs + 2 -> only 9 regs used, 38 cache regs!) + Base-32 + Base-64!

static std::vector<Op> solve_wnaf_window(const Puzzle& p, int w) {
    // Odd digits 1, 3, 5, ..., (2^(w-1) - 1) plus 2 -> total regs = 2^(w-2) + 1
    int n_odds = 1 << (w - 2);
    int nreg = p.nreg;
    if (n_odds + 4 > nreg || (2 * n_odds - 1) > p.vlim) return {};
    int s0 = 0;
    for (size_t i = 0; i < p.starts.size(); ++i) if (p.starts[i] != 0) { s0 = (int)i; break; }

    std::unordered_set<i64> start_set(p.starts.begin(), p.starts.end());
    std::vector<i64> rem;
    for (i64 t : p.targets) if (!start_set.count(t)) rem.push_back(t);
    if (rem.empty()) return {};

    std::vector<Op> prog;
    std::unordered_map<i64, int> odd_reg;
    // r0 = 1, r1 = 2, r2 = 3, r3 = 5, ..., r_{n_odds} = 2*n_odds - 1
    prog.push_back({'/', s0, s0, 0}); odd_reg[1] = 0;
    prog.push_back({'+', 0, 0, 1}); // reg 1 = 2
    int r_two = 1;
    int prev = 0;
    for (int k = 1; k < n_odds; ++k) {
        int val = 2 * k + 1;
        prog.push_back({'+', prev, r_two, k + 1});
        odd_reg[val] = k + 1;
        prev = k + 1;
    }
    // Also precompute powers of 2: 4, 8, 16, 32, 64, 128, 256 (for fast multi-bit shifts via 1 multiply!)
    int shift_start = n_odds + 1;
    int max_shift = std::min(12, nreg - shift_start - 4);
    std::vector<int> pow2_reg(max_shift + 1, -1);
    pow2_reg[1] = r_two;
    for (int s = 2; s <= max_shift; ++s) {
        if ((1LL << s) > p.vlim) { max_shift = s - 1; break; }
        int r = shift_start + (s - 2);
        prog.push_back({'+', pow2_reg[s - 1], pow2_reg[s - 1], r});
        pow2_reg[s] = r;
    }

    int scratch = nreg - 1;
    int cache_start = shift_start + std::max(0, max_shift - 1);
    int cache_end = scratch;
    std::vector<std::pair<i64, int>> cache;
    int next_slot = cache_start;

    auto emit_wnaf = [&](i64 val, int dst, std::vector<Op>& out) -> bool {
        if (val == 0) { out.push_back({'-', 0, 0, dst}); return true; }
        bool neg = val < 0;
        i64 x = std::llabs(val);
        // Compute w-NAF sequence (digit, shift_after)
        std::vector<std::pair<int, int>> terms; // (signed odd digit, zeros after it)
        int mod = 1 << w, half = 1 << (w - 1);
        int z = 0;
        while (x > 0) {
            if (x & 1) {
                int d = (int)(x & (mod - 1));
                if (d >= half) d -= mod;
                x -= d;
                terms.push_back({neg ? -d : d, z});
                z = 0;
            }
            x >>= 1;
            z++;
        }
        // Reverse: MSB first
        std::reverse(terms.begin(), terms.end());
        // Emit MSB digit
        auto [d0, _] = terms[0];
        i128 acc = d0;
        bool init_done = false;
        if (d0 > 0 && odd_reg.count(d0)) {
            if (terms.size() == 1 && z == 0) {
                out.push_back({'*', odd_reg[d0], 0, dst});
                return true;
            }
            // Start by shifting odd_reg[d0] directly!
            int sh0 = (terms.size() > 1) ? (terms[0].second + 1) : z;
            if (sh0 == 1) {
                out.push_back({'+', odd_reg[d0], odd_reg[d0], dst});
                acc *= 2;
                init_done = true;
                // Remaining shift is 0 for terms[0]
            } else if (sh0 <= max_shift && pow2_reg[sh0] >= 0) {
                out.push_back({'*', odd_reg[d0], pow2_reg[sh0], dst});
                acc <<= sh0;
                init_done = true;
            } else {
                out.push_back({'*', odd_reg[d0], 0, dst});
                init_done = true;
                // shift manually
                int rem_sh = sh0;
                while (rem_sh > 0) {
                    int step = std::min(rem_sh, max_shift);
                    if (step == 1) out.push_back({'+', dst, dst, dst});
                    else out.push_back({'*', dst, pow2_reg[step], dst});
                    acc <<= step;
                    if (acc > p.vlim || acc < -p.vlim) return false;
                    rem_sh -= step;
                }
            }
        } else {
            int rd = odd_reg.at(std::abs(d0));
            out.push_back({'-', 0, 0, dst});
            out.push_back({d0 > 0 ? '+' : '-', dst, rd, dst});
            int sh0 = (terms.size() > 1) ? (terms[0].second + 1) : z;
            int rem_sh = sh0;
            while (rem_sh > 0) {
                int step = std::min(rem_sh, max_shift);
                if (step == 1) out.push_back({'+', dst, dst, dst});
                else out.push_back({'*', dst, pow2_reg[step], dst});
                acc <<= step;
                if (acc > p.vlim || acc < -p.vlim) return false;
                rem_sh -= step;
            }
        }
        if (acc > p.vlim || acc < -p.vlim) return false;

        for (size_t i = 1; i < terms.size(); ++i) {
            int di = terms[i].first;
            int rd = odd_reg.at(std::abs(di));
            out.push_back({di > 0 ? '+' : '-', dst, rd, dst});
            acc += di;
            if (acc > p.vlim || acc < -p.vlim) return false;
            int shi = (i + 1 < terms.size()) ? (terms[i].second + 1) : z;
            while (shi > 0) {
                int step = std::min(shi, max_shift);
                if (step == 1) out.push_back({'+', dst, dst, dst});
                else out.push_back({'*', dst, pow2_reg[step], dst});
                acc <<= step;
                if (acc > p.vlim || acc < -p.vlim) return false;
                shi -= step;
            }
        }
        return (i64)acc == val;
    };

    std::sort(rem.begin(), rem.end());
    for (i64 t : rem) {
        if (odd_reg.count(t)) continue;
        int dst = (cache_start < cache_end) ? next_slot : scratch;
        std::vector<Op> best;
        bool ok = emit_wnaf(t, dst, best);
        // Check difference & exact multiple against cached targets
        for (const auto& [pv, pr] : cache) {
            i128 diff128 = (i128)t - (i128)pv;
            if (diff128 >= -(i128)p.vlim && diff128 <= (i128)p.vlim) {
                i64 diff = (i64)diff128;
                if (diff == 0) { best.clear(); ok = true; break; }
                if (odd_reg.count(std::llabs(diff))) {
                    std::vector<Op> c = {{diff > 0 ? '+' : '-', pr, odd_reg[std::llabs(diff)], dst}};
                    if (!ok || c.size() < best.size()) { best = std::move(c); ok = true; }
                } else if (scratch != dst && scratch != pr) {
                    std::vector<Op> c;
                    if (emit_wnaf(std::llabs(diff), scratch, c)) {
                        c.push_back({diff > 0 ? '+' : '-', pr, scratch, dst});
                        if (!ok || c.size() < best.size()) { best = std::move(c); ok = true; }
                    }
                }
            }
            if (pv != 0 && (t % pv) == 0) {
                i64 q = t / pv;
                if (odd_reg.count(q)) {
                    std::vector<Op> c = {{'*', pr, odd_reg[q], dst}};
                    if (!ok || c.size() < best.size()) { best = std::move(c); ok = true; }
                } else if (scratch != dst && scratch != pr && std::llabs(q) <= p.vlim) {
                    std::vector<Op> c;
                    if (emit_wnaf(q, scratch, c)) {
                        c.push_back({'*', pr, scratch, dst});
                        if (!ok || c.size() < best.size()) { best = std::move(c); ok = true; }
                    }
                }
            }
        }
        if (!ok) return {};
        prog.insert(prog.end(), best.begin(), best.end());
        if (cache_start < cache_end && !best.empty()) {
            bool upd = false;
            for (auto& kv : cache) if (kv.second == dst) { kv.first = t; upd = true; break; }
            if (!upd) cache.push_back({t, dst});
            next_slot = cache_start + ((next_slot - cache_start + 1) % (cache_end - cache_start));
        }
    }
    return prog;
}

// Strategy 3: Safe Exact-Greedy / Binary-Chain Solver for tiny/tight-vlim puzzles
static std::vector<Op> solve_small_greedy(const Puzzle& p) {
    std::vector<Op> prog;
    std::vector<i64> reg(p.nreg, 0);
    std::unordered_map<i64, int> val_reg;
    for (size_t i = 0; i < p.starts.size(); ++i) {
        reg[i] = p.starts[i];
        val_reg[reg[i]] = (int)i;
    }
    int next_r = (int)p.starts.size();
    std::unordered_set<i64> need(p.targets.begin(), p.targets.end());
    for (i64 s : p.starts) need.erase(s);
    if (need.empty()) return prog;

    // Ensure 1 exists if needed
    if (!val_reg.count(1) && next_r < p.nreg) {
        int s0 = 0;
        for (size_t i = 0; i < p.starts.size(); ++i) if (p.starts[i] != 0) { s0 = (int)i; break; }
        prog.push_back({'/', s0, s0, next_r});
        reg[next_r] = 1; val_reg[1] = next_r++; need.erase(1);
    }

    // Repeatedly pick any 1-op target from current registers, else build closest step toward smallest remaining target
    int guard = 0;
    while (!need.empty() && guard++ < 500) {
        bool found = false;
        // 1-op exact hit on any needed target
        std::vector<std::pair<i64, int>> cur(val_reg.begin(), val_reg.end());
        for (size_t i = 0; i < cur.size() && !found; ++i) {
            for (size_t j = 0; j < cur.size() && !found; ++j) {
                i64 a = cur[i].first, b = cur[j].first;
                int ra = cur[i].second, rb = cur[j].second;
                i128 cands[4] = {(i128)a + b, (i128)a - b, (i128)a * b, (b != 0 && a % b == 0) ? (i128)(a / b) : (i128)p.vlim + 9};
                char ops[4] = {'+', '-', '*', '/'};
                for (int k = 0; k < 4; ++k) {
                    if (cands[k] >= -(i128)p.vlim && cands[k] <= (i128)p.vlim && need.count((i64)cands[k])) {
                        int dst = (next_r < p.nreg) ? next_r++ : (p.nreg - 1);
                        prog.push_back({ops[k], ra, rb, dst});
                        reg[dst] = (i64)cands[k];
                        val_reg[reg[dst]] = dst;
                        need.erase(reg[dst]);
                        found = true;
                        break;
                    }
                }
            }
        }
        if (found) continue;
        // Otherwise synthesize smallest remaining target via doubling+1 in scratch
        i64 tgt = *std::min_element(need.begin(), need.end());
        int dst = (next_r < p.nreg) ? next_r++ : (p.nreg - 1);
        int r1 = val_reg.at(1);
        // Binary MSB-first
        i64 x = std::llabs(tgt);
        int top = 63 - __builtin_clzll((unsigned long long)x);
        prog.push_back({'*', r1, r1, dst});
        for (int b = top - 1; b >= 0; --b) {
            prog.push_back({'+', dst, dst, dst});
            if ((x >> b) & 1) prog.push_back({'+', dst, r1, dst});
        }
        if (tgt < 0) {
            int z = p.nreg - 1;
            prog.push_back({'-', r1, r1, z});
            prog.push_back({'-', z, dst, dst});
        }
        reg[dst] = tgt;
        val_reg[tgt] = dst;
        need.erase(tgt);
    }
    return prog;
}

int main(int argc, char** argv) {
    std::string puz_path = argc > 1 ? argv[1] : "puzzles.csv";
    std::string out_path = argc > 2 ? argv[2] : "submission.csv";
    auto puzzles = load_puzzles(puz_path);
    std::ofstream out(out_path);
    out << "id,program\n";

    long long total_steps = 0;
    int verified = 0;
    for (const auto& p : puzzles) {
        std::vector<Op> best;
        auto try_cand = [&](std::vector<Op>&& c) {
            if (c.empty() && !p.targets.empty()) {
                std::string err;
                if (!verify_program(p, c, err)) return;
            }
            std::string err;
            if (verify_program(p, c, err)) {
                if (best.empty() || c.size() < best.size()) best = std::move(c);
            }
        };
        try_cand(solve_small_greedy(p));
        for (int w : {3, 4, 5, 6, 7}) try_cand(solve_wnaf_window(p, w));
        for (int B : {16, 32, 64}) try_cand(solve_balanced_base(p, B, true));

        std::string err;
        if (!verify_program(p, best, err)) {
            std::cerr << "FAILED puzzle " << p.id << ": " << err << "\n";
            return 1;
        }
        verified++;
        total_steps += (long long)best.size();

        out << p.id << ",\"[";
        for (size_t i = 0; i < best.size(); ++i) {
            if (i) out << ",";
            out << "[\"\"" << best[i].op << "\"\"," << best[i].a << "," << best[i].b << "," << best[i].dst << "]";
        }
        out << "]\"\n";
    }
    std::cout << "Verified " << verified << "/" << puzzles.size()
              << " puzzles | Total instructions = " << total_steps
              << " | Mean = " << (double)total_steps / puzzles.size() << " ops/puzzle\n";
    return 0;
}
