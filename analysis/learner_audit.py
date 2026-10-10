#!/usr/bin/env python3
"""Analyse the learner-audit runs produced by experiments/learner_audit.sh.

    python analysis/learner_audit.py

Reads instrument_logs/learner_*/logits.jsonl and reports, per experiment:
  1. GSM8K x5   -- cross-run Spearman correlation of final logit rankings, and
                   Jaccard overlap of pruned-edge sets against the chance rate.
  2. HumanEval  -- per-step mean reward; is it ~constant?
  3. Control    -- did the rewarded edge's logit climb while the others stayed?
Edges that were never sampleable (self-loops; edges into node 0 under the spatial
cycle check) are excluded from the correlation, since they cannot move and would
produce spurious agreement.
"""
import glob, json, os, itertools, math
import numpy as np
from scipy.stats import spearmanr, hypergeom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def completed(tag):
    """Only runs that exited cleanly (.done written by the driver) are analysed, so a
    run still in progress can never contribute a half-trained final state."""
    return os.path.exists(os.path.join(ROOT, "instrument_logs", tag, ".done"))

def load(tag):
    p = os.path.join(ROOT, "instrument_logs", tag, "logits.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def final_state(rows, key="spatial_logits"):
    """Final tensor as a flat numpy array. Masks are read from the last 'phase2_postprune'
    row (the dump fires before update_masks within an iteration, so plain phase2 rows
    hold pre-prune masks); logits from the last phase2 row."""
    want = "phase2_postprune" if key.endswith("_masks") else "phase2"
    sel = [r for r in rows if r.get("phase") == want] or [r for r in rows if r.get("phase") == "phase2"] or rows
    v = sel[-1][key]
    return np.array(v[0] if (v and isinstance(v[0], list)) else v, float)

def sampleable_mask(rows):
    """Edges that can receive a reward gradient: every edge except self-loops.

    Protocol (paper Sec. III-E): self-loops are rejected by the cycle check before
    sampling, so they never receive REINFORCE gradient and are excluded. An earlier
    version used "edges whose logit ever moved", which kept all 16 because the live
    regularizer moves self-loops too -- and those 4 deterministic edges inflated every
    cross-run correlation (mean rho +0.607 on 16 edges vs +0.120 on the 12 sampleable).
    """
    n = len(final_state(rows))
    N = int(round(n ** 0.5))
    return np.array([k // N != k % N for k in range(n)])

# ------------------------------------------------- 1. cross-run reproducibility
def cross_run(prefix, label, exclude=()):
    """Do independent trainings agree on which edges matter? One block per run group."""
    tags = sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/instrument_logs/{prefix}*"))
    tags = [t for t in tags if completed(t) and not any(t.startswith(x) for x in exclude)]
    rs = {t: load(t) for t in tags}; rs = {t: r for t, r in rs.items() if r}
    if len(rs) < 2:
        return {}
    print(f"=== 1. {label}: {len(rs)} independent trainings ===")
    Lx = {t: final_state(r) for t, r in rs.items()}
    Mx = {t: final_state(r, "spatial_masks") for t, r in rs.items()}
    mv = sampleable_mask(next(iter(rs.values()))); n_edges = len(next(iter(Lx.values())))
    steps = {t: sum(1 for x in r if x.get("phase") == "phase2") for t, r in rs.items()}
    print(f"  potential spatial edges: {n_edges}   sampleable (self-loops excluded): {mv.sum()}   optimizer steps/run: {sorted(set(steps.values()))}")
    print(f"  max |logit - init| per run: {[round(float(np.abs(v[mv]).max()), 3) for v in Lx.values()]}")
    rhos = [spearmanr(Lx[a][mv], Lx[b][mv])[0] for a, b in itertools.combinations(Lx, 2)]
    rng = np.random.default_rng(0); vs = [Lx[t][mv] for t in Lx]
    def mp(v): return np.mean([spearmanr(a, b)[0] for a, b in itertools.combinations(v, 2)])
    null = np.array([mp([rng.permutation(v) for v in vs]) for _ in range(5000)])
    boot = []
    for _ in range(2000):
        idx = rng.choice(len(vs), len(vs), replace=True)
        pr = [(a, b) for a, b in itertools.combinations(range(len(vs)), 2) if idx[a] != idx[b]]
        if pr: boot.append(np.mean([spearmanr(vs[idx[a]], vs[idx[b]])[0] for a, b in pr]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  mean pairwise Spearman rho = {np.mean(rhos):+.3f}   range [{min(rhos):+.3f}, {max(rhos):+.3f}]")
    print(f"  permutation null: mean {null.mean():+.3f}, sd {null.std():.3f} -> one-sided p = {(null >= np.mean(rhos)).mean():.3f}")
    print(f"  95% bootstrap CI over runs: [{lo:+.3f}, {hi:+.3f}]")
    pruned = {t: set(np.where((m == 0) & mv)[0]) for t, m in Mx.items()}; K = int(mv.sum())
    sh, ex, ps = [], [], []
    for a, b in itertools.combinations(pruned, 2):
        A, B = pruned[a], pruned[b]; sh.append(len(A & B)); ex.append(len(A) * len(B) / K)
        ps.append(hypergeom.sf(len(A & B) - 1, K, len(A), len(B)))
    print(f"  pruned per run (sampleable): {sorted(set(len(v) for v in pruned.values()))} of {K}; "
          f"mean shared {np.mean(sh):.2f} vs chance {np.mean(ex):.2f}; pairs p<0.05: {sum(p < 0.05 for p in ps)} of {len(ps)} (~{0.05*len(ps):.1f} expected)")
    print()
    return Lx

L = cross_run("learner_gsm8k_", "GSM8K, shipped (4 steps)", exclude=("learner_gsm8k_long",))
runs = L
cross_run("learner_long16_", "GSM8K, 16 steps (TRAIN_BATCHES=16)", exclude=("learner_long16noreg",))
cross_run("learner_long16noreg_", "GSM8K, 16 steps, regularizer OFF (NO_REG=1)")
cross_run("learner_aqua_", "AQuA, shipped (2 steps)", exclude=("learner_aqua_regonly",))

# ------------------------------------------------- 1b. regularizer-only, per dataset
def regonly_block(prefix, label):
    reg = {t: load(t) for t in sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/instrument_logs/{prefix}*"))}
    reg = {t: r for t, r in reg.items() if r and completed(t)}
    if not reg:
        return
    print(f"=== 1b. {label}: what does the regularizer alone do to the usable edges? ===")
    Lr = {t: final_state(r) for t, r in reg.items()}
    mv = sampleable_mask(next(iter(reg.values())))
    for t, v in Lr.items():
        print(f"  {t}: usable-edge spread (max-min) = {v[mv].max()-v[mv].min():.1e} at {v[mv].mean():+.4f} | self-loops {v[~mv].mean():+.4f}")
    print(f"  mean reward in regonly runs: {np.mean([x['mean_reward'] for r in reg.values() for x in r]):.3f} (should be 0.0)")
    if max(v[mv].max() - v[mv].min() for v in Lr.values()) < 1e-4:
        print("  -> constant offset on usable edges: the regularizer cannot create, remove or reorder any")
        print("     ranking among them; all usable-edge differences in shipped runs come from the reward term.")
    else:
        print("  -> the regularizer DISCRIMINATES usable edges here (nuclear norm couples entries once they")
        print("     diverge). Shipped-vs-regonly rank correlation is then meaningful; computing it:")
        shipped = {t: final_state(load(t)) for t in sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/instrument_logs/{prefix.replace('_regonly','')}*"))
                   if completed(t) and "regonly" not in t}
        if len(shipped) >= 2:
            ss = np.mean([spearmanr(shipped[a][mv], shipped[b][mv])[0] for a, b in itertools.combinations(shipped, 2)])
            sr = np.mean([spearmanr(shipped[a][mv], Lr[b][mv])[0] for a in shipped for b in Lr])
            print(f"     shipped vs shipped {ss:+.3f}   shipped vs regonly {sr:+.3f}   (close => reward added nothing)")
    print()

regonly_block("learner_regonly_", "GSM8K")
regonly_block("learner_aqua_regonly_", "AQuA")

# ------------------------------------------------------------ 2. HumanEval
he = {t: load(t) for t in sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/instrument_logs/learner_humaneval_*"))}
he = {t: r for t, r in he.items() if r and completed(t)}
if he:
    print(f"=== 2. HumanEval: training reward under the shipped scorer ===")
    for t, r in he.items():
        mr = [x["mean_reward"] for x in r]
        print(f"  {t}: per-step mean reward = {np.round(mr,3).tolist()}   mean={np.mean(mr):.3f}  var={np.var(mr):.5f}")
    print("  <- prediction: ~0.99 every step, variance ~0. The reward does not measure correctness.")
    print()

# -------------------------------------------------------------- 3. Control
from scipy.stats import binomtest, combine_pvalues
ctl = {os.path.basename(d): None for d in sorted(glob.glob(f"{ROOT}/instrument_logs/learner_control_edge*"))}
ctl = {t: load(t) for t in ctl if completed(t)}
ctl = {t: r for t, r in ctl.items() if r}
if ctl:
    print(f"=== 3. Positive control: reward = 1 iff the target edge was on ({len(ctl)} completed runs) ===")
    R = final_state(load("learner_regonly_1")) if completed("learner_regonly_1") else None
    pvals = []; firsts = 0
    for t, r in ctl.items():
        k = int(r[-1].get("synthetic_reward_edge"))
        F = final_state(r); sm = sampleable_mask(r); K = int(sm.sum()); N = int(round(len(F) ** 0.5))
        order = [i for i in np.argsort(-F) if sm[i]]
        rank = order.index(k) + 1; firsts += (rank == 1)
        nxt = F[order[1]] if order[0] == k else F[order[0]]
        steps = [np.array(x["spatial_logits"])[k] for x in r if x["phase"] == "phase2"]
        rose = all(np.diff([0.0] + steps) > 0)
        line = (f"  {t}: edge {k} ({k//N}->{k%N}) final {F[k]:+.3f}, rank {rank}/{K}, "
                f"margin {F[k]-nxt:+.3f}, rose every step: {rose}")
        if R is not None:
            d = F - R; oth = d[sm & (np.arange(len(d)) != k)]
            line += f" | reward-attributable {d[k]:+.3f} vs others max {oth.max():+.3f}"
        print(line)
        pvals.append(rank / K)          # P(a uniformly random edge ranks this high or higher)
    n = len(pvals)
    print(f"  rewarded edge ranked 1st in {firsts} of {n} runs (chance 1/{K} per run): "
          f"binomial p = {binomtest(firsts, n, 1/K, alternative='greater').pvalue:.2e}")
    if n > 1:
        print(f"  Fisher-combined p over all ranks (uniform-rank null) = {combine_pvalues(pvals, method='fisher')[1]:.2e}")
    print("  <- prediction: the rewarded edge climbs clear of the rest. If it does across runs and across")
    print("     different target edges, the optimizer works and the nulls in (1) are about the signal.")

# ------------------------------------------------ 4. Second backbone (WEAK=<model name>)
# Runs produced by `WEAK=<model> ./experiments/learner_audit.sh weak_all` are tagged
# learner_<model>_{1..5}, learner_<model>_regonly_1, learner_<model>_control_edge1.
W = os.environ.get("WEAK")
if W:
    print(f"#################### second backbone: {W} ####################")
    cross_run(f"learner_{W}_", f"GSM8K, shipped (4 steps), backbone {W}",
              exclude=(f"learner_{W}_regonly", f"learner_{W}_control"))
    regonly_block(f"learner_{W}_regonly_", f"GSM8K, backbone {W}")
    ctl_w = {os.path.basename(d): None for d in sorted(glob.glob(f"{ROOT}/instrument_logs/learner_{W}_control_edge*"))}
    ctl_w = {t: load(t) for t in ctl_w if completed(t)}
    ctl_w = {t: r for t, r in ctl_w.items() if r}
    if ctl_w:
        print(f"=== 3. Positive control on {W} ({len(ctl_w)} completed runs) ===")
        Rw = final_state(load(f"learner_{W}_regonly_1")) if completed(f"learner_{W}_regonly_1") else None
        for t, r in ctl_w.items():
            k = int(r[-1].get("synthetic_reward_edge"))
            F = final_state(r); sm = sampleable_mask(r); K = int(sm.sum()); N = int(round(len(F) ** 0.5))
            order = [i for i in np.argsort(-F) if sm[i]]
            rank = order.index(k) + 1
            nxt = F[order[1]] if order[0] == k else F[order[0]]
            line = f"  {t}: edge {k} ({k//N}->{k%N}) final {F[k]:+.3f}, rank {rank}/{K}, margin {F[k]-nxt:+.3f}"
            if Rw is not None:
                d = F - Rw; oth = d[sm & (np.arange(len(d)) != k)]
                line += f" | reward-attributable {d[k]:+.3f} vs others max {oth.max():+.3f}"
            print(line)
        print("  <- prediction: rank 1 (the optimizer does not depend on the backbone).")
        print()
