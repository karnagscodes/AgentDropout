"""B3 exploratory analysis (NOT pre-registered; written after B3 was scored on 2026-12-14).

Question: does the --dec node choice track how often a node was skipped on correctly answered
phase-1 questions (what REINFORCE without a baseline rewards), or how much reward its absence gives?
Usage: PYTHONPATH=. python analysis/dec_mechanism.py   (reads instrument_logs/dec_llama_*/)
"""
# Exploratory (NOT pre-registered): does the dec choice track "skipped often on correct answers"
# (what REINFORCE without a baseline rewards) or "absence helps" (mean reward when skipped)?
import sys, os, glob, json, collections, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "analysis")
import dec_audit as A
from scipy.stats import spearmanr, binomtest
dirs = sorted([d for d in glob.glob("instrument_logs/dec_llama_[0-9]*") if os.path.isdir(d)], key=lambda d: int(d.rsplit("_", 1)[1]))
hits = collections.Counter(); n = 0; rhos = collections.defaultdict(list); tiep = collections.defaultdict(list)
for d in dirs:
    R = A.load_run(d); miss1 = A.missing_per_round(R["ph1"], R["nodes"])
    q_order = A.ORDER[0:20 * len(R["p1"])]
    util = dict(zip(q_order, [u for x in R["p1"] for u in x["utilities"]]))
    sc = A.dec_scores(R["p1"][-1])
    for r in (0, 1):
        c = np.zeros(5); k = np.zeros(5); f = np.zeros(5)
        for (q, rr), v in miss1.items():
            if rr == r and len(v) == 1:
                c[v[0]] += 1; k[v[0]] += util[q]; f[v[0]] += 1 - util[q]
        mr = k / np.maximum(c, 1); s = np.array(sc[r]["scores"]); pick = sc[r]["pick"]
        def top(x, name=None):
            m = np.flatnonzero(x == x.max())
            if name: tiep[name].append(len(m) / 5)   # chance of matching a uniform pick, ties included
            return pick in m
        hits["most skips on correct (k)"] += top(k, "most skips on correct (k)"); hits["most skips (c)"] += top(c)
        hits["highest reward when skipped (mean)"] += top(mr); hits["fewest skips on wrong"] += top(-f)
        n += 1
        rhos["score vs k"].append(spearmanr(s, k)[0]); rhos["score vs c"].append(spearmanr(s, c)[0])
        rhos["score vs mean reward when skipped"].append(spearmanr(s, mr)[0])
        print(f"{os.path.basename(d):12s} r{r} dropped {pick}  skips c={c.astype(int).tolist()} correct k={k.astype(int).tolist()} "
              f"mean={np.round(mr,2).tolist()}  argmax k={np.flatnonzero(k==k.max()).tolist()}")
print(f"\n{n} run-rounds; chance of matching ~1/5 (ties make it slightly higher)")
def poibin_sf(k, ps):
    dist = np.zeros(len(ps) + 1); dist[0] = 1
    for q in ps: dist = dist * (1 - q) + np.roll(dist, 1) * q
    return dist[k:].sum()
for h, v in hits.items():
    extra = (f"; tie-aware chance {sum(tiep[h]):.1f} expected, P(>= {v}) = {poibin_sf(v, tiep[h]):.3f}" if h in tiep else "")
    print(f"  dropped node = {h:38s}: {v:2d}/{n}  one-sided binomial p vs 1/5 = {binomtest(v, n, 0.2, alternative='greater').pvalue:.2g}{extra}")
for h, v in rhos.items():
    print(f"  mean Spearman {h:34s}: {np.nanmean(v):+.2f}")
