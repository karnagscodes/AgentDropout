#!/usr/bin/env python3
"""Paper figures, built from instrument_logs/ with the same statistics as learner_audit.py.

    /opt/miniconda3/envs/agentprune/bin/python analysis/make_figures.py

Writes paper/figures/rho_by_condition.pdf and paper/figures/agents_wrong.pdf, and prints
the numbers each figure plots so they can be checked against notes/10.
  Figure 1: mean pairwise Spearman rho of final edge rankings per condition, bootstrap 95% CI
            over runs, and the 95% permutation-null interval (top); rank of the rewarded edge
            in each positive-control run (bottom).
  Figure 2: agents wrong per GSM8K question, observed vs expected under independence, pooled
            over the three gpt-4o-mini multi-agent runs (FIXED_EXTRACT reading, as in notes/10).
"""
import glob, itertools, json, os, sys
os.environ.setdefault("FIXED_EXTRACT", "1")          # must precede the mechanism import
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import mechanism_replicates as mech                    # last_answer, gold_map (no side effects)

OUT = os.path.join(ROOT, "paper", "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"                   # categorical slots 1-2 (dataviz palette)
INK, MUTED, BAND = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

# ---------------------------------------------------------------- learner-run helpers
def completed(t): return os.path.exists(os.path.join(ROOT, "instrument_logs", t, ".done"))
def load(t):
    p = os.path.join(ROOT, "instrument_logs", t, "logits.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def final_logits(rows):
    sel = [r for r in rows if r.get("phase") == "phase2"] or rows
    v = sel[-1]["spatial_logits"]; return np.array(v[0] if v and isinstance(v[0], list) else v, float)
def learnable(n):
    N = int(round(n ** 0.5)); return np.array([k // N != k % N for k in range(n)])
def tags(prefix, exclude=()):
    ts = sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/instrument_logs/{prefix}*"))
    return [t for t in ts if completed(t) and load(t) and not any(t.startswith(x) for x in exclude)]

def agreement(prefix, exclude=()):
    """Mean pairwise rho, bootstrap CI over runs, permutation-null 95% interval (seeded as in learner_audit.py)."""
    vs = [final_logits(load(t)) for t in tags(prefix, exclude)]
    m = learnable(len(vs[0])); vs = [v[m] for v in vs]
    mp = lambda V: np.mean([spearmanr(a, b)[0] for a, b in itertools.combinations(V, 2)])
    obs = mp(vs); rng = np.random.default_rng(0)
    null = np.array([mp([rng.permutation(v) for v in vs]) for _ in range(5000)])
    boot = []
    for _ in range(2000):
        idx = rng.choice(len(vs), len(vs), replace=True)
        pr = [(a, b) for a, b in itertools.combinations(range(len(vs)), 2) if idx[a] != idx[b]]
        if pr: boot.append(np.mean([spearmanr(vs[idx[a]], vs[idx[b]])[0] for a, b in pr]))
    return dict(n=len(vs), rho=obs, ci=np.percentile(boot, [2.5, 97.5]),
                null=np.percentile(null, [2.5, 97.5]), p=(null >= obs).mean())

NANO = "learner_gpt-4.1-nano-2025-04-14_"
LLAMA = "learner_Meta-Llama-3-8B-Instruct_"
CONDITIONS = [  # label, prefix, exclude
    ("Shipped, GSM8K", "learner_gsm8k_", ()),
    ("Shipped, AQuA", "learner_aqua_", ("learner_aqua_regonly",)),
    ("16 steps, GSM8K", "learner_long16_", ("learner_long16noreg",)),
    ("gpt-4.1-nano, GSM8K", NANO, (NANO + "regonly", NANO + "control")),
    ("Llama-3-8B, GSM8K", LLAMA, (LLAMA + "regonly", LLAMA + "control")),
    ("No regularizer, 16 steps", "learner_long16noreg_", ()),
]

def control_ranks():
    out = []
    for t in tags("learner_control_edge") + tags(NANO + "control_edge") + tags(LLAMA + "control_edge"):
        r = load(t); F = final_logits(r); m = learnable(len(F)); k = int(r[-1]["synthetic_reward_edge"])
        order = [i for i in np.argsort(-F) if m[i]]
        out.append((t, k, order.index(k) + 1, int(m.sum())))
    return out

# ---------------------------------------------------------------- Figure 1
def figure1():
    res = [(lab, agreement(p, ex)) for lab, p, ex in CONDITIONS]
    ctl = control_ranks()
    print("Figure 1 -- cross-run agreement")
    for lab, d in res:
        print(f"  {lab:26s} n={d['n']:2d} rho {d['rho']:+.3f} CI [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}] "
              f"null95 [{d['null'][0]:+.2f},{d['null'][1]:+.2f}] p {d['p']:.2f}")
    for t, k, rank, K in ctl: print(f"  control {t}: edge {k} rank {rank}/{K}")

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.3, 3.3), gridspec_kw=dict(height_ratios=[3.4, 1.4], hspace=0.8))
    y = np.arange(len(res))[::-1]
    for yi, (lab, d) in zip(y, res):
        ax.add_patch(plt.Rectangle((d["null"][0], yi - 0.32), d["null"][1] - d["null"][0], 0.64,
                                   color=BAND, lw=0, zorder=0))
        ax.plot(d["ci"], [yi, yi], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(d["rho"], yi, "o", ms=6, color=BLUE, mec="white", mew=1.2, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_yticks(y, [f"{lab} ({d['n']})" for lab, d in res], color=INK)
    ax.set_xlim(-0.6, 0.8); ax.set_xlabel("Mean pairwise Spearman $\\rho$ between runs")
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) Agreement of learned edge rankings", loc="left", fontsize=8, color=INK)

    ranks = [c[2] for c in ctl]; K = ctl[0][3] if ctl else 12
    from collections import Counter
    for r, c in sorted(Counter(ranks).items()):
        bx.bar(r, c, 0.6, color=ORANGE, zorder=2)
        bx.text(r, c + 0.25, f"{c} run{'s' if c > 1 else ''}", ha="center", fontsize=7, color=INK)
    bx.set_xlim(0.5, K + 0.5); bx.set_ylim(0, max(Counter(ranks).values()) + 2); bx.set_yticks([])
    bx.set_xticks(range(1, K + 1)); bx.spines["left"].set_visible(False)
    bx.set_xlabel(f"Rank of the rewarded edge (of {K})")
    bx.set_title(f"(b) Positive control: rewarded edge ranked 1st in {sum(r == 1 for r in ranks)} of {len(ranks)} runs",
                 loc="left", fontsize=8, color=INK)
    p = os.path.join(OUT, "rho_by_condition.pdf"); fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None}); fig.savefig(p[:-4] + ".png", dpi=200, bbox_inches="tight")
    print(f"  wrote {p}\n")

# ---------------------------------------------------------------- Figure 2
MAS_RUNS = ["gsm8k_full_r2_b", "acc_gsm8k_mas_2", "acc_gsm8k_mas_3"]

def wrong_counts(run, gold):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "instrument_logs", run, "calls.jsonl"))]
    dec = {r["question_id"]: r for r in rows if r.get("is_decision")}
    agents = {}
    for r in rows:
        if not r.get("is_decision"): agents.setdefault(r["question_id"], {})[r["node_id"]] = r["role"]
    nodes = sorted({n for q in agents.values() for n in q}); err = {n: [] for n in nodes}; hist = np.zeros(len(nodes) + 1)
    marker = "the output of other agents is as follows:"
    for qid, d in dec.items():
        if qid not in gold: continue
        body = d["user_prompt"]; body = body[body.rfind(marker) + len(marker):] if marker in body else body
        pos = sorted((body.find(f"\n{n}: "), n) for n in agents[qid] if body.find(f"\n{n}: ") >= 0)
        ans = {n: mech.last_answer(body[p:(pos[i + 1][0] if i + 1 < len(pos) else len(body))]) for i, (p, n) in enumerate(pos)}
        vals = [ans.get(n) for n in nodes]
        if any(v is None for v in vals): continue
        w = [int(v != gold[qid]) for v in vals]; hist[sum(w)] += 1
        for n, e in zip(nodes, w): err[n].append(e)
    q = len(err[nodes[0]]); p = [np.mean(err[n]) for n in nodes]; exp = np.zeros(len(nodes) + 1)
    for combo in itertools.product([0, 1], repeat=len(nodes)):
        exp[sum(combo)] += np.prod([pi if e else 1 - pi for e, pi in zip(combo, p)]) * q
    return hist, exp

def figure2():
    gold = mech.gold_map(); obs = exp = 0
    print("Figure 2 -- agents wrong per question (observed vs independent)")
    for run in MAS_RUNS:
        h, e = wrong_counts(run, gold); obs = obs + h; exp = exp + e
        print(f"  {run}: observed {h.astype(int).tolist()}  expected {np.round(e, 2).tolist()}")
    print(f"  pooled: observed {obs.astype(int).tolist()}  expected {np.round(exp, 3).tolist()}")
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    k = np.arange(len(obs)); w = 0.38
    floor = 0.003
    ax.bar(k - w / 2 - 0.01, np.maximum(obs, floor), w, color=BLUE, label="Observed", zorder=2)
    ax.bar(k + w / 2 + 0.01, np.maximum(exp, floor), w, color=ORANGE, label="Expected if independent", zorder=2)
    ax.set_yscale("log"); ax.set_ylim(floor, 600)
    ax.set_xticks(k, [str(i) for i in k]); ax.set_xlabel(f"Agents wrong on a question (of {len(obs) - 1})")
    ax.set_ylabel("Questions (log scale)")
    ax.grid(axis="y", color=BAND, lw=0.5, zorder=0)
    for i in [len(obs) - 1]:
        ax.text(i - w / 2 - 0.01, obs[i] * 1.4, f"{int(obs[i])}", ha="center", fontsize=7, color=INK)
        ax.text(i + w / 2 + 0.01, max(exp[i], floor) * 1.4, f"{exp[i]:.3f}", ha="center", fontsize=7, color=INK)
    ax.text(2 - w / 2 - 0.01, floor * 1.4, "0", ha="center", fontsize=7, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    p = os.path.join(OUT, "agents_wrong.pdf"); fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None}); fig.savefig(p[:-4] + ".png", dpi=200, bbox_inches="tight")
    print(f"  wrote {p}")

if __name__ == "__main__":
    figure1(); figure2()
