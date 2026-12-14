"""Edge effects measured from logged training runs (exploratory, not pre-registered; 6 Dec 2026).

During training each spatial edge is switched on at random (probability sigmoid(logit)), so the
training runs are themselves a randomized experiment. We regress the per-question reward on the
number of rounds (0-2) each of the 12 learnable spatial edges was on, with run x batch fixed
effects and heteroskedasticity-robust SEs, and report each edge's raw covariance with the reward
(the quantity the REINFORCE update follows). Then we report where the shipped learner ranked the
edge with the largest effect. Run from the repo root:
    PYTHONPATH=. python analysis/edge_effects.py                 # exploratory fit (6 Dec)
    PYTHONPATH=. python analysis/edge_effects.py edgefx_fresh_   # B1 confirmation runs only
"""
import json, sys, glob, os, collections, hashlib
import numpy as np
sys.path.insert(0, ".")
from AgentDropout.tools.reader.readers import JSONLReader
from datasets.gsm8k_dataset import gsm_data_process
qid = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]
order = [qid(r["task"]) for r in gsm_data_process(JSONLReader.parse_file("datasets/gsm8k/train.jsonl"))]
abbr = {"Math Solver": "MS", "Mathematical Analyst": "MA", "Programming Expert": "PE", "Inspector": "IN"}

def load(prefixes):
    X, y, strata, names = [], [], [], None
    for pre in prefixes:
        for d in sorted(glob.glob(f"instrument_logs/{pre}[0-9]*")):
            if not os.path.isdir(d): continue
            # B1: runs launched with TRAIN_OFFSET=n start at training question n (manifest records it)
            man = json.load(open(f"{d}/manifest.json")) if os.path.exists(f"{d}/manifest.json") else {}
            offset = int((man.get("env") or {}).get("TRAIN_OFFSET") or 0)
            calls = [json.loads(l) for l in open(f"{d}/calls.jsonl")]
            role = {c["node_id"]: c["role"] for c in calls if not c["is_decision"]}
            on = collections.Counter((e["question_id"], e["sender_id"], e["receiver_id"])
                 for l in open(f"{d}/edges.jsonl") for e in [json.loads(l)]
                 if e["edge_type"] == "spatial" and e["round"] in (0, 1) and e["receiver_id"] in role)
            for l in open(f"{d}/logits.jsonl"):
                r = json.loads(l)
                if r["phase"] != "phase2": continue
                pot = [(s, t) for s, t in r["potential_spatial_edges"] if s != t]
                names = [f"{abbr[role[s]]}->{abbr[role[t]]}" for s, t in pot]
                for i, u in enumerate(r["utilities"]):
                    q = order[offset + r["batch"] * 10 + i]
                    X.append([on[(q, s, t)] for s, t in pot]); y.append(float(u)); strata.append((d, r["batch"]))
    return np.array(X, float), np.array(y), strata, names

def fit(prefixes, label):
    X, y, S, names = load(prefixes)
    Xd, yd = X.copy(), y.copy()
    groups = collections.defaultdict(list)
    for i, s in enumerate(S): groups[s].append(i)
    for idx in groups.values():
        Xd[idx] -= X[idx].mean(0); yd[idx] -= y[idx].mean()
    keep = Xd.std(0) > 0
    b, *_ = np.linalg.lstsq(Xd[:, keep], yd, rcond=None)
    e = yd - Xd[:, keep] @ b
    XtX_inv = np.linalg.pinv(Xd[:, keep].T @ Xd[:, keep])
    V = XtX_inv @ (Xd[:, keep].T * e**2) @ Xd[:, keep] @ XtX_inv
    se = np.sqrt(np.diag(V))
    cov = [np.cov(X[:, k], y)[0, 1] for k in range(X.shape[1])]
    print(f"\n== {label}: {len(y)} question-runs, {len(groups)} run-batches, mean reward {y.mean():.3f}")
    print(f"{'edge':7s} {'joint effect/round':>18s} {'95% CI':>16s} {'raw cov(on,R)':>14s}")
    j = 0
    for k, n in enumerate(names):
        if not keep[k]: print(f"{n:7s} (no variation)"); continue
        print(f"{n:7s} {b[j]*100:+15.1f} pts [{(b[j]-1.96*se[j])*100:+.1f}, {(b[j]+1.96*se[j])*100:+.1f}] {cov[k]:+14.4f}")
        j += 1

if len(sys.argv) > 1:   # e.g. `edge_effects.py edgefx_fresh_` (B1 confirmation): fit only these prefixes
    fit(sys.argv[1:], "prefixes " + ", ".join(sys.argv[1:]))
    sys.exit(0)

fit(["learner_gsm8k_", "learner_long16_", "learner_long16noreg_", "learner_long64_"], "gpt-4o-mini GSM8K, all logged training")
fit(["learner_gsm8k_"], "gpt-4o-mini GSM8K, shipped runs only")

def learner_rank(prefixes, edge="IN->MS"):
    for pre in prefixes:
        ranks = []
        for d in sorted(glob.glob(f"instrument_logs/{pre}[0-9]*")):
            if not os.path.isdir(d): continue
            role = {}
            for l in open(f"{d}/calls.jsonl"):
                c = json.loads(l)
                if not c["is_decision"]: role[c["node_id"]] = c["role"]
            last = [json.loads(l) for l in open(f"{d}/logits.jsonl")]
            last = [r for r in last if r["phase"].startswith("phase2")][-1]
            items = sorted(((lg, f"{abbr[role[s]]}->{abbr[role[t]]}")
                            for lg, (s, t) in zip(last["spatial_logits"], last["potential_spatial_edges"]) if s != t),
                           reverse=True)
            ranks.append([n for _, n in items].index(edge) + 1)
        print(f"{pre:24s} final rank of {edge} (1 = top of 12): {ranks}  mean {np.mean(ranks):.1f}")

print()
learner_rank(["learner_gsm8k_", "learner_long16_", "learner_long16noreg_", "learner_long64_"])
