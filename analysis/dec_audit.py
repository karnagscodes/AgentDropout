"""B3 (notes/24, pre-registered in notes/10): audit of the README configuration with agent dropout (--dec).

Reads only logs the released code path already writes (LOGIT_DUMP=1 + instrumentation); no code changes.
  * Dropped node per round: the node whose row and column are zero in the first phase-2 spatial mask
    (update_masks_dec zeroes them before phase 2); cross-checked against calls.jsonl, where the dropped
    node makes no call in that round of any phase-2 question.
  * Phase-1 skip per question and round: the agent node with no call in that round (a skipped node's
    output is set to 'None.' without calling the LLM). Phase 1 and phase 2 reuse training questions
    0-39, so each question's calls are split at its first decision call.
  * update_masks_dec is recomputed from the last phase-1 row (spatial_logits_1): score of node j =
    (row j + column j logit sums) / (fixed-mask count), lowest score dropped, ties to the lowest index.
Run from the repo root:
    PYTHONPATH=. python analysis/dec_audit.py dec_llama_      # B3 runs
    PYTHONPATH=. python analysis/dec_audit.py dec_smoke_      # smoke run
"""
import json, sys, glob, os, collections, itertools
import hashlib
import numpy as np
from scipy.stats import spearmanr, binom
sys.path.insert(0, ".")
from AgentDropout.tools.reader.readers import JSONLReader
from datasets.gsm8k_dataset import gsm_data_process
_qid = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]
ORDER = [_qid(r["task"]) for r in gsm_data_process(JSONLReader.parse_file("datasets/gsm8k/train.jsonl"))]

N = 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABBR = {"Math Solver": "MS", "Mathematical Analyst": "MA", "Programming Expert": "PE", "Inspector": "IN"}


def load_run(d):
    rows = [json.loads(l) for l in open(f"{d}/logits.jsonl")]
    calls = [json.loads(l) for l in open(f"{d}/calls.jsonl")]
    p1 = [r for r in rows if r["phase"] == "phase1"]
    p2 = [r for r in rows if r["phase"] == "phase2"]
    pse = p2[0]["potential_spatial_edges"]
    nodes = [pse[k * N][0] for k in range(N)]                 # node order = list(graph.nodes)
    role = {c["node_id"]: c["role"] for c in calls if not c["is_decision"]}
    roles = [role.get(n, "?") for n in nodes]
    # split each question's calls at its first decision call
    by_q = collections.defaultdict(list)
    for c in calls:
        by_q[c["question_id"]].append(c)
    ph1, ph2 = [], []
    for q, cs in by_q.items():
        cut = next((i for i, c in enumerate(cs) if c["is_decision"]), len(cs) - 1)
        ph1 += cs[:cut + 1]; ph2 += cs[cut + 1:]
    return dict(d=d, rows=rows, p1=p1, p2=p2, nodes=nodes, roles=roles, ph1=ph1, ph2=ph2)


def missing_per_round(calls, nodes):
    """{(question, round): [positions with no call]} for agent nodes."""
    called = collections.defaultdict(set)
    qs = set()
    for c in calls:
        qs.add(c["question_id"])
        if not c["is_decision"]:
            called[(c["question_id"], c["round"])].add(c["node_id"])
    return {(q, r): [j for j, n in enumerate(nodes) if n not in called[(q, r)]] for q in qs for r in (0, 1)}


def dec_scores(p1_last):
    """Recompute update_masks_dec from the final phase-1 logits (fixed spatial mask: all ones, no diagonal)."""
    out = []
    for lg in p1_last["spatial_logits_1"]:
        M = np.array(lg, float).reshape(N, N)
        count = 2 * (N - 1)
        s = [(M[j, :].sum() + M[:, j].sum()) / count for j in range(N)]
        pick, best = -1, 100.0
        for j in range(N):                                     # strict '<': ties go to the lowest index
            if s[j] < best:
                best, pick = s[j], j
        srt = sorted(s)
        out.append(dict(scores=s, pick=pick, margin=srt[1] - srt[0]))
    return out


def dropped_from_mask(mk):
    return [j for j in range(N) if not any(mk[j * N + k] or mk[k * N + j] for k in range(N))]


def audit(prefix):
    dirs = sorted(d for d in glob.glob(f"{ROOT}/instrument_logs/{prefix}[0-9]*")
                  if os.path.isdir(d) and os.path.exists(f"{d}/.done"))
    if not dirs:
        print(f"no completed runs for {prefix}"); return
    runs = [load_run(d) for d in dirs]
    print(f"== {prefix}: {len(runs)} completed run(s)")
    drops = {0: [], 1: []}
    skip_tot = collections.Counter(); skip_b0 = collections.Counter()
    rew_by_skip = collections.defaultdict(list)
    for R in runs:
        name = os.path.basename(R["d"])
        print(f"\n--- {name}: positions -> roles {[f'{j}:{ABBR.get(r, r)}' for j, r in enumerate(R['roles'])]}")
        print(f"    calls: phase 1 {len(R['ph1'])}, phase 2 {len(R['ph2'])}; logits rows: phase1 {len(R['p1'])}, phase2 {len(R['p2'])}")
        # phase-1 skips, joined with rewards (utilities are in dataloader order: question index b*20+i)
        miss1 = missing_per_round(R["ph1"], R["nodes"])
        bad = {k: v for k, v in miss1.items() if len(v) != 1}
        print(f"    phase-1 (question, round) slots: {len(miss1)}; exactly one node skipped in {len(miss1) - len(bad)}")
        off = int((json.load(open(f"{R['d']}/manifest.json")).get("env") or {}).get("TRAIN_OFFSET") or 0)
        q_order = ORDER[off:off + 20 * len(R["p1"])]                 # phase 1: batch b, item i -> question b*20+i
        seen = {c["question_id"] for c in R["ph1"]}
        print(f"    phase-1 questions = training {off}-{off + len(q_order) - 1}: {seen == set(q_order)}")
        cnt = collections.Counter(v[0] for v in miss1.values() if len(v) == 1)
        print(f"    phase-1 skips by position: {[cnt[j] for j in range(N)]}")
        skip_tot.update(cnt)
        b0 = collections.Counter(v[0] for (q, r), v in miss1.items() if len(v) == 1 and q in set(q_order[:20]))
        print(f"    phase-1 batch-0 skips by position (logits 0, sampled uniformly): {[b0[j] for j in range(N)]}")
        skip_b0.update(b0)
        # dec decision from the last phase-1 row
        sc = dec_scores(R["p1"][-1])
        first_mask = R["p2"][0]["spatial_masks"]
        miss2 = missing_per_round(R["ph2"], R["nodes"])
        for r in (0, 1):
            m = dropped_from_mask(first_mask[r])
            c2 = collections.Counter(tuple(v) for (q, rr), v in miss2.items() if rr == r)
            print(f"    round {r}: scores {[round(x, 4) for x in sc[r]['scores']]} -> recomputed pick {sc[r]['pick']} "
                  f"(margin {sc[r]['margin']:.4f}{', TIE' if sc[r]['margin'] < 1e-9 else ''}); mask-dropped {m}; "
                  f"phase-2 no-call pattern {dict(c2)}")
            ok = (m == [sc[r]["pick"]]) and set(c2) == {(sc[r]["pick"],)}
            print(f"             consistent (recomputed = mask = calls): {ok}  -> dropped {R['roles'][m[0]] if len(m) == 1 else m}")
            drops[r].append(m[0] if len(m) == 1 else None)
        # phase-1 reward by skipped role (descriptive)
        util = [u for x in R["p1"] for u in x["utilities"]]
        qs_util = dict(zip(q_order, util)) if len(q_order) == len(util) else {}
        for (q, r), v in miss1.items():
            if len(v) == 1 and q in qs_util:
                rew_by_skip[ABBR.get(R["roles"][v[0]], "?") + f"@{v[0]}"].append(qs_util[q])
    # ---------------------------------------------------------------- across runs
    roles0 = runs[0]["roles"]
    print(f"\n== across runs ({len(runs)}): role positions identical in every run: {all(R['roles'] == roles0 for R in runs)}")
    for r in (0, 1):
        c = collections.Counter(drops[r])
        pe = [j for j, x in enumerate(roles0) if x == "Programming Expert"]
        k_pe = sum(c[j] for j in pe); n = len(runs)
        p_pe = binom.sf(k_pe - 1, n, len(pe) / N)
        # Monte-Carlo exact test of uniform drops over the 5 positions (chi-square statistic)
        obs = np.array([c[j] for j in range(N)]); exp = n / N
        stat = ((obs - exp) ** 2 / exp).sum()
        sims = np.random.default_rng(0).multinomial(n, [1 / N] * N, 100000)
        p_unif = (((sims - exp) ** 2 / exp).sum(1) >= stat - 1e-12).mean()
        agree = [a == b for a, b in itertools.combinations(drops[r], 2)]
        print(f"  round {r}: dropped position counts {obs.tolist()} (roles {[ABBR.get(x, x) for x in roles0]}); "
              f"PE dropped {k_pe} of {n} (P(>= {k_pe}) under 1/5 = {p_pe:.3f}); uniform test p = {p_unif:.3f}; "
              f"pairs dropping the same position {sum(agree)} of {len(agree)} (chance 1/5)")
    print(f"  phase-1 skips pooled over runs by position: {[skip_tot[j] for j in range(N)]}; batch 0 only: {[skip_b0[j] for j in range(N)]}")
    print("  phase-1 mean reward when each node was skipped (descriptive; both rounds):")
    for k in sorted(rew_by_skip):
        v = rew_by_skip[k]; print(f"    {k:6s} n={len(v):4d}  mean reward {np.mean(v):.3f}")
    # ---------------------------------------------------------------- phase-2 edge agreement
    if len(runs) >= 2:
        fin = []
        for R in runs:
            last = R["p2"][-1]["spatial_logits"]
            fin.append([np.array(x, float) for x in last])
        print(f"  phase-2 max |logit| per run: {[round(float(max(np.abs(x).max() for x in f)), 3) for f in fin]}")

        def common(a, b, r):
            keep = [j for j in range(N) if j != drops[r][a] and j != drops[r][b]]
            return [j * N + k for j in keep for k in keep if j != k]

        def mean_rho(vecs):
            vals = []
            for a, b in itertools.combinations(range(len(vecs)), 2):
                for r in (0, 1):
                    idx = common(a, b, r)
                    if len(idx) >= 3:
                        x, y = vecs[a][r][idx], vecs[b][r][idx]
                        if np.std(x) > 0 and np.std(y) > 0:
                            vals.append(spearmanr(x, y)[0])
            return np.mean(vals) if vals else float("nan"), len(vals)
        rho, npairs = mean_rho(fin)
        rng = np.random.default_rng(0)

        def perm_run(f, i):
            out = []
            for r in (0, 1):
                v = f[r].copy(); keep = [j for j in range(N) if j != drops[r][i]]
                idx = [j * N + k for j in keep for k in keep if j != k]
                v[idx] = rng.permutation(v[idx]); out.append(v)
            return out
        null = np.array([mean_rho([perm_run(f, i) for i, f in enumerate(fin)])[0] for _ in range(2000)])
        boot = []
        for _ in range(2000):
            ix = rng.choice(len(fin), len(fin), replace=True)
            vals = []
            for a, b in itertools.combinations(range(len(ix)), 2):
                if ix[a] == ix[b]: continue
                for r in (0, 1):
                    idx = common(ix[a], ix[b], r)
                    x, y = fin[ix[a]][r][idx], fin[ix[b]][r][idx]
                    if len(idx) >= 3 and np.std(x) > 0 and np.std(y) > 0:
                        vals.append(spearmanr(x, y)[0])
            if vals: boot.append(np.mean(vals))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  phase-2 edge agreement (final logits, edges among nodes kept in both runs, per round): "
              f"mean rho {rho:+.3f} over {npairs} run-pair-rounds; permutation p = {(null >= rho).mean():.3f}; "
              f"95% bootstrap CI over runs [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["dec_llama_"]:
        audit(p)
