#!/usr/bin/env python3
"""GSM8K mechanism numbers per multi-agent run, from the instrumented call log.

    python analysis/mechanism_replicates.py [run_dir ...]
    (default: instrument_logs/gsm8k_full_r2_b and every instrument_logs/acc_gsm8k_*)

For each run: per-agent final-round answers are read from the DECISION NODE'S OWN PROMPT
(authoritative: the Programming Expert's logged response is pre-append, see notes/07 §11),
the decision answer from the decision response, gold from result/gsm8k/*.json joined on
sha1(task)[:12] == question_id. Extraction uses the repository's gsm_get_predict. Reports, per run:
  accuracy; decision == plurality; agents-wrong-per-question vs independence; per-role
  accuracy; Math Solver alone vs decision vs oracle; pairwise phi on errors.
Single-agent runs (DirectAnswer) report accuracy only.
Pre-registered predictions for acc_gsm8k_mas_2/3 are in notes/10 (10 Oct 18:49).
"""
import glob, hashlib, itertools, json, math, os, re, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                       # the repo's local `datasets` package, not HF's
from datasets.gsm8k_dataset import gsm_get_predict   # the SHIPPED extractor (notes/03 defect 8)

def norm(x):
    if x is None: return None
    x = x.replace(",", "").rstrip(".")
    try:
        f = float(x); return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return x

FIXED = bool(os.environ.get("FIXED_EXTRACT"))   # FIXED_EXTRACT=1 -> float-aware reading
MODE_LABEL = "FIXED (float-aware)" if FIXED else "SHIPPED gsm_get_predict"
PHRASE = re.compile(r"[Tt]he (?:final )?(?:answer|result) is[:\s]*\$?\s*(-?[\d,]*\.?\d+)")

def last_answer(text):
    """Default: the SHIPPED extraction (gsm_get_predict): 'The answer is X' / 'the answer is X'
    / boxed / else the LAST integer in the text. Defect 8 (notes/03): a non-integer X such as
    '460.0' fails isdigit() and falls back to the last digit run -> '0'. The Programming
    Expert appends exactly that form ('the answer is 460.0', math_solver.py:73), so under the
    shipped reading ~46/100 of its correct answers read as 0. FIXED_EXTRACT=1 parses the
    number after the phrase as a float first, which is what a human (or the decision LLM)
    reads. Both readings are reported in notes/07 section 10 (corrected 10 Oct)."""
    if not text: return None
    if FIXED:
        m = PHRASE.findall(text)
        if m: return norm(m[-1])
    try: return norm(str(gsm_get_predict(text)))
    except Exception: return None

def gold_map():
    g = {}
    for f in glob.glob(f"{ROOT}/result/gsm8k/*.json"):
        try: data = json.load(open(f))
        except Exception: continue
        for it in data:
            q = it.get("Question", {}); task = q.get("task") if isinstance(q, dict) else None
            if task is None: continue
            g[hashlib.sha1(task.encode("utf-8")).hexdigest()[:12]] = norm(str(it.get("Answer", q.get("answer"))))
    return g

def analyse(run_dir, gold):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "calls.jsonl"))]
    dec = {r["question_id"]: r for r in rows if r.get("is_decision")}
    agents = {}      # qid -> {node_id: role}
    for r in rows:
        if not r.get("is_decision"):
            agents.setdefault(r["question_id"], {})[r["node_id"]] = r["role"]
    tag = os.path.basename(run_dir.rstrip("/"))
    n = len(dec); nodes = sorted({nid for q in agents.values() for nid in q})
    multi = len(nodes) > 1
    print(f"=== {tag}: {n} questions, {len(rows)} calls, {len(nodes)} agent node(s)   [extraction: {MODE_LABEL}] ===")
    if n == 0: return
    missing = [q for q in dec if q not in gold]
    if missing: print(f"  WARNING: {len(missing)} questions have no gold in result/gsm8k/*.json; skipped")
    acc = 0; rows_out = []
    for qid, d in dec.items():
        if qid not in gold: continue
        g = gold[qid]; da = last_answer(d["response"]); acc += (da == g)
        if not multi: continue
        prompt = d["user_prompt"]
        marker = "the output of other agents is as follows:"
        body = prompt[prompt.rfind(marker) + len(marker):] if marker in prompt else prompt
        # split on "\n<node_id>: " for this question's node ids, in order of appearance
        ids = list(agents[qid].keys())
        pos = sorted((body.find(f"\n{nid}: "), nid) for nid in ids if body.find(f"\n{nid}: ") >= 0)
        answers = {}
        for i, (p, nid) in enumerate(pos):
            end = pos[i + 1][0] if i + 1 < len(pos) else len(body)
            answers[nid] = last_answer(body[p:end])
        rows_out.append((qid, g, da, answers))
    print(f"  accuracy (decision answer == gold): {acc}/{n - len(missing)}")
    if not multi or not rows_out: print(); return
    roles = {nid: next(r for q in agents.values() for k, r in q.items() if k == nid) for nid in nodes}
    # plurality
    plur_strict = plur_in = ties = 0; wrong_hist = Counter(); role_right = Counter(); oracle = 0
    err = {nid: [] for nid in nodes}; parsed = 0
    for qid, g, da, answers in rows_out:
        vals = [answers.get(nid) for nid in nodes]
        if any(v is None for v in vals): continue
        parsed += 1
        c = Counter(vals); top = max(c.values()); modal = [v for v, k in c.items() if k == top]
        if len(modal) == 1:
            plur_strict += (da == modal[0])
        else:
            ties += 1
        plur_in += (da in modal)
        wrong = sum(v != g for v in vals); wrong_hist[wrong] += 1
        oracle += (g in vals)
        for nid, v in zip(nodes, vals):
            role_right[nid] += (v == g); err[nid].append(int(v != g))
    print(f"  questions with all {len(nodes)} agent answers parsed from the decision prompt: {parsed}/{len(rows_out)}")
    print(f"  decision == unique plurality: {plur_strict}/{parsed - ties}   (ties among inputs: {ties}; decision within modal set incl. ties: {plur_in}/{parsed})")
    print(f"  oracle (gold held by any agent): {oracle}/{parsed}")
    for nid in nodes:
        print(f"    {roles[nid]:22s} {nid}: {role_right[nid]}/{parsed}")
    ms = [nid for nid in nodes if roles[nid] == "Math Solver"]
    if ms: print(f"  Math Solver alone {role_right[ms[0]]} vs decision {acc} vs oracle {oracle}")
    # failures: consensus pattern as the decision node saw it
    fails = [(qid, g, da, answers) for qid, g, da, answers in rows_out if da != g and all(answers.get(n) is not None for n in nodes)]
    unanimous = sum(1 for _, g, da, a in fails if len(set(a[n] for n in nodes)) == 1)
    gold_present = sum(1 for _, g, da, a in fails if g in [a[n] for n in nodes])
    print(f"  decision failures: {len(fails)}; unanimous inputs: {unanimous}; gold present among inputs but not chosen: {gold_present}")
    # independence expectation
    p = [sum(err[nid]) / parsed for nid in nodes]; K = len(nodes)
    exp = Counter()
    for combo in itertools.product([0, 1], repeat=K):
        pr = 1.0
        for e, pi in zip(combo, p): pr *= pi if e else (1 - pi)
        exp[sum(combo)] += pr * parsed
    print("  agents wrong per question (observed vs expected if independent):")
    for k in range(K + 1):
        print(f"    {k} of {K}: {wrong_hist.get(k, 0):3d}  vs {exp[k]:6.2f}" + ("   <- ratio %.0fx" % (wrong_hist.get(k, 0) / exp[k]) if k == K and exp[k] > 0 and wrong_hist.get(k, 0) else ""))
    # pairwise phi
    def phi(a, b):
        n11 = sum(x and y for x, y in zip(a, b)); n1_ = sum(a); n_1 = sum(b); N = len(a)
        den = math.sqrt(n1_ * (N - n1_) * n_1 * (N - n_1))
        return (N * n11 - n1_ * n_1) / den if den else float("nan")
    print("  pairwise phi on errors (both wrong):")
    for a, b in itertools.combinations(nodes, 2):
        both = sum(x and y for x, y in zip(err[a], err[b]))
        print(f"    {roles[a]} <-> {roles[b]}: phi {phi(err[a], err[b]):+.3f}, both wrong {both}")
    print()

if __name__ == "__main__":
    dirs = sys.argv[1:] or sorted([f"{ROOT}/instrument_logs/gsm8k_full_r2_b"] + glob.glob(f"{ROOT}/instrument_logs/acc_gsm8k_*") + glob.glob(f"{ROOT}/instrument_logs/acc_gpt-*"))
    gold = gold_map(); print(f"gold answers for {len(gold)} questions from result/gsm8k/*.json\n")
    for d in dirs:
        if os.path.exists(os.path.join(d, "calls.jsonl")): analyse(d, gold)
