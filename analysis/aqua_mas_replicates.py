#!/usr/bin/env python3
"""Block E (aqua_mas_more) analysis: AQuA MAS vs SAS accuracy, paired tests, and decision = plurality.

    /opt/miniconda3/envs/agentprune/bin/python analysis/aqua_mas_replicates.py

Accuracy and per-question correctness come from result/aqua/*.json (mapped to runs by their
start time in instrument_logs/<run>/manifest.json). Plurality: each agent's final answer is read
from the decision prompt (the code agent's executed value is mapped to the option it equals,
within 0.5%); a question counts if the decision answer and at least 3 of 4 agent answers parse
and the plurality is unique.
"""
import json, re, ast, hashlib, collections
from scipy.stats import binomtest
R="result/aqua/aqua_llama3_"
runs={"sas_1":"2026-10-04-17-15-59","sas_2":"2026-10-04-17-27-00","sas_3":"2026-10-04-17-37-45",
      "mas_1":"2026-10-09-20-29-18","mas_2":"2026-10-12-15-03-58","mas_3":"2026-10-25-22-35-31"}
res={}
for k,t in runs.items():
    d=json.load(open(R+t+".json"))
    res[k]={json.dumps(x["Question"],sort_keys=True) if isinstance(x["Question"],dict) else x["Question"]:(str(x["Solved"])=="True") for x in d}
    print(k,len(d),"acc %.3f"%(sum(res[k].values())/len(d)))
mas=[sum(res[k].values())/250 for k in ("mas_1","mas_2","mas_3")]; sas=[sum(res[k].values())/250 for k in ("sas_1","sas_2","sas_3")]
print("MAS mean %.4f SAS mean %.4f diff %+.2f pts"%(sum(mas)/3,sum(sas)/3,100*(sum(mas)/3-sum(sas)/3)))
for m in ("mas_1","mas_2","mas_3"):
    for s in ("sas_1","sas_2","sas_3"):
        q=set(res[m])&set(res[s]); b=sum(res[m][x] and not res[s][x] for x in q); c=sum(res[s][x] and not res[m][x] for x in q)
        print(f"  {m} vs {s}: n={len(q)} MAS-only {b} SAS-only {c} p={binomtest(b,b+c,0.5).pvalue:.3f}")
import math
def num(s):
    s=s.replace(',','').replace('$','').replace('%','').strip().rstrip('.')
    m=re.fullmatch(r"(-?\d+(?:\.\d+)?)!", s)
    if m: return float(math.factorial(int(float(m.group(1)))))
    m=re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", s)
    if m:
        a=s.split('/'); return float(a[0])/float(a[1]) if len(a)==2 else float(a[0])
    return None
def opts_of(task):
    t=task.split("Choices:")[-1] if "Choices:" in task else task
    parts=re.split(r"\b([A-E])\)", t); o={}
    for i in range(1,len(parts)-1,2): o[parts[i]]=parts[i+1].split("\n")[0].strip().rstrip(".")
    return o
def letter(txt, opts):
    m=re.findall(r"(?:answer is|final choice is|correct choice is|answer:)\s*:?\s*\**\(?([A-E])\b(?!\.\d|[\d!])", txt, re.I)
    if m: return m[-1].upper()
    n=re.findall(r"answer is:?\s*\$?(-?[\d.,/]+!?)", txt, re.I)
    if n:
        x=num(n[-1])
        if x is not None:
            for L,o in opts.items():
                tok=re.findall(r"-?[\d.,/]+!?", o)
                if len(tok)==1 and num(tok[0]) is not None and abs(num(tok[0])-x)<=0.005*max(1,abs(x)): return L
    return None
marker="the output of other agents is as follows:"
for t in ["aqua_mas_1","aqua_mas_2","aqua_mas_3"]:
    rows=[json.loads(l) for l in open(f"instrument_logs/{t}/calls.jsonl")]
    nodes={r["node_id"] for r in rows if not r.get("is_decision")}
    st=collections.Counter()
    for d in (r for r in rows if r.get("is_decision")):
        up=d["user_prompt"]; low=up.lower(); k=low.find(marker)
        task=up[:k]; body=up[k+len(marker):]
        opts=opts_of(task)
        pos=sorted((body.find(f"\n{n}: "),n) for n in nodes if body.find(f"\n{n}: ")>=0)
        ans=[letter(body[p:(pos[i+1][0] if i+1<len(pos) else len(body))],opts) for i,(p,n) in enumerate(pos)]
        got=[a for a in ans if a]; dl=letter(d["response"],opts)
        if dl is None or len(got)<3: st["unparsed"]+=1; continue
        c=collections.Counter(got).most_common()
        if len(c)>1 and c[0][1]==c[1][1]: st["tie"]+=1; continue
        key="all4" if len(got)==4 else "3of4"
        st[key+"_n"]+=1; st[key+"_agree"]+=(dl==c[0][0])
    n=st["all4_n"]+st["3of4_n"]; a=st["all4_agree"]+st["3of4_agree"]
    print(f"{t}: decision=plurality {a}/{n} = {100*a/max(n,1):.1f}%  [all 4 parsed: {st['all4_agree']}/{st['all4_n']}; 3 of 4: {st['3of4_agree']}/{st['3of4_n']}]  ties {st['tie']}  unparsed {st['unparsed']}")

from scipy.stats import ttest_ind
print("Welch t on draw means: t=%.2f p=%.3f" % tuple(ttest_ind(mas, sas, equal_var=False)))
