# Supplementary material: code, run logs and analysis

This archive contains everything needed to check the numbers and figures in the paper. It has the
code we ran, the per-call logs of every run, and the scripts that turn those logs into the
reported statistics. It is anonymised for double-blind review. A public repository with full
version history will be linked in the camera-ready version.

The code builds on the public AgentDropout codebase (Wang et al., 2025). Our changes are
instrumentation, defect fixes and new experiment drivers, listed in `CHANGES_FROM_UPSTREAM.diff`.

## Contents

The material comes as two zips. Unzip both into the same folder; they merge into one `supplement/` tree.

| Path | Zip | What it is |
|---|---|---|
| `AgentDropout/` | code | The multi-agent framework. `utils/instrument.py` is our per-call logger. `llm/gpt_chat.py` contains the OpenAI and self-hosted (vLLM) clients, both instrumented. |
| `experiments/` | code | Run drivers. `learner_audit.sh` launches every run in the paper by target name (see below). `llama_serve_kaggle.md` and `llama_smoke.sh` cover serving and checking Llama-3-8B-Instruct. |
| `analysis/` | code | Scripts that compute every reported statistic from the logs. |
| `datasets/` | code | Dataset loaders and the GSM8K, AQuA, SVAMP and HumanEval splits used. |
| `notes/` | code | Lab notes. `10-learner-audit.md` holds the **pre-registrations**, each written and timestamped before its runs, followed by the results recorded against them. `03` lists the codebase defects, `05` the instrumentation design, `07` the voting/variance analysis. `evidence/llama-serving/` holds the captured vLLM server version, model list and logs. |
| `instrument_logs/<run>/` | data | One folder per run (see *Log format*). |
| `result/` | data | The framework's own per-question result files, used for gold answers and correctness. |
| `CHANGES_FROM_UPSTREAM.diff` | code | Our changes to the upstream code. |

The notes cross-reference other note numbers that are not included here. Those notes are
planning documents and contain no results.

## Setup

Tested with Python 3.10 on macOS (arm64).

```bash
pip install -r requirements-min.txt scipy matplotlib
export PYTHONPATH=.
```

Run every command from the `supplement/` folder. The analysis scripts need no API key.

## Reproducing the paper's numbers from the logs

| Script | Reproduces |
|---|---|
| `python analysis/make_figures.py` | Figure 1 (cross-run Spearman ρ of learned edge rankings per condition, with bootstrap CIs, permutation nulls and positive-control ranks) and Figure 2 (agents wrong per GSM8K question vs. independence). Writes `paper/figures/*.pdf` and prints every plotted number. |
| `python analysis/learner_audit.py` | The learner-audit statistics: cross-run ρ, pruned-set Jaccard vs. chance, HumanEval reward constancy, positive controls. |
| `python analysis/mechanism_replicates.py` | GSM8K mechanism tables per multi-agent run: decision = plurality, per-role accuracy, Math Solver vs. decision vs. oracle, error correlation. |
| `python analysis/aqua_mas_replicates.py` | AQuA multi- vs. single-agent accuracy, paired tests, decision = plurality. |
| `python analysis/edge_effects.py` | Edge effects estimated from the randomised edge sampling during training. Exploratory, not pre-registered. |
| `python analysis/summarize_run.py --all` | One summary row per run: calls, tokens, errors, accuracy. |

## Re-running the experiments

Re-running needs an OpenAI API key, or a self-hosted vLLM endpoint for Llama. Copy
`template.env` to `.env` and fill it in. Each run is launched as a target of
`experiments/learner_audit.sh`. The script's header lists the targets and their approximate
request counts. For example:

```bash
./experiments/learner_audit.sh gsm8k        # 5 independent GSM8K learner trainings (shipped settings)
./experiments/learner_audit.sh control      # positive control with a synthetic reward on one edge
./experiments/learner_audit.sh long16       # 16 optimiser steps instead of 4
```

The script sets the interpreter path near its top (`PY=...`). Point it at your own environment.

## Log format

Each `instrument_logs/<run>/` folder contains:

- `manifest.json`: argv, environment, package versions and start time.
- `calls.jsonl`: one row per LLM call. Fields include node, role, model, the full system and
  user prompt, the response, token counts and latency.
- `edges.jsonl`: which spatial and temporal edges were active, and what each message carried.
- `prompt_build.jsonl`: how each prompt was assembled.
- `logits.jsonl` (training runs): the edge logits after every optimiser step.
- `call_error.jsonl` and `edges_error.jsonl`, where present: failed calls, logged and not dropped.
- `.done`: written only after a clean exit. The analysis scripts ignore runs without it.

`summary.json`, where present, carries a `notes` field for runs that are incomplete, superseded or
not to be cited. Failed and superseded runs are kept on purpose (for example
`aqua_mas_3_creditfail`, excluded after an API credit outage). The paper discloses them.

**Redactions for review.** In every `manifest.json`, `cwd` is replaced with `<repo>`, and
`git_commit` and `git_branch` are replaced with `<redacted-for-review>`. Absolute home-directory
paths elsewhere read `/Users/<user>`. In `notes/evidence/llama-serving/vllm.log` the client IP
reads `<client-ip>`. Nothing else is altered.
