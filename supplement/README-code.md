# Supplementary material: code

This archive contains the code we ran for the paper: the instrumented framework, the experiment
drivers, and the scripts that compute every reported statistic. It is anonymised for
double-anonymous review. A public repository will be linked in the final version.

The code builds on the public AgentDropout codebase (Wang et al., 2025). Our changes are
instrumentation, the repairs listed in the paper's Appendix A, and new experiment drivers. They
are listed in full in `CHANGES_FROM_UPSTREAM.diff`.

## Contents

| Path | What it is |
|---|---|
| `AgentDropout/` | The multi-agent framework. `utils/instrument.py` is our per-call logger. `llm/gpt_chat.py` contains the OpenAI and self-hosted (vLLM) clients, both instrumented. |
| `experiments/` | Run drivers. `learner_audit.sh` launches every learner, control and accuracy run by target name (see below). `dec_readme.sh` runs the README's documented configuration with node dropout. `llama_smoke.sh` checks a self-hosted Llama-3-8B-Instruct endpoint. |
| `analysis/` | Scripts that compute every reported statistic from the run logs. |
| `datasets/` | Dataset loaders and the GSM8K, AQuA, SVAMP and HumanEval splits used. |
| `CHANGES_FROM_UPSTREAM.diff` | Our changes to the upstream code. |

Code comments sometimes refer to the authors' internal lab notes by number (for example
"notes/10"). Those notes are not part of this archive. The predictions they record are listed in
the paper's supplementary Table S1.

## Setup

Tested with Python 3.10 on macOS (arm64).

```bash
pip install -r requirements-min.txt scipy matplotlib
export PYTHONPATH=.
```

Run every command from the `supplement/` folder.

## Switches

Every instrumentation and experiment switch is an environment variable. With none set, the code
behaves as released, apart from the repairs needed to run it (paper, Appendix A). Each run records
the switches it used in its `manifest.json`.

| Variable | Effect |
|---|---|
| `INSTRUMENT_DIR` | Folder for the run's logs (per-call records, edges, logits) |
| `LOGIT_DUMP` | Log the edge logits and masks after every optimizer and pruning step |
| `TRAIN_BATCHES` | Number of optimizer steps (released: 4 on GSM8K) |
| `TRAIN_OFFSET` | Index of the first training question (used for fresh questions) |
| `FREEZE_LOGITS` | Keep every logit at 0 and skip pruning (randomized-edge condition) |
| `ZERO_REWARD` | Set the task reward to 0 (negative control) |
| `SYNTHETIC_REWARD_EDGE` | Reward 1 if the given edge was on, else 0 (positive control) |
| `NO_REG` | Switch off the regularizer |
| `FIX_CODE_FENCE` | Take the Programming Expert's code from its fenced block (extraction-repaired condition) |

## Re-running the experiments

Re-running needs an OpenAI API key, or a self-hosted OpenAI-compatible endpoint (we used vLLM
0.34.0, half precision, two T4 GPUs, temperature 1.0) for Llama-3-8B-Instruct. Copy
`template.env` to `.env` and fill it in. The script sets the interpreter path near its top
(`PY=...`); point it at your own environment. Examples:

```bash
./experiments/learner_audit.sh gsm8k        # independent GSM8K learner trainings (shipped settings)
./experiments/learner_audit.sh regonly      # negative control: reward set to 0
./experiments/learner_audit.sh control      # positive control: reward tied to one edge
./experiments/learner_audit.sh long16       # 16 optimizer steps instead of 4
./experiments/learner_audit.sh edge_fresh   # randomized edges on 1,500 unused GSM8K questions
./experiments/learner_audit.sh llama_fixed  # Llama-3-8B-Instruct with the extraction repaired
./experiments/dec_readme.sh runs            # README configuration with node dropout (10 runs)
```

The header of each driver lists its targets and their approximate request counts.

## Computing the paper's numbers

The analysis scripts read the per-run logs that the drivers write to `instrument_logs/<run>/`.
They need no API key.

| Script | Computes |
|---|---|
| `python analysis/make_figures.py` | Figures 1 and 2, printing every plotted number |
| `python analysis/learner_audit.py` | Cross-run agreement of learned edge rankings, pruned-set overlap against chance, positive and negative controls |
| `python analysis/mechanism_replicates.py <run> ...` | Decision = plurality, per-agent accuracy, oracle, pairwise error correlation |
| `python analysis/aqua_mas_replicates.py` | AQuA multi- vs. single-agent accuracy and paired tests |
| `python analysis/edge_effects.py <prefix>` | Per-edge effects in the randomized-edge condition (least squares with run-by-batch fixed effects, robust standard errors) |
| `python analysis/dec_audit.py dec_llama_` | Node dropout: which agent is dropped per round, uniformity test, edge agreement afterwards |
| `python analysis/dec_mechanism.py` | Exploratory: what drives the node-dropout choice |
| `python analysis/summarize_run.py --all` | One summary row per run: calls, tokens, errors, accuracy |

Each run folder contains `manifest.json` (argv, switches, package versions, start time),
`calls.jsonl` (one row per model call: agent, role, round, full prompt and response, token
counts), `edges.jsonl`, `prompt_build.jsonl`, `logits.jsonl` for training runs, and `.done`,
written only after a clean exit. The analysis scripts ignore runs without `.done`.
