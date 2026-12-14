#!/bin/zsh
# =============================================================================
# Learner audit: does AgentPrune/AgentDropout's edge learner learn anything?
#
# Each GSM8K-family run = 40 training questions, 4 optimizer steps, eval skipped
# (~320 requests, ~$0.25). HumanEval runs keep their eval (~1,640 requests, ~$1.2).
# Whole experiment ~6,200 requests / ~$5 -- sized to fit a 10,000 requests/day cap.
# To re-enable the GSM8K eval (gives free trained-method draws, +900 req/run):
#     pass 5 as the 3rd arg to gsm8k_train, e.g. gsm8k_train learner_gsm8k_1 "" 5
#
# Run from AgentDropout/ in the `agentprune` conda env:
#     ./experiments/learner_audit.sh smoke      # step 0: ~\$0.35 end-to-end check (always re-runs)
#     FORCE=1 ./experiments/learner_audit.sh gsm8k   # wipe and redo a completed target
#     ./experiments/learner_audit.sh gsm8k      # 5 independent GSM8K trainings (shipped)
#     ./experiments/learner_audit.sh regonly    # 3 trainings with reward forced to 0
#     ./experiments/learner_audit.sh humaneval  # 2 HumanEval trainings, shipped scorer
#     ./experiments/learner_audit.sh control    # positive control, synthetic reward
#     ./experiments/learner_audit.sh all
#
# Each run writes $INSTRUMENT_DIR/logits.jsonl (one row per optimizer step)
# alongside the usual calls.jsonl. Analyse with:
#     python analysis/learner_audit.py
# =============================================================================
set -e
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/agentprune/bin/python
export PYTHONPATH=.
export LOGIT_DUMP=1

# Refuse to append onto a completed run's logs (log() opens jsonl in append mode).
# A run is "completed" only if .done exists (written after a clean exit). A partial
# run (crash, rate limit) has no marker and is wiped + redone automatically.
# Set FORCE=1 to wipe and re-run a COMPLETED tag. The smoke tag is always wiped.
prepare () {   # $1 = tag
  if [[ "$1" == learner_smoke ]]; then rm -rf "instrument_logs/$1"; return; fi
  if [[ -e "instrument_logs/$1/.done" ]]; then
    if [[ -n "$FORCE" ]]; then echo "### FORCE: wiping completed instrument_logs/$1"; rm -rf "instrument_logs/$1"
    else echo "### SKIP  $1  (completed; set FORCE=1 to redo)"; return 1; fi
  elif [[ -d "instrument_logs/$1" ]]; then
    echo "### REDO  $1  (partial run found, no .done marker -> wiping)"; rm -rf "instrument_logs/$1"
  fi
}

# $3 = eval batch size. Training batches are hardcoded in the script (10 q/batch), so
# --batch_size only governs the post-training eval: num_batches = int(len(dataset)/bs).
# 101 on the 100-row eval file => 0 eval batches => eval skipped. The learner experiment
# needs only the training logits; skipping eval cuts each run from ~1,220 to ~320
# requests, which is what makes the whole thing fit under a 10k requests/day cap.
# LLM=<model> overrides the backbone (default gpt-4o-mini). DRY=1 prints the command and exits.
gsm8k_train () {   # $1 = tag   $2 = eval dataset (default eval100)   $3 = eval batch size (default 101 = skip eval)
  local model=${LLM:-gpt-4o-mini}
  if [[ -n "$DRY" ]]; then echo "DRY  $1  model=$model  TRAIN_BATCHES=${TRAIN_BATCHES:-4} ZERO_REWARD=${ZERO_REWARD:-} SYNTHETIC_REWARD_EDGE=${SYNTHETIC_REWARD_EDGE:-} NO_REG=${NO_REG:-} TRAIN_OFFSET=${TRAIN_OFFSET:-} FREEZE_LOGITS=${FREEZE_LOGITS:-}  eval_batch=${3:-101}"; return 0; fi
  prepare "$1" || return 0
  echo "### START $1  $(date +%T)  model=$model  eval_batch=${3:-101}"
  INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_gsm8k.py \
    --dataset_json ${2:-datasets/gsm8k/gsm8k_eval100.jsonl} --mode FullConnected --batch_size ${3:-101} \
    --num_rounds 2 --agent_names MathSolver --agent_nums 4 --llm_name $model --domain gsm8k \
    --optimized_spatial --optimized_temporal \
    > instrument_logs/$1.stdout 2>&1
  touch "instrument_logs/$1/.done"
  echo "### DONE  $1  $(date +%T)  steps_logged=$(wc -l < instrument_logs/$1/logits.jsonl)"
}

# GSM8K ACCURACY (not the learner): the shipped 100-question eval, batch 5, no training.
# $2 = sas | mas.  sas = DirectAnswer, 1 round, 1 agent (+ decision node): ~200 requests.
#                  mas = FullConnected, 2 rounds, 4 agents: ~900 requests.
gsm8k_acc () {   # $1 = tag   $2 = sas|mas
  local model=${LLM:-gpt-4o-mini}
  local mode rounds nums
  if [[ "$2" == sas ]]; then mode=DirectAnswer; rounds=1; nums=1; else mode=FullConnected; rounds=2; nums=4; fi
  if [[ -n "$DRY" ]]; then echo "DRY  $1  model=$model  mode=$mode rounds=$rounds agents=$nums  (accuracy, 100 q)"; return 0; fi
  prepare "$1" || return 0
  echo "### START $1  $(date +%T)  model=$model  (gsm8k accuracy, $mode)"
  INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_gsm8k.py \
    --dataset_json datasets/gsm8k/gsm8k_eval100.jsonl --mode $mode --batch_size 5 \
    --num_rounds $rounds --agent_names MathSolver --agent_nums $nums --llm_name $model --domain gsm8k \
    > instrument_logs/$1.stdout 2>&1
  touch "instrument_logs/$1/.done"
  echo "### DONE  $1  $(date +%T)  $(grep -o 'Accuracy.*' instrument_logs/$1.stdout | tail -1)"
}

humaneval_train () {
  prepare "$1" || return 0
  echo "### START $1  $(date +%T)"
  INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_humaneval.py \
    --mode FullConnected --num_rounds 2 --llm_name gpt-4o-mini --domain humaneval \
    --optimized_spatial --optimized_temporal \
    > instrument_logs/$1.stdout 2>&1
  touch "instrument_logs/$1/.done"
  echo "### DONE  $1  $(date +%T)  steps_logged=$(wc -l < instrument_logs/$1/logits.jsonl)"
}

# AQuA learner. run_aqua.py's phase 2 is hardcoded to 2 batches x 10 questions with one prune;
# its optimized->fixed flip compares against --num_iterations (default 10) and never fires.
# --batch_size 251 on the 250-row file => int(250/251)=0 eval batches => eval skipped.
aqua_train () {   # $1 = tag
  prepare "$1" || return 0
  echo "### START $1  $(date +%T)  (aqua learner, eval skipped)"
  INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_aqua.py \
    --dataset_json datasets/aqua/test.jsonl --mode FullConnected --batch_size 251 --num_rounds 2 \
    --agent_names MathSolver_aqua --agent_nums 4 --llm_name gpt-4o-mini --domain aqua \
    --optimized_spatial --optimized_temporal \
    > instrument_logs/$1.stdout 2>&1
  touch "instrument_logs/$1/.done"
  echo "### DONE  $1  $(date +%T)  steps_logged=$(wc -l < instrument_logs/$1/logits.jsonl)"
}

# AQuA multi-agent ACCURACY (not the learner): 4 agents, 2 rounds, full 250-question eval.
aqua_mas () {   # $1 = tag
  if [[ -n "$DRY" ]]; then echo "DRY  $1  (aqua MAS accuracy, 250 q, gpt-4o-mini)"; return 0; fi
  prepare "$1" || return 0
  echo "### START $1  $(date +%T)  (aqua MAS accuracy, 250 q)"
  if INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_aqua.py \
    --dataset_json datasets/aqua/test.jsonl --mode FullConnected --batch_size 25 --num_rounds 2 \
    --agent_names MathSolver_aqua --agent_nums 4 --llm_name gpt-4o-mini --domain aqua \
    > instrument_logs/$1.stdout 2>&1; then
    touch "instrument_logs/$1/.done"
    echo "### DONE  $1  $(date +%T)  $(grep -o 'Accuracy: .*' instrument_logs/$1.stdout | tail -1)"
  else
    echo "### FAILED  $1  $(date +%T)  (no .done written; see instrument_logs/$1.stdout)"
  fi
}

case "${1:-all}" in
  smoke)
    # Step 0: full training path (40 train questions, 4 steps, 2 prunes) but only a
    # 10-question eval. ~$0.35. Confirms logits.jsonl is written before you spend more.
    gsm8k_train learner_smoke datasets/gsm8k/gsm8k_smoke10.jsonl 5
    echo "--- logits.jsonl rows (expect 8 = 4 phase2 + 4 phase2_postprune; phase 1 only runs with --dec):"; wc -l < instrument_logs/learner_smoke/logits.jsonl
    echo "--- first row keys:"; head -1 instrument_logs/learner_smoke/logits.jsonl | $PY -c "import json,sys; print(sorted(json.load(sys.stdin)))" ;;
  gsm8k)
    # Experiment 1: five independent trainings. Prediction: learned logit
    # rankings uncorrelated across runs (Spearman ~0); pruned-edge sets overlap
    # at chance.
    for i in 1 2 3 4 5; do gsm8k_train learner_gsm8k_$i; done ;;
  humaneval)
    # Experiment 2: the training path still uses the unfixed scorer
    # (test = record["test"], no check() appended). Prediction: mean_reward
    # ~0.99 on every step, variance ~0. Nothing to learn from.
    for i in 1 2; do humaneval_train learner_humaneval_$i; done ;;
  regonly)
    # Experiment 1b: regularizer-only control. Reward forced to 0 so the REINFORCE
    # term vanishes; only the (live) nuclear-norm/Frobenius add_loss moves the dials.
    # If shipped-vs-regonly correlation ~= shipped-vs-shipped, REINFORCE learned nothing.
    for i in 1 2 3; do ZERO_REWARD=1 gsm8k_train learner_regonly_$i; done ;;
  control_more)
    # Replication of the positive control on edge 1: two more runs.
    for i in 2 3; do SYNTHETIC_REWARD_EDGE=1 gsm8k_train learner_control_edge1_r$i; done ;;
  control_alt)
    # Second control on a different edge (edge 9 = 2->1), three runs: shows the
    # optimizer tracks whichever edge is rewarded, not edge 1 specifically.
    for i in 1 2 3; do SYNTHETIC_REWARD_EDGE=9 gsm8k_train learner_control_edge9_r$i; done ;;
  gsm8k_more)
    # Five more shipped runs (6-10) to raise the power of the cross-run null.
    for i in 6 7 8 9 10; do gsm8k_train learner_gsm8k_$i; done ;;
  tier1)
    # Tier 1, in the order that makes each interpretable: accuracy first, then AQuA learner,
    # then the 16-step condition. ~8,400 requests. Pre-registered in notes/10-learner-audit.md.
    aqua_mas aqua_mas_1
    for i in 1 2 3 4 5; do aqua_train learner_aqua_$i; done
    for i in 1 2 3; do TRAIN_BATCHES=16 gsm8k_train learner_long16_$i; done ;;
  aqua_mas)   aqua_mas aqua_mas_1 ;;
  aqua_mas_more)
    # Two more AQuA MAS accuracy draws (12 Oct) so AQuA has 3 MAS vs 3 SAS draws. The 4 Oct
    # aqua_mas_2/3 directories are 429-aborted fragments with no .done; prepare() wipes them.
    # ~4,500 requests. Pre-registered in notes/10-learner-audit.md before launch.
    for i in 2 3; do aqua_mas aqua_mas_$i; done ;;
  aqua_learner) for i in 1 2 3 4 5; do aqua_train learner_aqua_$i; done ;;
  long16)     for i in 1 2 3; do TRAIN_BATCHES=16 gsm8k_train learner_long16_$i; done ;;
  aqua_regonly)
    # AQuA regularizer-only baseline (3 runs). The nuclear norm couples edges, so the
    # constant-offset result from GSM8K regonly must be re-verified on AQuA before the
    # rho=+0.25 can be attributed to the reward. Pre-registered in notes/10.
    for i in 1 2 3; do ZERO_REWARD=1 aqua_train learner_aqua_regonly_$i; done ;;
  aqua_more)
    # Five more shipped AQuA learner runs (6-10) to match GSM8K's ten and tighten the CI.
    for i in 6 7 8 9 10; do aqua_train learner_aqua_$i; done ;;
  aqua_followup) $0 aqua_regonly && $0 aqua_more ;;
  long16_noreg)
    # 16 steps with the regularizer OFF. Discriminates regularizer-attractor vs reward signal
    # as the source of the long16 cross-run agreement. Pre-registered in notes/10.
    for i in 1 2 3; do NO_REG=1 TRAIN_BATCHES=16 gsm8k_train learner_long16noreg_$i; done ;;
  long16_more)
    for i in 4 5 6; do TRAIN_BATCHES=16 gsm8k_train learner_long16_$i; done ;;
  long16_followup) $0 long16_noreg && $0 long16_more ;;
  gsm8k_acc_reps)
    # Replicates for the GSM8K accuracy / mechanism numbers (currently one run per arm):
    # two more MAS draws and two more SAS draws, gpt-4o-mini, ~2,200 requests. Tags avoid
    # the learner_ prefix so analysis/learner_audit.py never picks them up.
    gsm8k_acc acc_gsm8k_mas_2 mas; gsm8k_acc acc_gsm8k_mas_3 mas
    gsm8k_acc acc_gsm8k_sas_2 sas; gsm8k_acc acc_gsm8k_sas_3 sas ;;
  weak_acc)
    # Second backbone, accuracy first: does the committee beat one agent at this model?
    # Requires WEAK=<model name>. ~1,100 requests.
    : ${WEAK:?set WEAK=<model>, e.g. WEAK=gpt-4.1-nano}
    LLM=$WEAK gsm8k_acc acc_${WEAK}_sas_1 sas
    LLM=$WEAK gsm8k_acc acc_${WEAK}_mas_1 mas ;;
  weak_learner)
    # Second backbone, learner: 5 shipped + 1 regularizer-only + 1 positive control. ~2,500.
    # Analyse with WEAK=<model> python analysis/learner_audit.py
    : ${WEAK:?set WEAK=<model>, e.g. WEAK=gpt-4.1-nano}
    for i in 1 2 3 4 5; do LLM=$WEAK gsm8k_train learner_${WEAK}_$i; done
    LLM=$WEAK ZERO_REWARD=1 gsm8k_train learner_${WEAK}_regonly_1
    LLM=$WEAK SYNTHETIC_REWARD_EDGE=1 gsm8k_train learner_${WEAK}_control_edge1 ;;
  weak_all) $0 weak_acc && $0 weak_learner ;;
  edge_fresh)
    # B1 (pre-registered in notes/10): confirm the Inspector -> Math Solver edge effect on fresh
    # questions. Logits frozen at 0 (every edge on with p=0.5), no pruning, 50 steps x 10 q per run,
    # at offsets no earlier run used (0-639 were). ~13,500 requests total. edgefx_ prefix keeps
    # these out of analysis/learner_audit.py. Analyse: python analysis/edge_effects.py edgefx_fresh_
    i=1; for off in 640 1140 1640; do
      FREEZE_LOGITS=1 TRAIN_BATCHES=50 TRAIN_OFFSET=$off gsm8k_train edgefx_fresh_$i; i=$((i+1)); done ;;
  llama_fixed)
    # B2 (pre-registered in notes/10): Llama-3-8B-Instruct with FIX_CODE_FENCE=1, so the Programming
    # Expert's code block is extracted properly instead of by lstrip. Accuracy (sas, mas), then 5
    # shipped learner runs. "llamafix" tags keep the Block F tags intact. Needs the Kaggle endpoint
    # in .env and a passing ./experiments/llama_smoke.sh. Analyse:
    #   WEAK=llamafix python analysis/learner_audit.py
    #   FIXED_EXTRACT=1 python analysis/mechanism_replicates.py instrument_logs/acc_llamafix_{mas,sas}_1
    LLM=Meta-Llama-3-8B-Instruct FIX_CODE_FENCE=1 gsm8k_acc acc_llamafix_sas_1 sas
    LLM=Meta-Llama-3-8B-Instruct FIX_CODE_FENCE=1 gsm8k_acc acc_llamafix_mas_1 mas
    for i in 1 2 3 4 5; do LLM=Meta-Llama-3-8B-Instruct FIX_CODE_FENCE=1 gsm8k_train learner_llamafix_$i; done ;;
  long64)
    # Optional dose-response point: one 64-step run (prunes at 61 and 63), ~5,800 requests.
    # Single run => descriptive only (logit trajectory, within-run persistence). Pre-registered in notes/10.
    TRAIN_BATCHES=64 gsm8k_train learner_long64_1 ;;
  control)
    # Experiment 3: positive control. Reward = 1 iff potential spatial edge 1
    # (node0 -> node1, always sampleable) was on. Prediction: logit[1] climbs,
    # all others stay near 0. Proves the optimizer works when a signal exists.
    SYNTHETIC_REWARD_EDGE=1 gsm8k_train learner_control_edge1 ;;
  all)
    for i in 1 2 3 4 5; do gsm8k_train learner_gsm8k_$i; done
    for i in 1 2 3;     do ZERO_REWARD=1 gsm8k_train learner_regonly_$i; done
    for i in 1 2;       do humaneval_train learner_humaneval_$i; done
    SYNTHETIC_REWARD_EDGE=1 gsm8k_train learner_control_edge1 ;;
  *) echo "usage: $0 {smoke|gsm8k|regonly|humaneval|control|control_more|control_alt|gsm8k_more|tier1|aqua_mas|aqua_mas_more|aqua_learner|long16|aqua_regonly|aqua_more|aqua_followup|long16_noreg|long16_more|long16_followup|gsm8k_acc_reps|weak_acc|weak_learner|weak_all|edge_fresh|llama_fixed|long64|all}   [LLM=<model>] [WEAK=<model>] [DRY=1]"; exit 1 ;;
esac
echo "### COMPLETE $(date +%T)"
