#!/bin/zsh
# =============================================================================
# B3 (notes/24; pre-registered in notes/10): the README's own configuration, agent dropout on.
# Separate from learner_audit.sh so it can be added while that driver is running.
#   ./experiments/dec_readme.sh smoke    # full phase 1 (2x20 questions), 1 phase-2 step (~450 Llama calls)
#   ./experiments/dec_readme.sh runs     # dec_llama_1..10
#   DRY=1 ./experiments/dec_readme.sh runs
# README command: --agent_nums 5 --mode FullConnected --batch_size 40 --num_iterations 2
#   --imp_per_iterations 1 --pruning_rate 0.10 --num_rounds 2 --llm_name Meta-Llama-3-8B-Instruct
#   --optimized_spatial --optimized_temporal --diff --dec
# Deviation: --batch_size 101 instead of 40. It only skips the post-training eval (40 => 80 eval
# questions); the two training phases hardcode their own batch sizes (20 and 10).
# Released code path (FIX_CODE_FENCE unset): the broken Programming Expert is a natural positive
# control for the node phase. No code changes: the existing logs suffice. The dropped node per
# round is the node whose row and column are zero in the first phase-2 spatial mask (logits.jsonl)
# and that makes no call in that round (calls.jsonl); phase-1 skips are the node with no call.
# Analyse:
#   python analysis/dec_audit.py dec_llama_
# =============================================================================
set -e
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/agentprune/bin/python
export PYTHONPATH=.
export LOGIT_DUMP=1
unset FIX_CODE_FENCE

run () {   # $1 = tag
  local model=${LLM:-Meta-Llama-3-8B-Instruct}
  if [[ -n "$DRY" ]]; then echo "DRY  $1  model=$model  TRAIN_BATCHES=${TRAIN_BATCHES:-4}"; return 0; fi
  if [[ -e "instrument_logs/$1/.done" ]]; then echo "### SKIP  $1  (completed)"; return 0; fi
  if [[ -d "instrument_logs/$1" ]]; then echo "### REDO  $1  (partial run found, wiping)"; rm -rf "instrument_logs/$1"; fi
  echo "### START $1  $(date +%T)  model=$model  (README config, agent dropout on)"
  INSTRUMENT_DIR=instrument_logs/$1 $PY experiments/run_gsm8k.py \
    --dataset_json datasets/gsm8k/gsm8k_eval100.jsonl --mode FullConnected --batch_size 101 \
    --agent_names MathSolver --agent_nums 5 --num_iterations 2 --imp_per_iterations 1 \
    --pruning_rate 0.10 --num_rounds 2 --llm_name $model --domain gsm8k \
    --optimized_spatial --optimized_temporal --diff --dec \
    > instrument_logs/$1.stdout 2>&1
  touch "instrument_logs/$1/.done"
  echo "### DONE  $1  $(date +%T)  dropped position per round: $($PY -c "
import json
r=[json.loads(l) for l in open('instrument_logs/$1/logits.jsonl')]
m=[x for x in r if x['phase']=='phase2'][0]['spatial_masks']
print([[j for j in range(5) if not any(mk[j*5+k] or mk[k*5+j] for k in range(5))] for mk in m])" 2>/dev/null)"
}

case "${1:-}" in
  smoke) rm -rf instrument_logs/dec_smoke_1; TRAIN_BATCHES=1 run dec_smoke_1 ;;
  runs)  for i in 1 2 3 4 5 6 7 8 9 10; do run dec_llama_$i; done ;;
  *) echo "usage: $0 {smoke|runs}  [DRY=1]"; exit 1 ;;
esac
echo "### COMPLETE $(date +%T)"
