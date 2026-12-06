#!/usr/bin/env bash
# Smoke test for the self-hosted Llama-3-8B-Instruct backbone (notes/15, Part 4 step 3).
# Run from anywhere, after .env holds LLAMA_BASE_URL and LLAMA_API_KEY.
#   ./experiments/llama_smoke.sh          # checks 1-4 + SAS on the first N=5 GSM8K questions (~6 requests)
#   N=10 ./experiments/llama_smoke.sh     # more questions for the extraction check
#   MAS=1 ./experiments/llama_smoke.sh    # also 4 agents x 2 rounds on the same questions (~45 requests;
#                                         # watches for 8,192-token context errors)
# Writes instrument_logs/llama_smoke_{sas,mas}/ (wiped on each run) and never touches real tags.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/miniconda3/envs/agentprune/bin/python
export PYTHONPATH=.
MODEL=${WEAK:-Meta-Llama-3-8B-Instruct}
N=${N:-5}
fail () { echo "FAIL: $*"; exit 1; }

# Read the two values through python-dotenv (as the code does) without printing them.
URL=$($PY -c "from dotenv import dotenv_values as d; print((d('.env').get('LLAMA_BASE_URL') or '').rstrip('/'))")
KEY=$($PY -c "from dotenv import dotenv_values as d; print(d('.env').get('LLAMA_API_KEY') or '')")
[[ -n "$URL" && -n "$KEY" ]] || fail "LLAMA_BASE_URL / LLAMA_API_KEY missing in .env"

echo "== 1. endpoint and auth"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$URL/models")
[[ "$code" == 401 ]] && echo "ok   unauthenticated request refused (401)" \
  || fail "unauthenticated request got HTTP $code -- the server must run with --api-key"
models=$(curl -s --max-time 20 -H "Authorization: Bearer $KEY" "$URL/models") || fail "cannot reach $URL"
echo "$models" | $PY -c "
import json,sys
m=json.load(sys.stdin)['data']
for x in m: print('ok   served:', x['id'], ' max_model_len:', x.get('max_model_len'))
sys.exit(0 if any(x['id']=='$MODEL' for x in m) else 1)" || fail "server does not serve '$MODEL' (check --served-model-name)"

echo "== 2. routing and local tokenizer"
$PY - <<EOF || fail "routing or tokenizer check"
from AgentDropout.llm.llm_registry import LLMRegistry
llm = LLMRegistry.get("$MODEL")
print("ok   registry ->", type(llm).__name__)
assert type(llm).__name__ == "LlamaChat", "model name must contain 'Llama' to route to achat_llama"
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("$MODEL", use_fast=True)
n = len(t("Janet's ducks lay 16 eggs per day.")["input_ids"])
print("ok   tokenizer from ./$MODEL/ ->", n, "tokens")
EOF

echo "== 3. one raw chat completion (server-default sampling, like achat_llama)"
curl -s --max-time 120 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  "$URL/chat/completions" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}]}" \
  | $PY -c "import json,sys; r=json.load(sys.stdin); print('ok  ', repr(r['choices'][0]['message']['content'][:80]), ' usage:', r.get('usage'))" \
  || fail "chat completion"

run () {   # $1 = sas|mas
  local tag=llama_smoke_$1 mode rounds nums
  if [[ $1 == sas ]]; then mode=DirectAnswer; rounds=1; nums=1; else mode=FullConnected; rounds=2; nums=4; fi
  rm -rf "instrument_logs/$tag"
  head -n "$N" datasets/gsm8k/gsm8k_eval100.jsonl > "instrument_logs/$tag.jsonl"
  echo "== GSM8K $1 on $N questions ($mode, $rounds round(s), $nums agent(s))"
  INSTRUMENT_DIR=instrument_logs/$tag $PY experiments/run_gsm8k.py \
    --dataset_json "instrument_logs/$tag.jsonl" --mode $mode --batch_size "$N" \
    --num_rounds $rounds --agent_names MathSolver --agent_nums $nums --llm_name "$MODEL" --domain gsm8k \
    > "instrument_logs/$tag.stdout" 2>&1
  local rc=$?
  local errs; errs=$(grep -c -E 'Error in achat_llama|Error during execution|maximum context length|Traceback' "instrument_logs/$tag.stdout")
  local calls=0 cerrs=0
  [[ -f instrument_logs/$tag/calls.jsonl ]] && calls=$(wc -l < "instrument_logs/$tag/calls.jsonl" | tr -d ' ')
  [[ -f instrument_logs/$tag/call_error.jsonl ]] && cerrs=$(wc -l < "instrument_logs/$tag/call_error.jsonl" | tr -d ' ')
  echo "exit=$rc  errors=$errs  calls.jsonl=$calls  call_errors=$cerrs  $(grep -E '^(PromptTokens|CompletionTokens)' "instrument_logs/$tag.stdout" | tail -2 | tr '\n' ' ')"
  [[ $calls -gt 0 ]] || echo "!! no calls.jsonl rows -- the mechanism analysis needs them"
  grep -E 'Error in achat_llama|Error during execution|maximum context length' "instrument_logs/$tag.stdout" | head -3
  # Extraction check: truth, extracted answer, and the end of the final response.
  grep '##########Final Log:' "instrument_logs/$tag.stdout" | sed 's/^##########Final Log://' | $PY -c "
import json,sys
for i,l in enumerate(sys.stdin,1):
    r=json.loads(l); resp=r['Response'][0] if isinstance(r['Response'],list) else r['Response']
    tail=' '.join(str(resp).split())[-160:]
    print(f\"q{i}  truth={r['Answer']}  extracted={r['Attempt answer']}  solved={bool(r['Solved'])}\")
    print(f'     ...{tail}')"
  [[ $rc == 0 && $errs == 0 ]] || echo "!! see instrument_logs/$tag.stdout"
}
run sas
[[ -n "${MAS:-}" ]] && run mas
echo "== done. Check by eye: extracted == the number the response ends on; token counts non-zero."
