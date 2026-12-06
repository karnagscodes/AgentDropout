# Serving Meta-Llama-3-8B-Instruct on Kaggle (notes/15, Part 4 step 2, Option A)

Same engine as the AgentDropout authors (vLLM), the exact HF model, fp16 on 2x T4
(T4 has no bf16; the authors used an A800 -- disclose in the paper).

## Before you start (your account, not Claude)

1. On https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct accept the Llama 3
   license and wait for the "access granted" email (usually minutes to a few hours).
2. Create a Hugging Face **read** token (Settings -> Access Tokens).
3. Pick a long random string for the server key, e.g. `openssl rand -hex 24` in your terminal.
4. In a new Kaggle notebook: Settings -> Accelerator **GPU T4 x2**, Internet **on**
   (needs a phone-verified Kaggle account). Add-ons -> Secrets: add `HF_TOKEN` (the token)
   and `VLLM_KEY` (the random string), and tick both for this notebook.

Never paste either value into chat or git.

## Cell 1 -- install

```python
!pip install -q vllm==0.34.0   # pinned: the version recorded in the 26 Nov pre-registration
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /kaggle/working/cloudflared && chmod +x /kaggle/working/cloudflared
```

## Cell 2 -- start vLLM in the background

```python
import os, subprocess, time
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
os.environ["HF_TOKEN"] = s.get_secret("HF_TOKEN")
VLLM_KEY = s.get_secret("VLLM_KEY")
REV = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"   # meta-llama/Meta-Llama-3-8B-Instruct main, 26 Nov 2026

log = open("/kaggle/working/vllm.log", "w")
vllm = subprocess.Popen(
    ["vllm", "serve", "meta-llama/Meta-Llama-3-8B-Instruct",
     "--revision", REV, "--tokenizer-revision", REV,      # exact snapshot, recorded for the paper
     "--served-model-name", "Meta-Llama-3-8B-Instruct",   # no "/" -> driver tags work
     "--dtype", "half", "--tensor-parallel-size", "2", "--max-model-len", "8192",
     "--generation-config", "vllm",                        # do NOT apply HF temp 0.6 / top_p 0.9
     "--api-key", VLLM_KEY, "--port", "8000"],
    stdout=log, stderr=subprocess.STDOUT)

# The first start downloads ~16 GB; wait until the server answers.
import urllib.request
for _ in range(180):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=5); print("vLLM up"); break
    except Exception:
        time.sleep(10)
else:
    print("not up after 30 min -- check the log below")
# Last 30 log lines with the key blanked out (vLLM logs its startup arguments, key included).
print("\n".join(open("/kaggle/working/vllm.log").read().replace(VLLM_KEY, "<redacted>").splitlines()[-30:]))
```

## Cell 3 -- record the sampling defaults (paste the output back to Claude)

```python
# vLLM logs its startup arguments, including the API key -- this cell blanks the key out
# before printing, so the output is safe to paste into chat.
import re
for line in open("/kaggle/working/vllm.log").read().replace(VLLM_KEY, "<redacted>").splitlines():
    if re.search(r"generation.config|sampling param|default.*temperature|version", line, re.I):
        print(line)
```

What we want: **no** line saying default sampling parameters were overridden by the
model's Hugging Face generation config. Then the server default is temperature 1.0,
top_p 1.0, matching the paper ("temperature to 1") and the OpenAI default in all other
runs. Record the vLLM version for the paper.

## Cell 4 -- public tunnel

```python
tun_log = open("/kaggle/working/tunnel.log", "w")
tun = subprocess.Popen(["/kaggle/working/cloudflared", "tunnel", "--no-autoupdate",
                        "--url", "http://localhost:8000"], stdout=tun_log, stderr=subprocess.STDOUT)
time.sleep(15)
!grep -o "https://[a-z0-9-]*\.trycloudflare\.com" /kaggle/working/tunnel.log | head -1
```

The tunnel makes the server public; `--api-key` is what keeps it closed. Never drop it.

## Cell 5 -- keep the session busy and watch progress

Cells 2 and 4 return at once, so the notebook would look idle and Kaggle can stop an idle
session. Leave this cell running for the whole experiment (stop it with the square button
when the run is finished).

```python
while True:
    time.sleep(600)
    alive = vllm.poll() is None and tun.poll() is None
    stats = [l for l in open("/kaggle/working/vllm.log").read().splitlines() if "throughput" in l]
    print(time.strftime("%H:%M"), "server+tunnel alive" if alive else "!! server or tunnel DIED",
          "|", stats[-1][-170:] if stats else "no requests yet", flush=True)
```

## Cell 6 -- export the serving evidence (run AFTER the experiment, before stopping the session)

Everything in `/kaggle/working` is deleted when the session ends, and the vLLM log is the only
record of the server's settings, versions and errors. First stop cell 5 with the square button
(this stops only the progress loop; the server keeps running), then run:

```python
import os, subprocess, shutil, platform
ev = "/kaggle/working/evidence"; os.makedirs(ev, exist_ok=True)
open(f"{ev}/vllm_redacted.log", "w").write(
    open("/kaggle/working/vllm.log").read().replace(VLLM_KEY, "<redacted>"))
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
open(f"{ev}/environment.txt", "w").write(
    "python " + platform.python_version() + "\n\n" +
    sh("pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|triton|xformers|flashinfer|tokenizers|huggingface)'") + "\n" +
    sh("nvidia-smi") + "\n" + sh("cat /proc/driver/nvidia/version"))
assert VLLM_KEY not in open(f"{ev}/vllm_redacted.log").read() + open(f"{ev}/environment.txt").read()
shutil.make_archive("/kaggle/working/llama_serving_evidence", "zip", ev)
print("ready: /kaggle/working/llama_serving_evidence.zip")
```

Download it: right-hand panel -> **Output** (or the folder icon) -> `/kaggle/working` ->
`llama_serving_evidence.zip` -> three-dot menu -> **Download**. Also **File -> Download
notebook** (the `.ipynb` holds the exact commands; secrets are not stored in it). Put both in
the repo under `notes/evidence/llama-serving/` and tell Claude. Then stop the session.

## On your Mac

Once (after access is granted), from the repo root: log in and fetch only the tokenizer
files (~9 MB) so token counting works locally:

```
/opt/miniconda3/envs/agentprune/bin/hf auth login
/opt/miniconda3/envs/agentprune/bin/hf download meta-llama/Meta-Llama-3-8B-Instruct tokenizer.json tokenizer_config.json special_tokens_map.json config.json generation_config.json --local-dir Meta-Llama-3-8B-Instruct
```

Each session: put these two lines in `.env` at the repo root (not in chat, not in git):

```
LLAMA_BASE_URL="https://<the-trycloudflare-url>/v1"
LLAMA_API_KEY="<the VLLM_KEY value>"
```

Then tell Claude, who runs `./experiments/llama_smoke.sh`.

## If something fails

- **Attention-backend / compute-capability error at startup:** recent vLLM may not run
  on T4 (Turing). Send Claude the error from `vllm.log`; the fix is a pinned vLLM version
  or a different GPU (e.g. Colab L4).
- **NCCL / all-reduce error with 2 GPUs:** add `"--disable-custom-all-reduce"` to cell 2.
- **Out of memory:** add `"--gpu-memory-utilization", "0.92"` or `"--max-num-seqs", "32"`.
- **Session ends (12 h cap) or restarts:** the tunnel URL changes. Rerun cells 2 and 4
  and update `LLAMA_BASE_URL`. The driver skips finished tags and redoes partial ones.
- Keep the notebook tab open and cell 5 running.
