"""Per-call and per-edge token instrumentation.

Writes newline-delimited JSON to $INSTRUMENT_DIR (default ./instrument_logs):

  calls.jsonl        one row per LLM call, counts reported by the server
  edges.jsonl        one row per contributing predecessor, rendered segment size
  prompt_build.jsonl one row per node execution, base vs full prompt size
  edges_error.jsonl  renderer failures, so silent gaps are visible

Call identity travels by contextvar. Node.async_execute sets the vars
immediately before asyncio.create_task, which snapshots the context, so
concurrently executing nodes each see their own values.
"""
import contextvars
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading

import tiktoken

CTX_QUESTION = contextvars.ContextVar("question_id", default=None)
CTX_ROUND = contextvars.ContextVar("round_idx", default=-1)
CTX_NODE_ID = contextvars.ContextVar("node_id", default=None)
CTX_NODE_NAME = contextvars.ContextVar("node_name", default=None)
CTX_ROLE = contextvars.ContextVar("role", default=None)
CTX_IS_DEC = contextvars.ContextVar("is_decision", default=False)
CTX_RUN_TAG = contextvars.ContextVar(
    "run_tag", default=os.path.basename(os.environ.get("INSTRUMENT_DIR", "").rstrip("/")) or "")

_lock = threading.Lock()
_handles = {}
_ENC = None
_manifest_done = False


def count_tokens(text):
    """Local token count, used only for the per-edge segment breakdown.

    The server's usage field stays authoritative for totals; this is for the
    relative split between senders, which the API does not report.
    """
    global _ENC
    if _ENC is None:
        model = os.environ.get("INSTRUMENT_MODEL", "gpt-4o-mini")
        try:
            _ENC = tiktoken.encoding_for_model(model)
        except KeyError:
            _ENC = tiktoken.get_encoding("o200k_base")
    return len(_ENC.encode(text or ""))


def qid(raw_inputs):
    """Stable id for a question, so rows can be grouped without a counter."""
    task = raw_inputs.get("task", "") if isinstance(raw_inputs, dict) else str(raw_inputs)
    return hashlib.sha1(task.encode("utf-8")).hexdigest()[:12]


# --- oracle compression -------------------------------------------------
# Stage-three test: force every edge to a fixed summary level, no learning,
# and measure what it costs. Controlled by COMPRESS so a run is a flag change
# rather than a code fork, and recorded in the manifest.
#   off    unchanged, full message
#   answer final non-empty line only        (most aggressive)
#   tail3  final three non-empty lines      (conclusion plus justification)
#   code   fenced code blocks only, prose stripped (for code tasks)

def compress_mode():
    return os.environ.get("COMPRESS", "off").lower()


def compress(text):
    """Return the reduced message. Falls back to the original when a rule
    cannot apply, so a policy never silently empties an edge."""
    mode = compress_mode()
    if mode == "off" or not isinstance(text, str) or not text.strip():
        return text
    lines = [x for x in text.strip().split("\n") if x.strip()]
    if mode == "answer":
        return lines[-1] if lines else text
    if mode == "tail3":
        return "\n".join(lines[-3:]) if lines else text
    if mode == "code":
        import re
        blocks = re.findall(r"```(?:[a-zA-Z]*)?\n(.*?)```", text, re.S)
        return "\n".join(b.strip() for b in blocks) if blocks else text
    return text


def _repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=_repo_root(),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _write_manifest(directory):
    """Provenance for one run. Written once, on the first logged row.

    Without this a log directory is unreadable a month later: you cannot tell
    which topology, model, dataset or code version produced it.
    """
    try:
        from AgentDropout.utils.globals import Time
        run_time = Time.instance().value
    except Exception:
        run_time = None
    pkgs = {}
    for name in ("openai", "torch", "tiktoken", "transformers"):
        try:
            pkgs[name] = __import__(name).__version__
        except Exception:
            pkgs[name] = None
    manifest = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_tag": CTX_RUN_TAG.get(),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in ("INSTRUMENT_DIR", "INSTRUMENT_MODEL", "PYTHONPATH",
                                            # experiment switches, so each run records its condition
                                            "TRAIN_BATCHES", "TRAIN_OFFSET", "FREEZE_LOGITS",
                                            "ZERO_REWARD", "SYNTHETIC_REWARD_EDGE", "NO_REG", "LOGIT_DUMP",
                                            "FIX_CODE_FENCE")},
        "compress_mode": compress_mode(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "repo_time_stamp": run_time,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
    }
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def log(stream, **row):
    row.setdefault("question_id", CTX_QUESTION.get())
    row.setdefault("round", CTX_ROUND.get())
    row.setdefault("run_tag", CTX_RUN_TAG.get())
    directory = os.environ.get("INSTRUMENT_DIR", "instrument_logs")
    global _manifest_done
    with _lock:
        if not _manifest_done:
            _manifest_done = True
            os.makedirs(directory, exist_ok=True)
            try:
                _write_manifest(directory)
            except Exception as exc:
                print(f"[instrument] manifest failed: {exc!r}")
        if stream not in _handles:
            os.makedirs(directory, exist_ok=True)
            _handles[stream] = open(
                os.path.join(directory, f"{stream}.jsonl"), "a", encoding="utf-8"
            )
        _handles[stream].write(json.dumps(row, ensure_ascii=False) + "\n")
        _handles[stream].flush()


# ---------------------------------------------------------------------------
# Learner-audit hooks, 4 October 2026.
# Both are no-ops unless their environment variable is set, so default
# behaviour of every script is unchanged.
# ---------------------------------------------------------------------------

def _tolist(t):
    try:
        if hasattr(t, "parameters"):          # torch.nn.ParameterList (diff mode)
            return [p.detach().cpu().tolist() for p in t]
        return t.detach().cpu().tolist()
    except Exception:
        return None


def dump_logits(graph, phase, batch, utilities):
    """Append one row of learner state after an optimizer step.

    Active only when LOGIT_DUMP is set. Writes to $INSTRUMENT_DIR/logits.jsonl.
    Records every logit/mask tensor the graph carries plus the batch's rewards,
    so the trajectory of each edge's dial can be reconstructed afterwards.
    """
    if not os.environ.get("LOGIT_DUMP"):
        return
    row = {
        "phase": phase,
        "batch": int(batch),
        "utilities": [float(u) for u in utilities],
        "mean_reward": float(sum(utilities)) / max(len(utilities), 1),
        "synthetic_reward_edge": os.environ.get("SYNTHETIC_REWARD_EDGE"),
        "zero_reward": bool(os.environ.get("ZERO_REWARD")),
    }
    for name in ("spatial_logits", "temporal_logits",
                 "spatial_logits_1", "temporal_logits_1",
                 "spatial_masks", "temporal_masks"):
        if hasattr(graph, name):
            row[name] = _tolist(getattr(graph, name))
    row["potential_spatial_edges"] = getattr(graph, "potential_spatial_edges", None)
    row["potential_temporal_edges"] = getattr(graph, "potential_temporal_edges", None)
    log("logits", **row)


def synthetic_utility(realized_graph, is_solved):
    """Positive control for the learner.

    Active only when SYNTHETIC_REWARD_EDGE=k is set. Returns 1.0 iff potential
    spatial edge k was materialised in the final round of this question's graph,
    else 0.0 -- a reward that depends on exactly one edge and nothing else.
    If the optimizer can learn at all, logit k should climb and the rest stay put.
    Otherwise returns is_solved unchanged.
    """
    if os.environ.get("ZERO_REWARD"):
        return 0.0          # regularizer-only control: REINFORCE term vanishes, add_loss alone drives the step
    k = os.environ.get("SYNTHETIC_REWARD_EDGE")
    if k is None:
        return is_solved
    out_id, in_id = realized_graph.potential_spatial_edges[int(k)]
    out_node = realized_graph.find_node(out_id)
    in_node = realized_graph.find_node(in_id)
    return 1.0 if in_node in out_node.spatial_successors else 0.0
