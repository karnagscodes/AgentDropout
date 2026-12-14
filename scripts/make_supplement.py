#!/usr/bin/env python3
"""Build the anonymous supplementary material for double-blind review.

    python3 scripts/make_supplement.py            # writes dist/supplementary_code.zip and dist/supplementary_data.zip
    python3 scripts/make_supplement.py --no-data  # code zip only (fast)
    python3 scripts/make_supplement.py --code-only  # code zip without any notes (README-code.md as README)

What goes in (rooted at supplement/ in both zips, so unzipping both into one folder merges them):
  code zip : AgentDropout/, experiments/, analysis/, datasets/, requirements*.txt, template.env,
             notes 03/05/07/10 (codebase defects, instrumentation, voting, learner audit and its
             pre-registrations), notes/evidence/llama-serving, CHANGES_FROM_UPSTREAM.diff, README.md
  data zip : instrument_logs/ and result/ (every run, incl. failed/superseded ones the paper discloses)
What stays out: .git, the other notes (personal planning, reviews, handoffs), paper/, the local
tokenizer copy, caches, backups, .env.

Anonymisation: absolute home paths are replaced with <repo>; manifest.json fields that point back
to the public fork (cwd, git_commit, git_branch) are redacted. Every staged text file is then
audited against identifying patterns and this repository's own commit hashes; the build fails on
any hit. Zip entries carry a fixed timestamp so rebuilds are byte-identical.
"""
import argparse, json, os, re, shutil, subprocess, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
STAGE = os.path.join(DIST, "supplement")
HOME = os.path.expanduser("~")

CODE = ["AgentDropout", "experiments", "analysis", "datasets",
        "requirements.txt", "requirements-min.txt", "template.env"]
NOTES = ["notes/03-codebase-findings.md", "notes/05-instrumentation.md",
         "notes/07-voting-and-variance.md", "notes/10-learner-audit.md",
         "notes/evidence/llama-serving"]
DATA = ["instrument_logs", "result"]
# --code-only also leaves out the Kaggle serving walkthrough, which is written as a personal note.
CODE_ONLY_SKIP = {"experiments/llama_serve_kaggle.md"}

SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
SKIP_FILE = re.compile(r"(\.pyc|\.DS_Store|\.bak\w*|~|\.swp)$")
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".stdout", ".log", ".env", ".diff", ""}

# Case-insensitive identity patterns. "Georgia" alone is a name in GSM8K questions, so only the
# institution is matched.
FORBIDDEN = re.compile(
    r"karthik|nagesh|karnags|karthikshug|omscs|cs ?8903|gatech|georgia tech|georgia institute"
    r"|/Users/(?!<user>)|108\.48\.250\.104|trycloudflare\.com/|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}",
    re.I)
REDACTED = "<redacted-for-review>"


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True, text=True).stdout


def scrub_text(s):
    s = s.replace(ROOT, "<repo>").replace(HOME, "/Users/<user>")
    return re.sub(r"/Users/(?!<user>)[^/\s\"']+", "/Users/<user>", s)


def scrub_manifest(s):
    m = json.loads(s)
    m["cwd"] = "<repo>"
    for k in ("git_commit", "git_branch"):
        if k in m:
            m[k] = REDACTED
    return scrub_text(json.dumps(m, indent=2)) + "\n"


def copy_tree(rel, skip=()):
    src = os.path.join(ROOT, rel)
    if not os.path.exists(src):
        sys.exit(f"missing: {rel}")
    walk = [(os.path.dirname(src), [], [os.path.basename(src)])] if os.path.isfile(src) else os.walk(src)
    n = 0
    for d, dirs, files in walk:
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if SKIP_FILE.search(f):
                continue
            s = os.path.join(d, f)
            if os.path.relpath(s, ROOT) in skip:
                continue
            dst = os.path.join(STAGE, os.path.relpath(s, ROOT))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.splitext(f)[1] in TEXT_EXT:
                with open(s, encoding="utf-8", errors="surrogateescape") as fh:
                    t = fh.read()
                t = scrub_manifest(t) if f == "manifest.json" else scrub_text(t)
                with open(dst, "w", encoding="utf-8", errors="surrogateescape") as fh:
                    fh.write(t)
            else:
                shutil.copyfile(s, dst)
            n += 1
    return n


def upstream_diff(skip=()):
    """Our changes to the upstream codebase, without blob hashes (index lines)."""
    d = git("diff", "upstream/main", "HEAD", "--", "AgentDropout", "experiments", "datasets",
            "requirements-min.txt", ":(exclude)*.pyc", ":(exclude)*__pycache__*",
            *(f":(exclude){x}" for x in sorted(skip)))
    d = "\n".join(l for l in d.splitlines() if not l.startswith("index ")) + "\n"
    with open(os.path.join(STAGE, "CHANGES_FROM_UPSTREAM.diff"), "w") as fh:
        fh.write(scrub_text(d))


def audit(paths):
    """Fail on identity patterns, or on any full or >=7-char prefix of this fork's own commits
    (searched in code and notes only: data files are full of 12-hex question ids)."""
    fork = git("rev-list", "HEAD", "^upstream/main").split()
    hexword = re.compile(r"\b[0-9a-f]{7,40}\b")
    hits = []
    for top in paths:
        for d, _, files in os.walk(os.path.join(STAGE, top)) if os.path.isdir(os.path.join(STAGE, top)) \
                else [(STAGE, [], [top])]:
            for f in files:
                p = os.path.join(d, f)
                if os.path.splitext(f)[1] not in TEXT_EXT:
                    continue
                t = open(p, encoding="utf-8", errors="replace").read()
                for m in FORBIDDEN.finditer(t):
                    hits.append((p, m.group(0)))
                if top not in DATA:
                    for w in set(hexword.findall(t)):
                        if any(c.startswith(w) for c in fork):
                            hits.append((p, "fork commit " + w))
    for p, h in hits[:30]:
        print(f"  AUDIT HIT {os.path.relpath(p, STAGE)}: {h}")
    if hits:
        sys.exit(f"audit failed: {len(hits)} hit(s); nothing zipped")


def make_zip(name, tops):
    out = os.path.join(DIST, name)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for top in tops:
            base = os.path.join(STAGE, top)
            files = [base] if os.path.isfile(base) else \
                sorted(os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs)
            for p in files:
                info = zipfile.ZipInfo("supplement/" + os.path.relpath(p, STAGE), (1980, 1, 1, 0, 0, 0))
                info.external_attr = (0o755 if os.access(p, os.X_OK) else 0o644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(p, "rb") as fh:
                    z.writestr(info, fh.read(), compresslevel=9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-data", action="store_true", help="skip instrument_logs/ and result/")
    ap.add_argument("--code-only", action="store_true",
                    help="code zip only, with no notes and README-code.md as the README")
    a = ap.parse_args()
    notes = [] if a.code_only else NOTES
    skip = CODE_ONLY_SKIP if a.code_only else set()
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)

    for rel in CODE + notes:
        print(f"  {rel}: {copy_tree(rel, skip)} files")
    readme = "README-code.md" if a.code_only else "README.md"
    shutil.copyfile(os.path.join(ROOT, "supplement", readme), os.path.join(STAGE, "README.md"))
    upstream_diff(skip)
    code_tops = list(CODE) + (["notes"] if notes else []) + ["README.md", "CHANGES_FROM_UPSTREAM.diff"]
    data_tops = []
    if not (a.no_data or a.code_only):
        for rel in DATA:
            print(f"  {rel}: {copy_tree(rel)} files")
        data_tops = DATA

    audit(code_tops + data_tops)
    print("audit clean")
    for name, tops in (("supplementary_code.zip", code_tops), ("supplementary_data.zip", data_tops)):
        if tops:
            p = make_zip(name, tops)
            print(f"  {os.path.relpath(p, ROOT)}: {os.path.getsize(p) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
