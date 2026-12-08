"""Wait for one dedicated endpoint, run the test set on it, then delete it.

  python run_endpoint.py <short> <run-name> <reasoning>
  e.g. python run_endpoint.py gemma4-31b gemma4-31b-ft off

A 3-sentence smoke test runs first; if it has API errors the endpoint is deleted and
nothing else runs. Then zero-shot and few-shot, 3 runs each. The endpoint is deleted
in every case (finally), so a crash cannot leave it billing.
"""
import json
import os
import re
import subprocess
import sys

from together_client import ROOT_DIR

sys.stdout.reconfigure(encoding="utf-8")
short, name, reasoning = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
model = json.load(open(os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")))[short]["v2_endpoint_name"]


def sh(args, cwd):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    return r.stdout + r.stderr


def ner(mode, run, limit=0):
    cmd = [sys.executable, "-X", "utf8", "run_llm_ner.py", "--backend", "together", "--model", model,
           "--name", name, "--mode", mode, "--split", "test", "--pin", "together/dedicated",
           "--reasoning", reasoning, "--run", str(run), "--workers", "20"]
    if limit:
        cmd += ["--limit", str(limit)]
    out = sh(cmd, SCRIPTS)
    f1 = re.search(r'"micro_f1": ([0-9.]+)', out)
    errs = re.search(r'"api_errors": (\d+)', out)
    tr = re.search(r'"truncated": (\d+)', out)
    jf = re.search(r'"json_failures": (\d+)', out)
    line = (f"{short} {mode} r{run}{' limit'+str(limit) if limit else ''}: f1={f1 and f1.group(1)} "
            f"api_errors={errs and errs.group(1)} json_fail={jf and jf.group(1)} trunc={tr and tr.group(1)}")
    print(line, flush=True)
    if not f1:
        print(out[-1500:], flush=True)
    return int(errs.group(1)) if errs else 999


try:
    print(sh([sys.executable, "ep2.py", "wait", short], HERE)[-300:], flush=True)
    if ner("zeroshot", 1, limit=3) == 0:
        for mode in ("zeroshot", "fewshot"):
            for run in (1, 2, 3):
                ner(mode, run)
    else:
        print("smoke test failed; skipping full runs", flush=True)
finally:
    print(sh([sys.executable, "ep2.py", "delete", short], HERE)[-400:], flush=True)
