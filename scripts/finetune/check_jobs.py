"""Print the status of the fine-tuning jobs in logs/finetune/jobs.json.

Exit code 0 when every job has finished (completed, error, cancelled), 1 otherwise,
so a shell loop can wait on it.
"""
import json
import os
import sys

from together_client import ROOT_DIR, client

sys.stdout.reconfigure(encoding="utf-8")
c = client()
jobs_path = os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")
jobs = json.load(open(jobs_path))
done = True
for short, j in jobs.items():
    if short.startswith("_") or "job_id" not in j:
        continue
    r = c.fine_tuning.retrieve(j["job_id"])
    d = r.model_dump() if hasattr(r, "model_dump") else dict(r)
    status = str(d.get("status")).split(".")[-1].lower()
    j["status"] = status
    j["output_name"] = d.get("output_name") or d.get("x_model_output_name")
    j["total_price"] = d.get("total_price")
    j["train_tokens"] = d.get("token_count") or d.get("total_tokens")
    print(f"{short:12s} {status:12s} output={j['output_name']} price={j['total_price']} tokens={j['train_tokens']}")
    if status not in ("completed", "error", "cancelled", "user_error"):
        done = False
json.dump(jobs, open(jobs_path, "w"), indent=2)
sys.exit(0 if done else 1)
