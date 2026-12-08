"""Print the event log of one fine-tuning job (queue position, training and eval losses)."""
import json
import os
import sys

from together_client import ROOT_DIR, client

sys.stdout.reconfigure(encoding="utf-8")
short = sys.argv[1]
jobs = json.load(open(os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")))
ev = client().fine_tuning.list_events(jobs[short]["job_id"])
for e in getattr(ev, "data", ev):
    d = e.model_dump() if hasattr(e, "model_dump") else dict(e)
    print(d.get("created_at"), "|", d.get("type"), "|", (d.get("message") or "")[:160])
