"""Print the model/adapter object names of each fine-tuning job (what v2 endpoints deploy)."""
import json
import os
import sys

from together_client import ROOT_DIR, client

sys.stdout.reconfigure(encoding="utf-8")
jobs = json.load(open(os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")))
c = client()
for short, j in jobs.items():
    if short.startswith("_") or "job_id" not in j:
        continue
    d = c.fine_tuning.retrieve(j["job_id"]).model_dump()
    print(short, d.get("status"))
    for k, v in sorted(d.items()):
        if any(s in k for s in ("object", "output", "adapter", "model")) and v:
            print("   ", k, "=", v)
