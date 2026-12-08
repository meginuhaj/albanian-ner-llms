"""Save the hyperparameters Together actually used for each fine-tuning job.

Only lora, n_epochs and n_evals were set in start_jobs.py; everything else is Together's
default, so it is read back from the job record. Output: logs/finetune/hyperparams.json.
"""
import json
import os
import sys

from together_client import ROOT_DIR, client

sys.stdout.reconfigure(encoding="utf-8")
jobs = json.load(open(os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")))
KEYS = ("model", "status", "n_epochs", "n_checkpoints", "n_evals", "batch_size", "learning_rate",
        "lr_scheduler", "warmup_ratio", "max_grad_norm", "weight_decay", "training_type",
        "train_on_inputs", "training_method", "total_price", "token_count", "epochs_completed")
out = {}
c = client()
for short, j in jobs.items():
    if "job_id" not in j:
        continue
    d = c.fine_tuning.retrieve(j["job_id"]).model_dump()
    out[short] = {"job_id": j["job_id"], **{k: d.get(k) for k in KEYS}}
    print(short, json.dumps(out[short], default=str))
json.dump(out, open(os.path.join(ROOT_DIR, "logs", "finetune", "hyperparams.json"), "w"), indent=2, default=str)
