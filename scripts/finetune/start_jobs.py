"""Upload the train/dev files once and start one LoRA job per model.

Settings are the same for every model: LoRA, 3 epochs, Together's default learning
rate and LoRA size, dev set as validation (3 evaluations). Job IDs are saved to
logs/finetune/jobs.json.

Usage (from scripts/finetune/):  python start_jobs.py gemma4-31b gptoss120b gptoss20b
"""
import json
import os
import sys
import time

from together_client import MODELS, ROOT_DIR, client

sys.stdout.reconfigure(encoding="utf-8")
c = client()
data = os.path.join(ROOT_DIR, "data", "finetune")
logdir = os.path.join(ROOT_DIR, "logs", "finetune")
os.makedirs(logdir, exist_ok=True)
jobs_path = os.path.join(logdir, "jobs.json")
jobs = json.load(open(jobs_path)) if os.path.exists(jobs_path) else {}

files = jobs.get("_files")
if not files:
    files = {}
    for split in ("train", "dev"):
        f = c.files.upload(file=os.path.join(data, f"{split}_zeroshot.jsonl"), purpose="fine-tune", check=True)
        files[split] = f.id
        print("uploaded", split, f.id)
    jobs["_files"] = files

for short in sys.argv[1:]:
    if short in jobs:
        print(short, "already started:", jobs[short]["job_id"])
        continue
    job = c.fine_tuning.create(
        model=MODELS[short],
        training_file=files["train"],
        validation_file=files["dev"],
        n_evals=3,
        n_epochs=3,
        lora=True,
        suffix=f"albner-{short}",
    )
    jobs[short] = {"job_id": job.id, "model": MODELS[short], "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "settings": {"lora": True, "n_epochs": 3, "n_evals": 3}}
    print(short, "started:", job.id, getattr(job, "status", ""))
    json.dump(jobs, open(jobs_path, "w"), indent=2)

json.dump(jobs, open(jobs_path, "w"), indent=2)
