"""Dedicated endpoints, v2 API (Together retired v1 creation in late 2026).

  python ep2.py record <short> <deploy_output.json>   # store endpoint/deployment ids in jobs.json
  python ep2.py wait   <short>                        # poll until DEPLOYMENT_STATE_READY
  python ep2.py status <short>
  python ep2.py delete <short>                        # stop, delete deployment and endpoint, log minutes

Deploying is done with the CLI, e.g. for a fine-tune (adapter merged into its base):
  python tg.py endpoints deploy <adapter_name> --endpoint albner-<short>-ft --merge \
      --config <cr_...> --min-replicas 1 --max-replicas 1 --inactive-timeout 30 \
      --project <proj_...> --non-interactive --json > ../../logs/finetune/deploy_<short>.json
Billing is per minute per ready replica; delete as soon as the runs are done.
"""
import json
import os
import subprocess
import sys
import time

from together_client import ROOT_DIR, api_key

sys.stdout.reconfigure(encoding="utf-8")
ENV = dict(os.environ, TOGETHER_API_KEY=api_key(), PYTHONIOENCODING="utf-8")
jobs_path = os.path.join(ROOT_DIR, "logs", "finetune", "jobs.json")
jobs = json.load(open(jobs_path))
action, short = sys.argv[1], sys.argv[2]
j = jobs.setdefault(short, {})


def save():
    json.dump(jobs, open(jobs_path, "w"), indent=2)


def tg(*args):
    r = subprocess.run(["tg", *args, "--json"], env=ENV, capture_output=True, text=True, encoding="utf-8")
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"_raw": (r.stdout + r.stderr)[-800:]}


def dep_state():
    d = tg("endpoints", "get", j["v2_deployment_id"])
    d = d.get("deployment", d)
    st = d.get("status", {}) if isinstance(d.get("status"), dict) else {}
    return st.get("state", str(d)[:300]), st.get("message", ""), d


if action == "record":
    out = json.load(open(sys.argv[3], encoding="utf-8"))
    j["v2_endpoint_id"] = out["endpoint"]["id"]
    j["v2_endpoint_name"] = out["endpoint"]["name"]
    j["v2_deployment_id"] = out["deployment"]["id"]
    j["v2_hardware"] = out["deployment"].get("hardware")
    j["v2_created"] = time.time()
    save()
    print("recorded", j["v2_endpoint_name"], j["v2_deployment_id"])
elif action == "wait":
    for _ in range(180):
        s, msg, _d = dep_state()
        print(time.strftime("%H:%M:%S"), s, msg, flush=True)
        if s.endswith("READY"):
            j["v2_ready"] = time.time()
            save()
            print("ready; model name for requests:", j["v2_endpoint_name"])
            break
        if s.endswith("FAILED") or s.endswith("STOPPED"):
            print("not usable:", _d)
            break
        time.sleep(20)
elif action == "status":
    print(dep_state()[:2])
elif action == "delete":
    print(tg("endpoints", "update", j["v2_deployment_id"], "--min-replicas", "0", "--max-replicas", "0",
             "--project", j.get("v2_project", "proj_CPqaHXxuyd7moMawsXGfv"), "--non-interactive"))
    # The endpoint can only be removed once the deployment has finished stopping.
    for _ in range(30):
        s = dep_state()[0]
        if s.endswith("STOPPED") or s.endswith("FAILED") or "not" in s.lower():
            break
        time.sleep(10)
    print(tg("endpoints", "rm", j["v2_endpoint_id"], "--force",
             "--project", j.get("v2_project", "proj_CPqaHXxuyd7moMawsXGfv"), "--non-interactive"))
    now = time.time()
    j["v2_minutes_total"] = round((now - j["v2_created"]) / 60, 1)
    if j.get("v2_ready"):
        j["v2_minutes_ready"] = round((now - j["v2_ready"]) / 60, 1)
    j["v2_deleted"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("deleted; minutes total", j["v2_minutes_total"], "ready", j.get("v2_minutes_ready"))
