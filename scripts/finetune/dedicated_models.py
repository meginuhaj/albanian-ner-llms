"""Summarise which models can go on a dedicated endpoint, with their GPU profiles.

  python dedicated_models.py gemma-4 gpt-oss
"""
import json
import os
import subprocess
import sys

from together_client import api_key

sys.stdout.reconfigure(encoding="utf-8")
env = dict(os.environ, TOGETHER_API_KEY=api_key(), PYTHONIOENCODING="utf-8")
for term in sys.argv[1:]:
    out = subprocess.run(["tg", "models", "public", "--product", "dedicated", "--search", term, "--json"],
                         env=env, capture_output=True, text=True, encoding="utf-8").stdout
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        print(term, "-> could not parse:", out[:300])
        continue
    items = data.get("data", data) if isinstance(data, dict) else data
    for m in items:
        name = m.get("name") or m.get("displayName") or m.get("slug") or m.get("id")
        keys = [k for k in m if k not in ("deploymentProfiles",)]
        print("MODEL", name, "|", {k: m[k] for k in keys if isinstance(m[k], str) and k not in ("createdAt", "updatedAt")})
        for p in m.get("deploymentProfiles", []):
            print("   ", p.get("gpuType"), "x", p.get("gpuCount"), p.get("quantization"),
                  p.get("certifiedConfigRevisionId"), p.get("pricing") or p.get("price") or "")
