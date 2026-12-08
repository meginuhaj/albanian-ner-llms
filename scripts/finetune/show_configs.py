"""Show the serving configs (GPU, precision) a model can be deployed with.

  python show_configs.py <model name or ml_ id> [...]
"""
import json
import os
import subprocess
import sys

from together_client import api_key

sys.stdout.reconfigure(encoding="utf-8")
env = dict(os.environ, TOGETHER_API_KEY=api_key(), PYTHONIOENCODING="utf-8")
for m in sys.argv[1:]:
    out = subprocess.run(["tg", "models", "configs", m, "--json"], env=env, capture_output=True,
                         text=True, encoding="utf-8").stdout
    d = json.loads(out)
    items = d.get("data", d) if isinstance(d, dict) else d
    for c in items:
        rest = {k: v for k, v in c.items() if k not in ("createdAt", "updatedAt", "etag")}
        print(m, "|", json.dumps(rest)[:900])
        print()
