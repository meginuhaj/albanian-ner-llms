"""Free check: which dedicated-endpoint hardware Together offers for each base model, and its price."""
import json
import sys

from together_client import MODELS, client

sys.stdout.reconfigure(encoding="utf-8")
c = client()
for short, model in MODELS.items():
    try:
        hw = c.endpoints.list_hardware(model=model)
        items = getattr(hw, "data", hw)
        print(f"== {short} ({model}): {len(items)} hardware options")
        for h in items:
            d = h.model_dump() if hasattr(h, "model_dump") else dict(h)
            price = d.get("pricing") or {}
            avail = (d.get("availability") or {}).get("status")
            print("  ", d.get("id"), "| cents/min:", price.get("cents_per_minute"), "| availability:", avail)
    except Exception as e:
        print(f"== {short} ({model}): ERROR {type(e).__name__}: {str(e)[:200]}")
