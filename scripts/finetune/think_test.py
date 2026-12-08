"""Check whether a Gemma endpoint thinks, and whether a request flag turns it off.

  python think_test.py <endpoint-name>
"""
import sys

from openai import OpenAI

from together_client import api_key

sys.stdout.reconfigure(encoding="utf-8")
c = OpenAI(api_key=api_key(), base_url="https://api-inference.together.ai/v1")
msgs = [{"role": "system", "content": "Return the named entities as a JSON list."},
        {"role": "user", "content": "Edi Rama takoi në Tiranë me përfaqësues të Bashkimit Evropian."}]
for label, extra in [("default", {}),
                     ("enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
                     ("reasoning_effort=none", {"reasoning_effort": "none"})]:
    try:
        r = c.chat.completions.create(model=sys.argv[1], messages=msgs, temperature=0, max_tokens=600,
                                      extra_body=extra, timeout=120)
        m = r.choices[0].message.model_dump()
        hidden = m.get("reasoning") or m.get("reasoning_content") or ""
        print(f"{label}: finish={r.choices[0].finish_reason} tokens={r.usage.completion_tokens} "
              f"hidden_reasoning_chars={len(hidden)} content={(m.get('content') or '')[:150]!r}")
    except Exception as e:
        print(label, "ERROR", str(e)[:300])
