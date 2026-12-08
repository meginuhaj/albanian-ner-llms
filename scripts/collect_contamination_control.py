"""Collect the control sentences for the contamination probe (RQ5).

AlbNER's sentences come from Albanian Wikipedia, so the control is Albanian Wikipedia
text that no model in the study can have seen: articles created in the main namespace
on or after 1 October 2026, after the newest model's release (Mistral Large 4,
September 2026).

Filters:
  - created in the main namespace on or after CUTOFF (creation log, so pages moved in
    from drafts or user space are left out), and still existing;
  - not created by a bot account, not a redirect, not a disambiguation page;
  - no deletion of the same title logged before CUTOFF (an older version could be in
    training data);
  - first revision on or after CUTOFF.
Sentences are taken from each article's current plain text and kept if they look like
AlbNER sentences: 10 to 35 tokens, ending in a full stop, with at least one capitalised
word after the first (a likely entity), at least one common Albanian function word, and
no brackets, digits-only lists or line breaks. At most 2 per article; then 100 are drawn
at random (seed 42).

Output: data/contamination/control_sqwiki.jsonl, one sentence per line, with the
article title, page id, creation time, creator and the revision the text came from
(Wikipedia text, CC BY-SA 4.0).

Usage, from inside scripts/:  python collect_contamination_control.py
"""
import json, os, random, re, time
import requests

API = "https://sq.wikipedia.org/w/api.php"
CUTOFF = "2026-10-01T00:00:00Z"
N_SENTENCES, PER_ARTICLE, SEED = 100, 2, 42
OUT = "../data/contamination/control_sqwiki.jsonl"
S = requests.Session()
S.headers["User-Agent"] = "albner-research-script/1.0 (academic NER evaluation)"
FUNCTION_WORDS = {"është", "në", "dhe", "e", "i", "të", "u", "me", "nga", "për", "që", "ishte", "së", "një"}


_last = [0.0]


def get(**params):
    """One API request, throttled to 1 per second (MediaWiki etiquette for
    unauthenticated clients), retrying HTTP 429 and 5xx with backoff and honouring
    Retry-After. Fails loudly rather than skipping a page."""
    params.update(format="json", formatversion=2)
    for attempt in range(8):
        wait = 1.0 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = S.get(API, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 0) or 0) or min(60, 5 * 2 ** attempt))
            continue
        break
    r.raise_for_status()
    raise RuntimeError(f"API request failed after retries: {r.status_code}")


def creations():
    params = dict(action="query", list="logevents", letype="create", lenamespace=0,
                  lestart=CUTOFF, ledir="newer", lelimit=500, leprop="title|ids|timestamp|user")
    while True:
        d = get(**params)
        yield from d["query"]["logevents"]
        if "continue" not in d:
            return
        params.update(d["continue"])


def bot_users(names):
    bots = set()
    names = sorted(names)
    for i in range(0, len(names), 50):
        d = get(action="query", list="users", ususers="|".join(names[i:i + 50]), usprop="groups")
        for u in d["query"]["users"]:
            if "bot" in u.get("groups", []) or re.search(r"bot\b", u["name"], re.I):
                bots.add(u["name"])
    return bots


def deleted_before_cutoff(title):
    d = get(action="query", list="logevents", letype="delete", letitle=title,
            leend=CUTOFF, lelimit=1)
    return bool(d["query"]["logevents"])


def tokens(sentence):
    return re.findall(r"\w+(?:[-'’]\w+)*|[^\w\s]", sentence)


def good_sentence(s):
    if "\n" in s or re.search(r"[()\[\]{}=|•:;\"“”„]", s) or not s.endswith("."):
        return False
    toks = tokens(s)
    words = [t for t in toks if t[0].isalpha()]
    if not 10 <= len(toks) <= 35 or len(words) < 0.7 * (len(toks) - 1):
        return False
    if not any(t[0].isupper() for t in words[1:]):
        return False
    return any(t.lower() in FUNCTION_WORDS for t in words)


def split_sentences(text):
    text = re.sub(r"\s+", " ", text)
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÇË])", text)]


def main():
    events = [e for e in creations() if e.get("pageid")]
    print(f"{len(events)} main-namespace pages created since {CUTOFF} and still existing")
    bots = bot_users({e["user"] for e in events if e.get("user")})
    events = [e for e in events if e.get("user") not in bots]
    print(f"{len(events)} after removing {len(bots)} bot accounts")

    rng = random.Random(SEED)
    order = sorted(events, key=lambda e: e["pageid"])
    rng.shuffle(order)
    picked, examined, skipped = [], 0, {}
    for e in order:
        if len(picked) >= N_SENTENCES:
            break
        examined += 1
        # Whole-article extracts come one page per request.
        p = get(action="query", pageids=e["pageid"], prop="info|pageprops|extracts|revisions",
                explaintext=1, rvprop="ids|timestamp", ppprop="disambiguation")["query"]["pages"][0]
        reason = None
        if p.get("missing"):
            reason = "missing"
        elif p.get("redirect"):
            reason = "redirect"
        elif "disambiguation" in p.get("pageprops", {}):
            reason = "disambiguation"
        sents = [] if reason else [s for line in p.get("extract", "").split("\n")
                                   if line and not line.startswith("=")
                                   for s in split_sentences(line) if good_sentence(s)]
        if not reason and not sents:
            reason = "no usable sentence"
        if not reason:
            first = get(action="query", pageids=e["pageid"], prop="revisions", rvdir="newer",
                        rvlimit=1, rvprop="timestamp")["query"]["pages"][0]["revisions"][0]["timestamp"]
            if first < CUTOFF:
                reason = "older first revision"
            elif deleted_before_cutoff(p["title"]):
                reason = "deleted before cutoff"
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        for s in rng.sample(sents, min(PER_ARTICLE, len(sents))):
            picked.append({"id": f"ctrl{len(picked):03d}", "sentence": s, "tokens": tokens(s),
                           "title": p["title"], "pageid": e["pageid"], "created": e["timestamp"],
                           "creator": e["user"], "revid": p["revisions"][0]["revid"],
                           "first_revision": first})
    picked = picked[:N_SENTENCES]
    print(f"examined {examined} articles; skipped: {skipped}")
    if len(picked) < N_SENTENCES:
        print(f"WARNING: only {len(picked)} sentences found; the cutoff was not loosened.")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for x in picked:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lens = sorted(len(x["tokens"]) for x in picked)
    print(f"wrote {len(picked)} sentences from {len({x['pageid'] for x in picked})} articles to {OUT}; "
          f"tokens per sentence median {lens[len(lens) // 2]}, range {lens[0]}-{lens[-1]}")


if __name__ == "__main__":
    main()
