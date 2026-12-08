"""Build the positive control for the contamination probe (RQ5).

The probe can only support "no sign of contamination" if it can detect memorised
Albanian text at all. The positive control is text every model has almost certainly
seen many times: the Albanian (Tosk) translation of the Universal Declaration of Human
Rights, from the UDHR in Unicode corpus, which is widely mirrored and included in
multilingual training corpora. The UN text may be freely reproduced.

Source file: https://raw.githubusercontent.com/eric-muller/udhr/master/data/udhr/udhr_als.xml
(downloaded separately; pass its path). Sentences come from the preamble and the 30
articles (not the editorial note), split at full stops and semicolons, and are kept if
they have 8 to 40 tokens. All are kept, in document order.

Output: data/contamination/positive_udhr.jsonl, in the control file's format.

Usage, from inside scripts/:  python build_positive_control.py /path/to/udhr_als.xml
"""
import json, os, re, sys
import xml.etree.ElementTree as ET

SRC_URL = "https://raw.githubusercontent.com/eric-muller/udhr/master/data/udhr/udhr_als.xml"
OUT = "../data/contamination/positive_udhr.jsonl"
NS = {"u": "http://efele.net/udhr"}


def tokens(sentence):
    return re.findall(r"\w+(?:[-'’]\w+)*|[^\w\s]", sentence)


def main(path):
    root = ET.parse(path).getroot()
    paras = []
    for sec in [root.find("u:preamble", NS)] + root.findall("u:article", NS):
        for el in sec.iter():
            if el.tag.endswith("para") and el.text:
                paras.append((sec.get("number") or "preamble", " ".join(el.text.split())))
    out = []
    for where, p in paras:
        for s in re.split(r"(?<=[.;])\s+", p):
            s = s.strip()
            if s and 8 <= len(tokens(s)) <= 40:
                out.append({"id": f"pos{len(out):03d}", "sentence": s, "tokens": tokens(s),
                            "section": where, "source": SRC_URL})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lens = sorted(len(x["tokens"]) for x in out)
    print(f"wrote {len(out)} sentences to {OUT}; tokens median {lens[len(lens) // 2]}, range {lens[0]}-{lens[-1]}")


if __name__ == "__main__":
    main(sys.argv[1])
