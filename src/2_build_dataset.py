#!/usr/bin/env python
"""Build verified instruction-tuning dataset from raw logs."""

import argparse, json, re, os, random, signal
from pathlib import Path
from typing import List, Dict

TIMEOUT_MS = 50

def normalize(line: str) -> str:
    s = re.sub(r"\d+\.\d+\.\d+\.\d+", "<*>", line)
    s = re.sub(r"\b\d+\b", "<*>", s)
    s = re.sub(r"[0-9a-f]{8,}", "<*>", s)
    return re.sub(r"\s+", " ", s).strip()

def cluster_lines(lines: List[str], min_size=5, max_size=10):
    groups: Dict[str, List[str]] = {}
    for ln in lines:
        key = normalize(ln)
        groups.setdefault(key, []).append(ln)
    clusters = []
    for key, vals in groups.items():
        for i in range(0, len(vals), max_size):
            chunk = vals[i:i+max_size]
            if len(chunk) >= min_size:
                clusters.append(chunk)
            elif clusters and len(chunk) > 0:
                clusters[-1].extend(chunk)
    # ensure min size
    return [c for c in clusters if len(c) >= min_size]

def make_regex(line: str) -> str:
    # heuristic: capture common fields
    r = line
    r = re.sub(r"(\d+\.\d+\.\d+\.\d+)", r"(?P<ip>\1)", r)
    # generic: turn each token into named group loosely
    # Instead build a regex that matches literal with wildcards
    escaped = re.escape(line)
    # replace escaped numbers/ips placeholders back to groups
    escaped = re.sub(r"\\d\+\\.\\d\+\\.\\d\+\\.\\d\+", r"(?P<ip>\\S+)", escaped)
    escaped = re.sub(r"\\d+", r"(?P<num>\\d+)", escaped)
    return "^" + escaped + "$"

def verify_regex(pattern: str, lines: List[str]) -> bool:
    try:
        rx = re.compile(pattern)
    except re.error:
        return False
    for ln in lines:
        m = rx.match(ln)
        if not m:
            return False
        gd = m.groupdict()
        if not gd or any(v is None or v == "" for v in gd.values()):
            return False
    return True

def make_example(cluster: List[str]) -> Dict:
    first = cluster[0]
    rgx = make_regex(first)
    # attempt verification; if fails, skip
    if not verify_regex(rgx, cluster):
        return None
    obj = {"line": first, "fields": {}}
    try:
        m = re.compile(rgx).match(first)
        obj["fields"] = m.groupdict()
    except Exception:
        pass
    grok = "%{GREEDYDATA:message}"
    assistant = json.dumps({"json": obj, "regex": rgx, "grok": grok}, ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": "You are a log parser. Given log lines, output JSON, Python regex, and Grok pattern."},
            {"role": "user", "content": "Log lines:\n" + "\n".join(cluster)},
            {"role": "assistant", "content": assistant},
        ]
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-train", default="data/processed/train.jsonl")
    ap.add_argument("--out-val", default="data/processed/val.jsonl")
    args = ap.parse_args()

    lines = []
    for p in Path(args.raw_dir).rglob("*"):
        if p.is_file():
            try:
                for ln in p.read_text(errors="ignore").splitlines():
                    if ln.strip():
                        lines.append(ln.strip())
            except Exception:
                pass
    clusters = cluster_lines(lines)
    examples = []
    for c in clusters:
        ex = make_example(c)
        if ex:
            examples.append(ex)
    random.seed(42)
    random.shuffle(examples)
    split = int(0.9 * len(examples))
    train, val = examples[:split], examples[split:]
    Path(args.out_train).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_train, "w") as f:
        for e in train:
            f.write(json.dumps(e) + "\n")
    with open(args.out_val, "w") as f:
        for e in val:
            f.write(json.dumps(e) + "\n")
    print(f"train={len(train)} val={len(val)}")

if __name__ == "__main__":
    main()
