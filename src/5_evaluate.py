#!/usr/bin/env python
"""Evaluate model on val.jsonl."""
import argparse, json, re
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/log2regex-1.5b-q4_k_m.gguf")
    ap.add_argument("--val", default="data/processed/val.jsonl")
    args = ap.parse_args()

    from llama_cpp import Llama
    llm = Llama(model_path=args.model, n_ctx=2048, verbose=False)

    total = 0
    compiled = 0
    matched = 0
    for line in Path(args.val).read_text().splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        total += 1
        user = next(m["content"] for m in ex["messages"] if m["role"] == "user")
        out = llm.create_chat_completion(messages=[{"role": "user", "content": user}], max_tokens=512)
        text = out["choices"][0]["message"]["content"]
        # extract regex
        m = re.search(r'"regex"\s*:\s*"([^"]+)"', text)
        if not m:
            continue
        pat = m.group(1)
        try:
            rx = re.compile(pat)
            compiled += 1
        except re.error:
            continue
        # check match on original lines
        lines = [l for l in user.splitlines() if l.strip() and not l.startswith("Log lines:")]
        ok = all(rx.match(l) for l in lines)
        if ok:
            matched += 1

    print(f"Compilation Rate: {100*compiled/max(total,1):.2f}%")
    print(f"Execution Match Accuracy: {100*matched/max(total,1):.2f}%")

if __name__ == "__main__":
    main()
