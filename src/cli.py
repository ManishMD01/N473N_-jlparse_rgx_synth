#!/usr/bin/env python
"""CLI: read log lines from stdin/file, generate regex via local GGUF model with self-correction."""
import argparse, json, re, sys
from pathlib import Path

def read_input(args):
    if args.file:
        return Path(args.file).read_text().splitlines()
    data = sys.stdin.read().splitlines()
    return [l for l in data if l.strip()]

def try_regex(pattern, lines):
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return False, f"re.error: {e}"
    for ln in lines:
        m = rx.match(ln)
        if not m:
            return False, f"no match: {ln}"
        gd = m.groupdict()
        if not gd or any(v is None or v == "" for v in gd.values()):
            return False, f"empty capture: {ln}"
    return True, "ok"

def build_prompt(lines, error=None, unmatched=None):
    base = "Log lines:\n" + "\n".join(lines) + "\nOutput JSON with keys: json, regex, grok."
    if error:
        base += f"\nPrevious attempt failed: {error}. Unmatched: {unmatched}. Fix the regex."
    return base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--file", default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    lines = read_input(args)
    if not lines:
        print("No input lines.", file=sys.stderr)
        sys.exit(1)

    from llama_cpp import Llama
    llm = Llama(model_path=args.model, n_ctx=2048, verbose=False)

    pattern = None
    last_error = None
    for attempt in range(args.max_retries + 1):
        prompt = build_prompt(lines, last_error)
        out = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=512)
        text = out["choices"][0]["message"]["content"]
        m = re.search(r'"regex"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if not m:
            last_error = "no regex found in output"
            continue
        pattern = m.group(1).encode().decode("unicode_escape")
        ok, err = try_regex(pattern, lines)
        if ok:
            # extract json and grok
            jm = re.search(r'"json"\s*:\s*(\{.*?\})', text, re.S)
            gm = re.search(r'"grok"\s*:\s*"([^"]*)"', text)
            print("JSON:", jm.group(1) if jm else "{}")
            print("Python Regex:", pattern)
            print("Grok:", gm.group(1) if gm else "")
            return
        last_error = err
        unmatched = [l for l in lines if not re.compile(pattern).match(l)] if False else None

    print("Failed after retries. Last error:", last_error, file=sys.stderr)
    sys.exit(1)

if __name__ == "__main__":
    main()
