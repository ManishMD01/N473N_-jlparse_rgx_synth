#!/usr/bin/env python
"""Fetch raw log samples from logpai/loghub and Grok patterns from logstash-patterns-core."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

LOGHUB = "https://github.com/logpai/loghub.git"
PATTERNS = "https://github.com/logstash-plugins/logstash-patterns-core.git"

DATASETS = ["Apache", "Linux", "Nginx", "HDFS", "Spark", "OpenSSH"]

def run(cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)

def fetch_loghub(dest: Path):
    if dest.exists():
        print(f"[skip] {dest} exists")
        return
    tmp = dest.parent / "_loghub_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    run(["git", "clone", "--depth", "1", LOGHUB, str(tmp)])
    dest.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        for p in tmp.rglob("*"):
            if p.is_file() and name.lower() in p.name.lower() and p.suffix in (".log", ".txt"):
                shutil.copy2(p, dest / p.name)
    shutil.rmtree(tmp)

def fetch_patterns(dest: Path):
    if dest.exists() and any(dest.iterdir()):
        print(f"[skip] {dest} exists")
        return
    tmp = dest.parent / "_patterns_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    run(["git", "clone", "--depth", "1", PATTERNS, str(tmp)])
    dest.mkdir(parents=True, exist_ok=True)
    for p in (tmp / "patterns").rglob("*"):
        if p.is_file():
            shutil.copy2(p, dest / p.name)
    shutil.rmtree(tmp)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--patterns-dir", default="data/grok_patterns")
    args = parser.parse_args()
    fetch_loghub(Path(args.raw_dir))
    fetch_patterns(Path(args.patterns_dir))
    print("Done.")

if __name__ == "__main__":
    main()
