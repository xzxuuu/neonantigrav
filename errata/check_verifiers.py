#!/usr/bin/env python3
"""
How often do the paper verifiers notice a wrong digit in a table?

    python3 errata/check_verifiers.py

Evidence for E16. Works on a temporary copy; the repository itself is only read.
"""
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
random.seed(0)

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp) / "repo"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".claude", "merged-review"))
    total = caught = 0
    for ver in sorted((work / "paper").glob("*/verify_paper_numbers.py")):
        clean = subprocess.run([sys.executable, "-B", str(ver)], capture_output=True)
        assert clean.returncode == 0, f"{ver.parent.name}: verifier already fails before any corruption"
    for paper in sorted(p for p in (work / "paper").iterdir() if p.is_dir()):
        tex = paper / "main.tex"
        original = tex.read_text()
        spans = []
        for table in re.finditer(r"\\midrule(.*?)\\bottomrule", original, re.S):
            for m in re.finditer(r"\d+\.\d+", table.group(1)):
                spans.append((table.start(1) + m.start(), table.start(1) + m.end()))
        picks = random.sample(spans, min(40, len(spans)))
        hits = 0
        for a, b in picks:
            value = original[a:b]
            wrong = str((int(value[0]) + 3) % 10) + value[1:]
            tex.write_text(original[:a] + wrong + original[b:])
            run = subprocess.run([sys.executable, "-B", str(paper / "verify_paper_numbers.py")], capture_output=True)
            hits += run.returncode != 0
        tex.write_text(original)
        print(f"  {paper.name:38s} detected {hits}/{len(picks)}")
        total += len(picks)
        caught += hits
    print(f"all papers: {caught}/{total} = {100 * caught / total:.0f}% of corrupted table digits detected")
    assert caught < total / 2
