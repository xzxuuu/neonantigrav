#!/usr/bin/env python3
"""
Compare numbers in the manuscripts' tables with specific values in saved result files.

    python3 -B errata/check_paper_tables.py            # check
    python3 -B errata/check_paper_tables.py --repin    # rewrite the map after reviewing a change

errata/paper_table_map.json records, for a table number, the JSON file and path it
was matched to. The check recomputes the printed number from that value, so a
changed digit in main.tex or a changed result file fails. Unlike the per-paper
verifiers, a number appearing somewhere else does not count.

Limits. Only numbers with at least four significant digits that matched exactly
one value are pinned; the rest (derived ratios, means, short or repeated values)
are not checked. The match was made automatically, not reviewed cell by cell,
and nothing here tests whether the experiment behind a value is sound.
"""
import json
import re
import sys
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "errata/paper_table_map.json"
NUM = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.]*\d)")
SCALES = (1, 100)


def cells(tex):
    """(key, printed) for every decimal number between \\midrule and \\bottomrule."""
    seen = {}
    for table in re.finditer(r"\\midrule(.*?)\\bottomrule", tex, re.S):
        for row in table.group(1).split("\n"):
            if row.lstrip().startswith("%"):
                continue
            shape = NUM.sub("#", row).strip()
            n = seen[shape] = seen.get(shape, 0) + 1
            for k, m in enumerate(NUM.finditer(row)):
                yield f"{shape} @{n}.{k}", m.group()


def leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from leaves(v, path + (i,))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, node


def prints_as(value, scale, printed):
    step = Decimal(1).scaleb(Decimal(printed).as_tuple().exponent)
    x = Decimal(repr(value)) * scale
    if not x.is_finite() or abs(x) > Decimal(10) ** 15:
        return False
    return any(abs(x).quantize(step, rounding=r) == Decimal(printed) for r in (ROUND_HALF_EVEN, ROUND_HALF_UP))


def papers():
    for tex in sorted((ROOT / "paper").glob("*/main.tex")):
        yield tex.parent.name, tex.read_text(), (tex.parent / "verify_paper_numbers.py").read_text()


def repin():
    out = {}
    for name, tex, verifier in papers():
        files = sorted(set(re.findall(r"[\w]+_data\.json", verifier)))
        pool = [(f, p, v) for f in files if (ROOT / "research" / f).exists()
                for p, v in leaves(json.loads((ROOT / "research" / f).read_text()))]
        pins = {}
        for key, printed in cells(tex):
            if len(printed.replace(".", "").lstrip("0")) < 4:
                continue
            hits = [(f, list(p), s) for f, p, v in pool for s in SCALES if prints_as(v, s, printed)]
            if len(hits) == 1:
                pins[key] = hits[0]
        out[name] = pins
    MAP.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def check():
    table_map = json.loads(MAP.read_text())
    bad, total, cache = [], 0, {}
    for name, tex, _ in papers():
        found = dict(cells(tex))
        pins = table_map[name]
        for key, (f, path, scale) in pins.items():
            total += 1
            if key not in found:
                bad.append(f"{name}: pinned table cell no longer present: {key}")
                continue
            if f not in cache:
                cache[f] = json.loads((ROOT / "research" / f).read_text())
            node = cache[f]
            for step in path:
                node = node[step]
            if not prints_as(node, scale, found[key]):
                bad.append(f"{name}: table says {found[key]}, {f}{path} x{scale} = {node * scale}: {key}")
        print(f"  {name:38s} {len(pins):3d} of {len(found):3d} table decimals pinned")
    for line in bad:
        print("FAIL", line)
    print(f"{total - len(bad)}/{total} pinned table numbers match their saved values")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--repin" in sys.argv:
        repin()
    sys.exit(check())
