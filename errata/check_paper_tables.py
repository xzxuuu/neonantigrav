#!/usr/bin/env python3
"""
Compare numbers in the manuscripts' tables with specific values in saved result files.

    python3 -B errata/check_paper_tables.py            # check
    python3 -B errata/check_paper_tables.py --repin    # rewrite the map after reviewing a change

errata/paper_table_map.json records, for a table number, the JSON file and path it
was matched to. The check recomputes the printed number from that value, so a
changed digit in main.tex or a changed result file fails. Unlike the per-paper
verifiers, a number appearing somewhere else does not count.

errata/paper_table_derived.py adds hand-written mappings, including ratios,
differences and projections with their formulae, and lists automatic matches
that review found to be coincidences.

Limits. The automatic pins are numbers with at least four significant digits that
matched exactly one value; their paths were read once against the row they sit in.
Table numbers in neither list are not checked, and nothing here tests whether the
experiment behind a value is sound.
"""
import json
import re
import sys
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_table_derived import REJECTED, specs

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
            row = row.replace("{,}", "")  # 5{,}118.3 is one number, not 118.3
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


def rows(tex):
    """(table number, row text, printed numbers) for every table row."""
    for i, table in enumerate(re.finditer(r"\\midrule(.*?)\\bottomrule", tex, re.S), 1):
        for row in table.group(1).split("\n"):
            if not row.lstrip().startswith("%"):
                row = row.replace("{,}", "")
                yield i, row, NUM.findall(row)


def check_derived(texts):
    """Hand-written mappings: returns (number checked, failure lines)."""
    bad, total = [], 0
    for paper, table, pattern, cols in specs():
        # (regex, k, n): the table repeats a label; require exactly n matching rows and take the k-th (from 0)
        pattern, k, want = pattern if isinstance(pattern, tuple) else (pattern, 0, 1)
        hits = [(r, n) for i, r, n in rows(texts[paper]) if i == table and n and re.search(pattern, r)]
        if len(hits) != want:
            bad.append(f"{paper} table {table}: /{pattern}/ matches {len(hits)} rows")
            total += len(cols)
            continue
        row, nums = hits[k]
        for col, value in cols.items():
            total += 1
            try:
                printed = nums[int(col)]
            except IndexError:
                bad.append(f"{paper} table {table}: no number {col} in row: {row.strip()}")
                continue
            if not prints_as(value, 1, printed):
                bad.append(f"{paper} table {table}: table says {printed}, data give {value}: "
                           f"column {col} of {row.strip()}")
    return total, bad


def papers():
    for tex in sorted((ROOT / "paper").glob("*/main.tex")):
        yield tex.parent.name, tex.read_text(), (tex.parent / "verify_paper_numbers.py").read_text()


def rejected_keys(name, tex):
    """Keys of the automatic matches that review found to be coincidences."""
    keys, seen = set(), {}
    for _, row, nums in rows(tex):
        shape = NUM.sub("#", row).strip()
        n = seen[shape] = seen.get(shape, 0) + 1
        for paper, pattern, printed in REJECTED:
            if paper == name and re.search(pattern, row):
                keys |= {f"{shape} @{n}.{k}" for k, v in enumerate(nums) if v == printed}
    return keys


def repin():
    out = {}
    for name, tex, verifier in papers():
        files = sorted(set(re.findall(r"[\w]+_data\.json", verifier)))
        pool = [(f, p, v) for f in files if (ROOT / "research" / f).exists()
                for p, v in leaves(json.loads((ROOT / "research" / f).read_text()))]
        pins = {}
        skip = rejected_keys(name, tex)
        for key, printed in cells(tex):
            if len(printed.replace(".", "").lstrip("0")) < 4:
                continue
            hits = [(f, list(p), s) for f, p, v in pool for s in SCALES if prints_as(v, s, printed)]
            if len(hits) == 1 and key not in skip:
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
    pinned_bad = len(bad)
    derived, derived_bad = check_derived({name: tex for name, tex, _ in papers()})
    for line in bad + derived_bad:
        print("FAIL", line)
    print(f"{total - pinned_bad}/{total} pinned table numbers match their saved values")
    print(f"{derived - len(derived_bad)}/{derived} hand-mapped table numbers match saved or derived values")
    return 1 if bad or derived_bad else 0


if __name__ == "__main__":
    if "--repin" in sys.argv:
        repin()
    sys.exit(check())
