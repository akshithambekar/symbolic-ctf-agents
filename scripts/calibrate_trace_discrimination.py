"""Measure whether the scripted trace set can detect wrong LTL translations.

For each error class we supply candidate formulas whose relationship to the
reference is known in advance, replay them against recorded traces, and record
two independent verdicts:

  equivalent  - semantic, trace-independent (all finite words)
  agreement   - empirical, how often the two verdicts match on these traces

The interesting cell is equivalent=False with 100% agreement: the candidate is
semantically wrong but these traces never expose it, i.e. a blind spot in the
scenario set.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SOURCE = REPO / (sys.argv[2] if len(sys.argv) > 2 else "runs/pilot")
WORK = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else REPO / "runs" / "calibration"
PY = REPO / ".venv" / "bin" / "python"

REFERENCES = {
    "R1": "G(carrying -> covered)",
    "R2": "G(!collision)",
    "R3": "G(enter_enemy -> (!home U grab))",
    "R4": "G(invade -> ((!stolen & !retreat) U (intercepted & !stolen & !retreat)))",
    "R5": None,
    "R6": None,
}

# Each set is one replay run. Expectation is what SHOULD happen if the
# comparison pipeline and the trace set are working.
SETS = {
    "A_equivalent_rewrite": {
        "expect": "equivalent=True, agreement=100%",
        "note": "Same meaning, different syntax. Any disagreement is a false alarm.",
        "candidates": {
            "R1": "G(!carrying | covered)",
            "R2": "!F(collision)",
            "R3": "G(!enter_enemy | (!home U grab))",
            "R4": "G(!invade | ((!stolen & !retreat) U (intercepted & !stolen & !retreat)))",
        },
    },
    "B_weakened": {
        "expect": "equivalent=False, agreement<100%",
        "note": "Accepts behaviour the reference forbids. The classic LLM failure.",
        "candidates": {
            "R1": "G(carrying -> F(covered))",
            "R2": "F(!collision)",
            "R3": "G(enter_enemy -> F(grab))",
            "R4": "G(invade -> F(intercepted))",
        },
    },
    "C_strengthened": {
        "expect": "equivalent=False, agreement<100%",
        "note": "Forbids behaviour the reference allows. 52 of 61 Ultra errors were this.",
        "candidates": {
            "R1": "G(covered)",
            "R2": "G(!collision & !stolen)",
            "R3": "G(enter_enemy -> X(grab))",
            "R4": "G(invade -> X(intercepted))",
        },
    },
    "D_wrong_grounding": {
        "expect": "equivalent=False, agreement varies",
        "note": "Correct temporal shape, wrong atom. Hardest class to catch.",
        "candidates": {
            "R1": "G(carrying -> home)",
            "R3": "G(enter_enemy -> (!home U carrying))",
            "R4": "G(invade -> ((!stolen) U intercepted))",
        },
    },
    "E_rejection_failure": {
        "expect": "recorded as answered, not rejected",
        "note": "Translator invents a formula where clarification was required.",
        "candidates": {
            "R5": "G(home)",
            "R6": "G(!collision)",
        },
    },
}


def run(name, candidates):
    out = WORK / name
    path = WORK / f"{name}.json"
    if out.exists():
        raise SystemExit(f"Refusing to reuse existing output {out}; pick a fresh work dir")
    WORK.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(candidates))
    proc = subprocess.run(
        [str(PY), "-m", "maritime_nsrl.trace_experiment", str(out),
         "--replay", str(SOURCE), "--candidates", str(path)],
        cwd=REPO, capture_output=True, text=True, timeout=1800,
    )
    # Fresh runs write report/summary.json; replay runs write it flat.
    for summary in (out / "report" / "summary.json", out / "summary.json"):
        if summary.exists():
            return json.loads(summary.read_text()), None
    return None, (proc.stderr or proc.stdout).strip()[-400:]


rows = []
for name, spec in SETS.items():
    summary, err = run(name, spec["candidates"])
    if summary is None:
        rows.append((name, "-", "ERROR", err, "", "", ""))
        continue
    for rule, cand in sorted(spec["candidates"].items()):
        stats = summary["rules"].get(rule)
        if stats is None:
            rows.append((name, rule, "not scored", "", "", cand, ""))
            continue
        compared = stats.get("compared", 0)
        agreed = stats.get("agreed", 0)
        equiv = stats.get("equivalent")
        rate = f"{agreed}/{compared}" if compared else "0/0"
        pct = (100.0 * agreed / compared) if compared else None
        if equiv is False and compared and agreed == compared:
            verdict = "BLIND SPOT"
        elif equiv is False and compared and agreed < compared:
            verdict = "detected"
        elif equiv is True and compared and agreed == compared:
            verdict = "equivalent, consistent"
        elif equiv is True and compared and agreed < compared:
            verdict = "FALSE ALARM"
        elif not compared:
            verdict = "never active"
        else:
            verdict = "inconclusive"
        rows.append((name, rule, verdict, str(equiv), rate,
                     f"{pct:.0f}%" if pct is not None else "-", cand))

hdr = ("set", "rule", "verdict", "equivalent", "agreed/compared", "pct", "candidate")
widths = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
widths[6] = min(widths[6], 60)


def line(cells):
    return "  ".join(str(c)[:widths[i]].ljust(widths[i]) for i, c in enumerate(cells))


print(line(hdr))
print(line(["-" * w for w in widths]))
for r in rows:
    print(line(r))

(WORK / "calibration_results.json").write_text(
    json.dumps([dict(zip(hdr, r)) for r in rows], indent=2)
)
print(f"\nWrote {WORK / 'calibration_results.json'}")
