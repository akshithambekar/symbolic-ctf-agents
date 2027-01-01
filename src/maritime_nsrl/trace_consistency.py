"""Score repeated translations against a saved six-rule trace suite."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from lark import UnexpectedInput

from .logic import PARSER, atoms
from .trace_experiment import GLOSSARY
from .trace_io import extract, load_trace
from .trace_monitor import INSTRUCTIONS, PROPOSITIONS, REFERENCES, equivalent, evaluate


def load_trials(path):
    trials = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            trial, rule = row["trial"], row["rule"]
            if type(trial) is not int or trial not in range(1, 11) or rule not in REFERENCES:
                raise ValueError("Invalid trial or rule")
            if (trial, rule) in trials:
                raise ValueError(f"Duplicate trial {trial} {rule}")
            status, formula = row["status"], row["formula"]
            if status not in ("translated", "rejected", "error"):
                raise ValueError("Invalid status")
            if (status == "translated" and not isinstance(formula, str)
                    or status != "translated" and formula is not None):
                raise ValueError("Formula does not match status")
            if not isinstance(row["attempts"], list) or not 1 <= len(row["attempts"]) <= 3:
                raise ValueError("Expected one to three attempts")
            trials[trial, rule] = row
    if len(trials) != 60:
        raise ValueError(f"Expected 60 unique trial/rule pairs, got {len(trials)}")
    return trials


def validity(formula):
    if formula is None:
        return None, None
    if not 0 < len(formula) <= 2000:
        return False, None
    try:
        names = atoms(PARSER.parse(formula))
    except (UnexpectedInput, RecursionError):
        return False, None
    return True, names <= PROPOSITIONS


def score(trials, episodes):
    results = []
    for trial in range(1, 11):
        scores = {rule: [] for rule in REFERENCES}
        candidates = {
            rule: trials[trial, rule]["formula"] for rule in REFERENCES
            if trials[trial, rule]["status"] != "error"
        }
        for episode, labels in episodes.items():
            for result in evaluate(labels, candidates):
                scores[result["rule"]].append((episode, result))
        for rule, rows in scores.items():
            record = trials[trial, rule]
            status, formula, attempts = record["status"], record["formula"], record["attempts"]
            syntax, vocabulary = validity(formula)
            active = [r for _, r in rows if r["active"] and r["reference"] != "reject"]
            compared = [r for r in active if r["candidate"] in ("pass", "fail")]
            differences = [name for name, r in rows
                           if r["reference"] in ("pass", "fail")
                           and r["candidate"] in ("pass", "fail") and r["agreement"] is False]
            rejection_correct = None
            if status != "error" and REFERENCES[rule] is None:
                rejection_correct = status == "rejected"
            results.append(dict(
                trial=trial, rule=rule, status=status, formula=formula,
                syntax_valid=syntax, vocabulary_valid=vocabulary,
                equivalent=rows[0][1]["equivalent"],
                active=len(active), agreements=sum(r["agreement"] is True for r in compared),
                compared=len(compared), rejection_correct=rejection_correct,
                differing_episodes=json.dumps(differences),
                repairs=max(0, len(attempts) - 1),
                latency_s=sum(a["latency_s"] for a in attempts),
                cost_usd=sum(a["cost_usd"] for a in attempts if a["cost_usd"] is not None),
                unknown_cost_attempts=sum(a["cost_usd"] is None for a in attempts),
                attempts=len(attempts),
            ))
    return results


def summarize(rows):
    by_rule = {}
    for row in rows:
        if row["vocabulary_valid"] is True:
            by_rule.setdefault(row["rule"], Counter())[row["formula"]] += 1
    modal = sum(max(counts.values()) for counts in by_rule.values())
    pairs = Counter(equivalent(a, b) for counts in by_rule.values()
                    for a, b in combinations(counts.elements(), 2))
    return dict(
        trials=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
        syntax_valid=sum(r["syntax_valid"] is True for r in rows),
        vocabulary_valid=sum(r["vocabulary_valid"] is True for r in rows),
        equivalent=sum(r["equivalent"] is True for r in rows),
        equivalence_false=sum(r["equivalent"] is False for r in rows),
        rejection_correct=sum(r["rejection_correct"] is True for r in rows),
        rejection_compared=sum(r["rejection_correct"] is not None for r in rows),
        exact_formula_modal_count=modal, exact_formula_count=sum(c.total() for c in by_rule.values()),
        equivalent_pairs=pairs[True], different_pairs=pairs[False], inconclusive_pairs=pairs[None],
        **{key: sum(r[key] for r in rows) for key in (
            "active", "agreements", "compared", "repairs", "latency_s", "cost_usd",
            "unknown_cost_attempts", "attempts",
        )},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    trials = load_trials(args.output / "trials.jsonl")
    instructions = json.loads((args.source / "instructions.json").read_text())
    if instructions != dict(instructions=INSTRUCTIONS, glossary=GLOSSARY):
        raise ValueError("Instructions or glossary differ from the current suite")
    if json.loads((args.output / "instructions.json").read_text()) != instructions:
        raise ValueError("Trial inputs differ from the recorded instructions")
    references = json.loads((args.source / "report" / "references.json").read_text())
    if references != REFERENCES:
        raise ValueError("Saved references differ from the current suite")
    manifest = json.loads((args.source / "manifest.json").read_text())
    names = manifest["episodes"]
    if len(names) != 30 or any(not name or Path(name).name != name for name in names):
        raise ValueError("Expected 30 valid episode names")
    episodes = {}
    for name, spec in names.items():
        raw = load_trace(args.source / "raw" / f"{name}.jsonl")
        config = raw[0]["config"]
        if any(config[k] != spec[k] for k in ("seed", "scenario", "horizon")):
            raise ValueError(f"Trace configuration mismatch for {name}")
        episodes[name] = list(extract(raw))
    rows = score(trials, episodes)
    summary = dict(rules={rule: summarize([r for r in rows if r["rule"] == rule])
                          for rule in REFERENCES}, overall=summarize(rows))
    with (args.output / "scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
