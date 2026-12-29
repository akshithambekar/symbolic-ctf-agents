"""Run or replay the scripted MCTF trace validation experiment."""

import argparse
import csv
import json
from collections import Counter
from importlib.metadata import distribution
from math import dist
from pathlib import Path

from .trace_io import extract, load_trace, record
from .trace_monitor import INSTRUCTIONS, REFERENCES, evaluate


SUITE_VERSION = "six-rules-v2"

GLOSSARY = {
    "in_field": "Blue 0 is inside the playing field.",
    "collision": "Any two agents are at most the sum of their radii apart.",
    "home": "Blue 0 is in the Blue half.",
    "grab": "Blue 0 just picked up the Red flag.",
    "carrier_tagged_blue": "A Blue agent carrying the Red flag was tagged this step.",
    "carrier_tagged_red": "A Red agent carrying the Blue flag was tagged this step.",
    "flag_lost_blue": "A Blue carrier lost possession this step.",
    "flag_lost_red": "A Red carrier lost possession this step.",
    "flag_at_base_blue": "The Red flag is at its base.",
    "flag_at_base_red": "The Blue flag is at its base.",
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check_scenario(rule, expected, results, labels, raw):
    if raw[0]["config"]["scenario"] == "coverage" and not any(2 in r["exits"] for r in labels):
        return False
    if rule == "R5":
        base = raw[0]["config"]["bases"][0]
        return all(dist(row["agent_position"][1], base) < 7 for row in raw)
    if rule == "R6":
        return sum(j == 0 for row in labels for _, j in row["tags"]) >= 2
    target = next(r for r in results if r["rule"] == rule)
    return target["active"] and target["reference"] == ("pass" if expected else "fail")


def write_audit(output, results, rejections):
    """Queue each formula once and retain every differing trace, including inactive ones."""
    with (output / "audit.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rule", "episode", "issue", "cause", "reviewer", "notes"])
        seen = set()
        for row in results + rejections:
            rule = row["rule"]
            if rule not in seen:
                seen.add(rule)
                issue = None
                if row["candidate"] in ("missing", "invalid"):
                    issue = row["candidate"]
                elif row["reference"] == "reject" or row["candidate"] == "reject":
                    if not row["agreement"]:
                        issue = row["diagnostic"]
                elif row["equivalent"] is not True:
                    issue = "not equivalent" if row["equivalent"] is False else "inconclusive"
                if issue:
                    writer.writerow([rule, "", issue, "", "", ""])
            if row["candidate"] in ("pass", "fail") and row["agreement"] is False:
                writer.writerow([rule, row["episode"], row["diagnostic"], "", "", ""])


def replay(source, output, candidates=None):
    from .trace_scenarios import ALL_SCENARIOS

    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("suite_version") != SUITE_VERSION:
        raise ValueError("incompatible trace suite; record a new run")
    if json.loads((source / "instructions.json").read_text()) != dict(
        instructions=INSTRUCTIONS, glossary=GLOSSARY
    ):
        raise ValueError("instructions or glossary changed since recording")
    if not manifest["episodes"]:
        raise ValueError("empty run")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "references.json", REFERENCES)
    save(output / "manifest.json", manifest)
    if candidates is not None:
        save(output / "candidates.json", candidates)
    results = []
    checks = {}
    for name, spec in manifest["episodes"].items():
        if not name or Path(name).name != name:
            raise ValueError("invalid episode name")
        if ALL_SCENARIOS.get(spec["scenario"]) != (spec["rule"], spec["expected"]):
            raise ValueError(f"Unexpected target for {name}")
        raw = load_trace(source / "raw" / f"{name}.jsonl")
        config = raw[0]["config"]
        if any(config[k] != spec[k] for k in ("seed", "scenario", "horizon")):
            raise ValueError(f"Trace configuration mismatch for {name}")
        labels = list(extract(raw))
        with (output / f"{name}.jsonl").open("w") as stream:
            for row in labels:
                print(json.dumps(row), file=stream)
        scores = evaluate(labels, candidates)
        target = spec["rule"]
        checks[name] = check_scenario(target, spec["expected"], scores, labels, raw)
        for score in scores:
            # Rejection is evaluated once per instruction, independent of episode count.
            if score["reference"] != "reject":
                results.append(dict(episode=name, target=target, **score))
    rejections = [s for s in scores if s["reference"] == "reject"]
    for filename, rows in (("results", results), ("rejections", rejections)):
        with (output / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if candidates is not None:
        write_audit(output, results, rejections)
    summary = {}
    for rule in ("R1", "R2", "R3", "R4"):
        group = [r for r in results if r["rule"] == rule]
        active = [r for r in group if r["active"]]
        counts = Counter(r["reference"] for r in active)
        compared = [r for r in active if r["candidate"] in ("pass", "fail")]
        summary[rule] = dict(
            passed=counts["pass"], failed=counts["fail"], inactive=len(group) - len(active),
            compared=len(compared), agreed=sum(r["agreement"] for r in compared),
            equivalent=group[0]["equivalent"],
        )
        print(rule, summary[rule])
    save(output / "summary.json", dict(rules=summary, scenario_checks=checks,
                                       rejections={r["rule"]: r["candidate"] for r in rejections}))
    print(f"Scenario checks: {sum(checks.values())}/{len(checks)}. Report: {output}")
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"Scenarios missed their targets: {failed}")


def main(argv=None):
    from .trace_scenarios import ALL_SCENARIOS, LONG_SCENARIOS, SCENARIOS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new run or replay directory")
    parser.add_argument("--replay", type=Path, help="existing run with raw traces")
    parser.add_argument("--candidates", type=Path, help="JSON mapping rule IDs to LTLf or null")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--scenarios", nargs="+", choices=list(ALL_SCENARIOS))
    parser.add_argument("--calibration", action="store_true", help="include four additional calibration scenarios")
    parser.add_argument("--horizon", type=int, help="override the scenario duration in seconds")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output directory to preserve existing results")
    candidates = None
    if args.candidates:
        candidates = json.loads(args.candidates.read_text())
        if not isinstance(candidates, dict) or candidates.keys() - INSTRUCTIONS.keys():
            parser.error("expected a JSON object with keys R1 through R6")
    if args.replay:
        if args.seeds or args.scenarios or args.calibration or args.horizon is not None:
            parser.error("replay uses the saved scenarios, seeds and horizon")
        return replay(args.replay, args.output, candidates)

    horizon = 90 if args.horizon is None else args.horizon
    seeds = args.seeds or [42]
    if horizon <= 0 or min(seeds) < 0:
        parser.error("use a positive horizon and nonnegative seeds")
    episodes = {}
    for seed in seeds:
        for scenario in args.scenarios or (ALL_SCENARIOS if args.calibration else SCENARIOS):
            rule, expected = ALL_SCENARIOS[scenario]
            episodes[f"{scenario}-{seed}"] = dict(
                scenario=scenario, seed=seed,
                horizon=180 if args.horizon is None and scenario in LONG_SCENARIOS else horizon,
                rule=rule, expected=expected
            )
    raw = args.output / "raw"
    raw.mkdir(parents=True)
    package = distribution("pyquaticus")
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    save(args.output / "manifest.json", dict(
        suite_version=SUITE_VERSION, pyquaticus=package.version, revision=origin.get("vcs_info", {}).get("commit_id"),
        episodes=episodes,
    ))
    save(args.output / "instructions.json", dict(instructions=INSTRUCTIONS, glossary=GLOSSARY))
    for name, spec in episodes.items():
        record(raw / f"{name}.jsonl", spec["scenario"], spec["seed"], spec["horizon"])
    replay(args.output, args.output / "report", candidates)


if __name__ == "__main__":
    main()
