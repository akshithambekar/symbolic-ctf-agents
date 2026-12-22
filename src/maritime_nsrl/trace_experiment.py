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


GLOSSARY = {
    "carrying": "Any Blue agent carries the Red flag.",
    "covered": "At least one noncarrier on Blue is in its own half.",
    "collision": "Any two agents are at most the sum of their radii apart.",
    "enter_enemy": "Blue 0 just crossed into Red territory.",
    "home": "Blue 0 is in the Blue half.",
    "grab": "Blue 0 just picked up the Red flag.",
    "invade": "Red 0 just crossed into Blue territory.",
    "retreat": "Red 0 just crossed back into Red territory.",
    "stolen": "Red 0 just picked up the Blue flag.",
    "intercepted": "A Blue agent tagged Red 0 this step.",
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check_scenario(rule, expected, results, labels, raw):
    if rule == "boundary":
        return any(row["exits"] for row in labels)
    if rule == "R5":
        base = raw[0]["config"]["bases"][0]
        return all(dist(row["agent_position"][1], base) < 7 for row in raw)
    if rule == "R6":
        return sum(j == 0 for row in labels for _, j in row["tags"]) >= 2
    target = next(r for r in results if r["rule"] == rule)
    return target["active"] and target["reference"] == ("pass" if expected else "fail")


def replay(source, output, candidates=None):
    manifest = json.loads((source / "manifest.json").read_text())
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
    from .trace_scenarios import SCENARIOS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new run or replay directory")
    parser.add_argument("--replay", type=Path, help="existing run with raw traces")
    parser.add_argument("--candidates", type=Path, help="JSON mapping rule IDs to LTLf or null")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS))
    parser.add_argument("--horizon", type=int, help="episode length in seconds (default 90)")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output directory to preserve existing results")
    candidates = None
    if args.candidates:
        candidates = json.loads(args.candidates.read_text())
        if not isinstance(candidates, dict) or candidates.keys() - INSTRUCTIONS.keys():
            parser.error("expected a JSON object with keys R1 through R6")
    if args.replay:
        if args.seeds or args.scenarios or args.horizon is not None:
            parser.error("replay uses the saved scenarios, seeds and horizon")
        return replay(args.replay, args.output, candidates)

    horizon = 90 if args.horizon is None else args.horizon
    seeds = args.seeds or [42]
    if horizon <= 0 or min(seeds) < 0:
        parser.error("use a positive horizon and nonnegative seeds")
    episodes = {}
    for seed in seeds:
        for scenario in args.scenarios or SCENARIOS:
            rule, expected = SCENARIOS[scenario]
            episodes[f"{scenario}-{seed}"] = dict(
                scenario=scenario, seed=seed, horizon=horizon, rule=rule, expected=expected
            )
    raw = args.output / "raw"
    raw.mkdir(parents=True)
    package = distribution("pyquaticus")
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    save(args.output / "manifest.json", dict(
        pyquaticus=package.version, revision=origin.get("vcs_info", {}).get("commit_id"),
        episodes=episodes,
    ))
    save(args.output / "instructions.json", dict(instructions=INSTRUCTIONS, glossary=GLOSSARY))
    for name, spec in episodes.items():
        record(raw / f"{name}.jsonl", spec["scenario"], spec["seed"], horizon)
    replay(args.output, args.output / "report", candidates)


if __name__ == "__main__":
    main()
