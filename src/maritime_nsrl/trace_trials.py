"""Run resumable independent trace translation trials through OpenRouter."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path

from .trace_experiment import GLOSSARY
from .trace_monitor import INSTRUCTIONS
from .trace_translate import ENDPOINT, SYSTEM, generate

MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
SETTINGS = {"model": MODEL, "endpoint": ENDPOINT, "trials": 10,
            "workers": 3, "max_attempts": 3, "timeout_s": 90}


def run_trial(data, trial, rule, key, post=None):
    candidates, audit = generate(data, model=MODEL, key=key, post=post, rules=[rule])
    record = audit["rules"][rule]
    attempts = []
    for item in record["attempts"]:
        attempts.append({"response": item["response"], "status": item["status"],
                         "latency_s": item["latency_s"], "cost_usd": item["cost_usd"],
                         "provider": item["provider"],
                         **({"error": item["error"]} if "error" in item else {})})
    result = {"trial": trial, "rule": rule, "status": record["status"],
              "formula": candidates.get(rule), "attempts": attempts}
    if "error" in record:
        result["error"] = record["error"]
    return result


def freeze(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Frozen file differs: {path}")
    else:
        path.write_text(content)


def run(source, output, key, post=None):
    data = json.loads((source / "instructions.json").read_text())
    if data["instructions"] != INSTRUCTIONS or data["glossary"] != GLOSSARY:
        raise ValueError("Input differs from the current trace suite")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(output / "instructions.json", json.dumps(data, indent=2) + "\n")
        freeze(output / "system_prompt.txt", SYSTEM)
        freeze(output / "settings.json", json.dumps(SETTINGS, indent=2) + "\n")
        path = output / "trials.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                identity = (row["trial"], row["rule"])
                if (type(identity[0]) is not int or identity in done
                        or identity[0] not in range(1, SETTINGS["trials"] + 1)
                        or identity[1] not in data["instructions"]):
                    raise ValueError("Invalid or duplicate trial record")
                done.add(identity)
        jobs = [(trial, rule) for trial in range(1, SETTINGS["trials"] + 1) for rule in data["instructions"]
                if (trial, rule) not in done]
        with path.open("a") as stream, ThreadPoolExecutor(max_workers=SETTINGS["workers"]) as pool:
            futures = [pool.submit(run_trial, data, trial, rule, key, post)
                       for trial, rule in jobs]
            for future in as_completed(futures):
                row = future.result()
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(f"trial {row['trial']} {row['rule']} {row['status']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY before running")
    run(args.source, args.output, key)


if __name__ == "__main__":
    main()
