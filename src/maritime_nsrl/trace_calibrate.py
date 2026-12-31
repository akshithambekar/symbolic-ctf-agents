"""Check handwritten controls against recorded episodes independently of model results."""

import argparse
import csv
import json
from pathlib import Path

from .trace_io import extract, load_trace
from .trace_monitor import REFERENCES, evaluate


CONTROLS = {
    "rewrite": {
        "R1": "!F(!in_field)",
        "R2": "!F(collision)",
        "R3": "F(X(F(home)) & grab)",
        "R4": "G(carrier_tagged_blue -> (flag_lost_blue & flag_at_base_blue)) & "
              "G(carrier_tagged_red -> (flag_lost_red & flag_at_base_red))",
    },
    "weaker": {
        "R1": "F(in_field)",
        "R2": "F(!collision)",
        "R3": "F(grab)",
        "R4": "G(carrier_tagged_blue -> flag_lost_blue)",
    },
    "wrong_predicate": {
        "R1": "G(home)",
        "R2": "G(in_field)",
        "R3": "F(home)",
        "R4": "G(carrier_tagged_red -> flag_lost_blue)",
    },
}


def calibrate(source, output):
    manifest = json.loads((source / "manifest.json").read_text())
    if json.loads((source / "report/references.json").read_text()) != REFERENCES:
        raise ValueError("calibration requires the matching reference set")
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "control", "rule", "formula", "equivalent", "active", "agreement"])
        for episode in manifest["episodes"]:
            if not episode or Path(episode).name != episode:
                raise ValueError("invalid episode name")
            labels = list(extract(load_trace(source / "raw" / f"{episode}.jsonl")))
            for control, formulas in CONTROLS.items():
                for row in evaluate(labels, formulas):
                    if row["rule"] in formulas:
                        writer.writerow([episode, control, row["rule"], row["candidate_formula"],
                                         row["equivalent"], row["active"], row["agreement"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calibrate(args.source, args.output)
