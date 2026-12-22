"""Plot an episode from its raw trace without launching PyQuaticus."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from .trace_io import extract, load_trace


def plot(path, output):
    raw = load_trace(path)
    labels = list(extract(raw))
    config = raw[0]["config"]
    positions = np.array([r["agent_position"] for r in raw])
    times = [r["time"] for r in raw]
    colors = ("#1866ad", "#c24432")
    fig = Figure(figsize=(10, 7), layout="constrained")
    field, timeline = fig.subplots(2, height_ratios=(2, 1))
    fig.suptitle(f"PyQuaticus 3v3     {config['scenario']}     Seed {config['seed']}",
                 fontsize=16, weight="bold")
    width, height = config["bounds"]
    xmin, ymin = np.minimum(positions.min(axis=(0, 1)), [0, 0])
    xmax, ymax = np.maximum(positions.max(axis=(0, 1)), [width, height])
    field.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", ylabel="North (m)")
    field.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color="#555", lw=1)
    field.axvline(width / 2, ls="--", color="#a2acb6")
    for team, base in enumerate(config["bases"]):
        field.fill_between([team * width / 2, (team + 1) * width / 2], 0, height,
                           color=colors[team], alpha=.04)
        field.scatter(*base, marker="*", s=200, color=colors[team])
    for i, team in enumerate(config["teams"]):
        x, y = positions[:, i].T
        field.plot(x, y, color=colors[team], lw=1.8)
        field.scatter(x[0], y[0], c=colors[team], s=32)
        field.annotate(("B" if team == 0 else "R") + str(i % 3), (x[0], y[0]),
                       xytext=(4, 5), textcoords="offset points", color=colors[team])
    field.set_xlabel("East (m)      Circles mark starts and stars mark flag bases")
    names = [key for key in ("enter_enemy", "grab", "carrying", "covered", "invade",
                              "stolen", "intercepted", "retreat", "collision")
             if any(key in r["props"] for r in labels)]
    names += [key for key in ("captures", "tags", "resets", "exits") if any(r[key] for r in labels)]
    for y, name in enumerate(names):
        hits = [t for t, r in zip(times, labels) if name in r["props"] or r.get(name)]
        timeline.scatter(hits, [y] * len(hits), marker="|", s=160, lw=3, c="#14756b")
        if len(hits) == 1:
            timeline.annotate(f"{hits[0]:g} s", (hits[0], y), xytext=(5, -4),
                              textcoords="offset points", fontsize=9)
    timeline.set(yticks=range(len(names)), yticklabels=names, xlabel="Simulation time (s)",
                 ylim=(len(names) - .5, -.5), xlim=(-1, times[-1] * 1.07))
    timeline.grid(axis="x", alpha=.2)
    timeline.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    plot(args.trace, args.output)
