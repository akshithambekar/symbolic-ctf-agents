"""Record and reconstruct scripted 3v3 episodes at simulator step boundaries."""

import json
from itertools import combinations
from math import dist
from pathlib import Path

import numpy as np


AGENT_FIELDS = (
    "agent_position", "agent_speed", "agent_heading", "agent_on_sides",
    "agent_oob", "agent_has_flag", "agent_is_tagged", "agent_made_tag",
    "agent_tagging_cooldown", "agent_collisions",
)
TEAM_FIELDS = ("flag_position", "flag_taken", "grabs", "tags", "captures")


def _json_value(value):
    return value.tolist()


def record(path, scenario, seed, horizon):
    from .trace_scenarios import actions, make_env, reset

    env = make_env(horizon)
    try:
        reset(env, scenario, seed)
        config = dict(
            scenario=scenario, seed=seed, horizon=horizon, agents=env.agents,
            teams=[int(p.team) for p in env.players.values()], radii=env.agent_radius,
            bounds=env.env_size, bases=env.state["flag_home"], catch_radius=env.catch_radius,
            cooldown=env.tagging_cooldown, dt=env.dt, speedup=env.sim_speedup_factor,
        )
        with Path(path).open("x") as stream:
            commands = rewards = None
            done = False
            step = 0
            while True:
                row = {key: env.state[key] for key in AGENT_FIELDS + TEAM_FIELDS}
                row.update(step=step, time=env.current_time, actions=commands,
                           rewards=rewards, done=done,
                           after_pickup=env.after_pickup if step else row["agent_has_flag"])
                if step == 0:
                    row["config"] = config
                print(json.dumps(row, default=_json_value, allow_nan=False), file=stream)
                if done:
                    break
                commands = actions(env, scenario)
                _, rewards, terminated, truncated, _ = env.step(commands)
                done = bool(terminated["__all__"] or truncated["__all__"])
                step += 1
    finally:
        env.close()


def _check_row(row, config, step):
    if row["step"] != step or type(row["done"]) is not bool:
        raise ValueError("invalid step or completion marker")
    for key in AGENT_FIELDS + ("after_pickup",):
        if len(row[key]) != 6:
            raise ValueError(f"expected six entries in {key}")
    for key in TEAM_FIELDS:
        if len(row[key]) != 2:
            raise ValueError(f"expected two entries in {key}")
    for key in ("agent_on_sides", "agent_oob", "agent_has_flag", "agent_is_tagged",
                "flag_taken", "after_pickup"):
        if any(type(v) is not bool for v in row[key]):
            raise ValueError(f"expected Boolean values in {key}")
    for key in ("agent_position", "agent_speed", "agent_heading", "flag_position", "time"):
        if not np.isfinite(row[key]).all():
            raise ValueError(f"non-finite {key}")
    if np.shape(row["agent_position"]) != (6, 2) or np.shape(row["flag_position"]) != (2, 2):
        raise ValueError("invalid positions")
    if step:
        for key in ("actions", "rewards"):
            if set(row[key]) != set(config["agents"]):
                raise ValueError(f"unexpected agent IDs in {key}")
            values = list(row[key].values())
            shape = (6, 2) if key == "actions" else (6,)
            if np.shape(values) != shape or not np.isfinite(values).all():
                raise ValueError(f"invalid {key}")
    for team in (0, 1):
        count = sum(row["agent_has_flag"][3 * team:3 * team + 3])
        if count != int(row["flag_taken"][1 - team]):
            raise ValueError("possession disagrees with flag state")
    if any(j is not None and j not in range(6) for j in row["agent_made_tag"]):
        raise ValueError("unknown tag target")


def load_trace(path):
    rows = []
    with Path(path).open() as stream:
        for step, line in enumerate(stream):
            try:
                row = json.loads(line)
                if not step:
                    config = row["config"]
                    if (config["teams"] != [0, 0, 0, 1, 1, 1]
                            or len(set(config["agents"])) != 6 or len(config["radii"]) != 6):
                        raise ValueError("expected Blue 0–2 and Red 3–5")
                elif rows[-1]["done"] or row["time"] <= rows[-1]["time"]:
                    raise ValueError("invalid episode order")
                _check_row(row, config, step)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {step + 1}: {exc}") from exc
            rows.append(row)
    if len(rows) < 2 or not rows[-1]["done"]:
        raise ValueError(f"incomplete episode in {path}")
    return rows


def extract(rows):
    """Derive propositions from raw observations, retaining event attribution for audit."""
    radii = rows[0]["config"]["radii"]
    previous = rows[0]
    previous_pairs = set()
    for row in rows:
        own = row["agent_on_sides"]
        flags = row["agent_has_flag"]
        pos = row["agent_position"]
        collisions = [(i, j) for i, j in combinations(range(6), 2)
                      if dist(pos[i], pos[j]) <= radii[i] + radii[j]]
        new_pairs = set(collisions) - previous_pairs
        if row["step"]:
            for i in range(6):
                observed = row["agent_collisions"][i] - previous["agent_collisions"][i]
                if observed != sum(i in pair for pair in new_pairs):
                    raise ValueError(f"collision count mismatch at step {row['step']}")
        previous_pairs = set(collisions)
        grabs = [i for i in range(6) if row["after_pickup"][i]
                 and not previous["agent_has_flag"][i]]
        captures = [i for i in range(6) if row["after_pickup"][i] and own[i]
                    and not flags[i] and i not in row["agent_made_tag"]]
        taggers = [i for i, target in enumerate(row["agent_made_tag"]) if target is not None]
        tagged_carriers = [
            target for target in row["agent_made_tag"]
            if target is not None and row["after_pickup"][target]
        ]
        for key, events in (("grabs", grabs), ("captures", captures), ("tags", taggers)):
            for team in (0, 1):
                if row[key][team] - previous[key][team] != sum(i // 3 == team for i in events):
                    raise ValueError(f"{key} disagree with simulator at step {row['step']}")
        props = dict(in_field=not row["agent_oob"][0], collision=bool(collisions),
                     home=own[0], grab=0 in grabs)
        for team, name in enumerate(("blue", "red")):
            props[f"carrier_tagged_{name}"] = any(i // 3 == team for i in tagged_carriers)
            members = slice(3 * team, 3 * team + 3)
            props[f"flag_lost_{name}"] = any(row["after_pickup"][members]) and not any(flags[members])
            flag_team = 1 - team
            props[f"flag_at_base_{name}"] = (
                row["flag_position"][flag_team] == rows[0]["config"]["bases"][flag_team]
            )
        released = [1 - i // 3 for i in range(6) if not flags[i]
                    and (previous["agent_has_flag"][i] or row["after_pickup"][i])]
        for team in released:
            if (row["flag_position"][team] != rows[0]["config"]["bases"][team]
                    and not any(1 - i // 3 == team for i in tagged_carriers)):
                raise ValueError(f"flag reset away from base at step {row['step']}")
        resets = [team for team in released
                  if row["flag_position"][team] == rows[0]["config"]["bases"][team]]
        yield dict(step=row["step"], props=[p for p, value in props.items() if value],
                   grabs=grabs, captures=captures, resets=resets, collisions=collisions,
                   tagged_carriers=tagged_carriers,
                   tags=[(i, j) for i, j in enumerate(row["agent_made_tag"]) if j is not None],
                   exits=[i for i in range(6) if row["agent_oob"][i]
                          and not previous["agent_oob"][i]])
        previous = row
