"""Controlled 3v3 runs for testing the trace monitors with real PyQuaticus events."""

import numpy as np
from pyquaticus import pyquaticus_v0

from .opponents import steer


SCENARIOS = {
    "coverage": ("R1", True),
    "boundary": ("R1", False),
    "separated": ("R2", True),
    "collision": ("R2", False),
    "grab": ("R3", True),
    "retreat": ("R3", False),
    "intercept": ("R4", True),
    "stolen": ("R4", True),
    "guard": ("R5", None),
    "frequent_tags": ("R6", None),
}

# Optional scenarios adapted from the discriminating scenario study.
CALIBRATION = {
    "return_then_grab": ("R3", True),
    "teammate_carries": ("R3", False),
    "forward_empty": ("R1", True),
    "withdraw_then_tagged": ("R4", True),
}
ALL_SCENARIOS = SCENARIOS | CALIBRATION
LONG_SCENARIOS = frozenset({"return_then_grab", "teammate_carries", "withdraw_then_tagged"})


class TraceEnv(pyquaticus_v0.PyQuaticusEnv):
    def _check_flag_pickups(self):
        # A tag can clear possession later in the very same step.
        super()._check_flag_pickups()
        self.after_pickup = self.state["agent_has_flag"].copy()


# PyQuaticus divides by zero for parallel wall rays during arena initialization.
@np.errstate(divide="ignore")
def make_env(horizon):
    """Create a fresh environment per episode so the steering controllers start clean."""
    return TraceEnv(
        team_size=3,
        action_space="continuous",
        config_dict={
            "env_bounds": [160.0, 80.0],
            "max_time": horizon,
            "tau": 0.1,
            "sim_speedup_factor": 10,
            "suppress_numpy_warnings": False,
        },
    )


def reset(env, scenario, seed):
    """Vary the starting distances slightly without changing the approach lanes."""
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"Unknown trace scenario: {scenario}")
    blue = [[35, 40], [35, 18], [35, 62]]
    red = [[125, 8], [125, 24], [125, 62]]
    if scenario in ("intercept", "withdraw_then_tagged"):
        red[0] = [125, 40]
        blue[0] = [65, 60]
    elif scenario == "stolen":
        red[0] = [95, 60]
    elif scenario == "frequent_tags":
        blue[0] = [60, 40]
        red[0] = [86, 40]
    elif scenario == "guard":
        blue[1] = [20, 34]
    positions = np.array(blue + red, dtype=float)
    positions[:, 0] += np.random.default_rng(seed).uniform(-2, 2, size=6)
    init = {
        "agent_position": positions.tolist(),
        "agent_heading": [90.0] * 3 + [-90.0] * 3,
        "agent_speed": [0.0] * 6,
    }
    return env.reset(seed=seed, options={"init_dict": init})


def actions(env, scenario):
    """Unassigned boats hold station. All movement goes through the action API."""
    state = env.state
    targets = [None] * 6
    blue_flag, red_flag = state["flag_home"]
    if scenario == "coverage":
        targets[2] = (35, 100)
    elif scenario == "boundary":
        targets[0] = (35, 100)
    elif scenario == "grab":
        targets[0] = blue_flag if state["grabs"][0] else red_flag
    elif scenario in ("guard", "frequent_tags"):
        targets[0] = red_flag
    elif scenario == "retreat":
        targets[0] = (100, 40) if env.current_time < 35 else blue_flag
    elif scenario == "intercept":
        targets[3] = red_flag if state["grabs"][1] else blue_flag
        if state["agent_has_flag"][3]:
            targets[0] = state["agent_position"][3]
    elif scenario == "stolen":
        targets[0] = blue_flag if state["grabs"][0] else red_flag
        if state["agent_has_flag"][0]:
            targets[3] = state["agent_position"][0]
    elif scenario in ("separated", "collision"):
        targets[1] = (60, 40) if scenario == "collision" else (60, 18)
        targets[2] = (60, 40) if scenario == "collision" else (60, 62)
    elif scenario == "return_then_grab":
        now = env.current_time
        targets[0] = (120, 40) if now < 35 else (blue_flag if now < 48 or state["grabs"][0] else red_flag)
    elif scenario == "teammate_carries":
        targets[1] = blue_flag if state["grabs"][0] else red_flag
        targets[0] = (100, 55) if env.current_time < 65 else blue_flag
    elif scenario == "forward_empty":
        targets[0] = blue_flag if state["grabs"][0] else red_flag
        ahead = env.current_time < 32
        targets[1] = (100, 18) if ahead else blue_flag
        targets[2] = (100, 62) if ahead else blue_flag
    elif scenario == "withdraw_then_tagged":
        now = env.current_time
        targets[3] = blue_flag if now < 32 else (red_flag if now < 48 else blue_flag)
        if state["agent_has_flag"][3]:
            targets[0] = state["agent_position"][3]
    else:
        raise ValueError(f"Unknown trace scenario: {scenario}")
    return {agent: steer(env, i, targets[i]) for i, agent in enumerate(env.agents)}
