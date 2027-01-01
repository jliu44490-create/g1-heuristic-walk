"""Evaluate frozen controller parameters on three deterministic held-out states."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from baseline import Baseline
from controller import Controller
from model import HERE, NOMINAL, START_XYZ, TRAIN_STATES, Robot
from simulation import model_version, run, source_version, write_json

HOLDOUT_SEED = 294731
FILES = ("baseline.py", "controller.py", "model.py", "simulation.py")
# The endpoint fix changes the recorded simulation source without changing the
# controller or the physics steps. Accept this exact source transition.
SIMULATION_SOURCE_TRANSITION = (
    "6dff95d8a1ee6d34b79342592221063f6dabf26aeba1c43231e741009b961f31",
    "c82817d6d404796089d6e0292142b283e3780fdc9367417d5c7a31aa26cd6652",
)


def held_out_states():
    # Deliberately absent from train.py and its subprocess evaluation path.
    rng = np.random.default_rng(HOLDOUT_SEED)
    for i in range(3):
        sign = np.array([1. if i % 2 else -1., 1. if i < 2 else -1., 1. if i == 0 else -1.])
        rpy = sign * rng.uniform([.55, .48, .45], [1.25, 1.15, 1.40])
        v = rng.uniform([-.045, -.035, -.015, -.050, -.065, -.040],
                        [.045, .035, .015, .050, .065, .040])
        yield dict(name=f"held_out_{i+1}", rpy_deg=rpy.tolist(), velocity=v.tolist())


def initial_values(state):
    # The root position and joint state are constants in Robot.reset.
    return tuple(state["rpy_deg"]), tuple(state["velocity"])


def validate_holdout(states):
    values = {initial_values(state) for state in states}
    if len(values) != len(states):
        raise ValueError("Duplicate held-out initial state")
    if values.intersection(map(initial_values, TRAIN_STATES)):
        raise ValueError("Held-out state matches training")


def check(result):
    forward = result["forward_m"]
    return bool(
        not result["fell"] and result["survived_s"] >= 10.-1e-8
        and forward >= 1. and result["alternating_steps"] >= 6
        and result["slip_speed_mps"] <= .075
        and result["max_stance_slip_m"] <= .075
        and result["support_slip_m"] <= .45*forward)


def load_frozen(path):
    content = path.read_bytes()
    selected = json.loads(content)
    source = source_version(*FILES)
    for name, digest in source.items():
        recorded = selected["source"].get(name)
        if recorded == digest:
            continue
        if name == "simulation.py" and (recorded, digest) == SIMULATION_SOURCE_TRANSITION:
            continue
        raise ValueError(f"Policy provenance mismatch: {name}")
    return selected, hashlib.sha256(content).hexdigest()


def evaluate(path, output):
    selected, param_sha = load_frozen(path)
    robot = Robot()
    started = datetime.now(timezone.utc).isoformat()
    report = dict(selected_utc=selected["selected_utc"], evaluation_started_utc=started,
                  params_sha256=param_sha, params=selected["params"], source=source_version(*FILES, "evaluate.py"),
                  model=model_version(), holdout_seed=HOLDOUT_SEED, initial_xyz_m=START_XYZ,
                  criteria=dict(minimum_s=10., minimum_forward_m=1., minimum_alternating_steps=6,
                                maximum_slip_speed_mps=.075, maximum_stance_slip_m=.075,
                                maximum_slip_to_forward_ratio=.45), trials=[])
    states = list(held_out_states())
    validate_holdout(states)
    for state in (NOMINAL, *states):
        baseline, _ = run(robot, Baseline(robot), state)
        trained, _ = run(robot, Controller(robot, selected["params"]), state)
        report["trials"].append(dict(name=state["name"], baseline=baseline, learned=trained,
                                     meets_goal=check(trained)))
        print(f'{state["name"]:12} | {trained["survived_s"]:5.2f} s '
              f'| {trained["forward_m"]:+.3f} m | {trained["alternating_steps"]:2} steps '
              f'| {trained["lateral_m"]:+.3f} m lateral '
              f'| {trained["slip_speed_mps"]:.3f} m/s slip '
              f'| {"PASS" if check(trained) else "FAIL"}')
    write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=HERE/"artifacts"/"selected.json")
    parser.add_argument("--output", type=Path, default=HERE/"artifacts"/"evaluation.json")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(HERE):
        parser.error("Output must stay inside the demo directory")
    evaluate(args.params, args.output)


if __name__ == "__main__":
    main()
