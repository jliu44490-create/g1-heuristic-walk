"""Repeatable cross-entropy search over the heuristic gait parameters."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import mujoco
import numpy as np

from controller import DEFAULTS, PARAMETERS, Controller
from model import HERE, TRAIN_STATES, Robot
from simulation import model_version, run, source_version, write_json

_SOURCE_FILES = ("baseline.py", "controller.py", "model.py", "simulation.py", "train.py")
_robot = None


def init_worker():
    global _robot
    _robot = Robot()


def compact(result):
    return {key: value for key, value in result.items() if key != "landings"}


def score(result):
    """Local objective. Reward consistent steps over speed and punish dragging."""
    forward = result["forward_m"]
    return (1.8 * min(forward, 3.0)
            + .64 * min(result["alternating_steps"], 25)
            + 1.4 * result["survived_s"]
            - 12. * result["fell"]
            - 14. * result["max_lateral_m"]
            - 100. * result["slip_speed_mps"]
            - 26. * result["max_stance_slip_m"]
            - .025 * result["peak_tilt_deg"]
            - 1.5 * max(0., forward - 3.0))


def evaluate_trial(args):
    params, seconds = args
    results = [compact(run(_robot, Controller(_robot, params), state, seconds)[0])
               for state in TRAIN_STATES]
    scores = [score(result) for result in results]
    # Weight the worst initial state at least as much as average performance.
    return .55 * min(scores) + .45 * np.mean(scores), results


def train(args):
    output = args.output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError("Output must be inside the demo directory")
    if args.rounds < 1 or args.population < 8 or args.workers < 1:
        raise ValueError("Use at least 1 round, 8 candidates and 1 process")
    output.mkdir(parents=True, exist_ok=False)
    keys = tuple(PARAMETERS)
    mean, low, high, spread = np.array(list(PARAMETERS.values())).T.copy()
    if args.start:
        warm = json.loads(args.start.read_text())["params"]
        mean = np.array([warm.get(name, PARAMETERS[name][0]) for name in keys])
        spread *= .60
        spread = np.where([name in warm for name in keys], spread,
                          [PARAMETERS[name][3] for name in keys])
    std = spread.copy()
    best = None
    rng = np.random.default_rng(args.seed)
    meta = dict(seed=args.seed, rounds=args.rounds, population=args.population, seconds=10.,
                workers=args.workers, train_states=TRAIN_STATES,
                source=source_version(*_SOURCE_FILES), model=model_version(),
                numpy=np.__version__, mujoco=mujoco.__version__,
                start_file=str(args.start) if args.start else None,
                started_utc=datetime.now(timezone.utc).isoformat(),
                bounds=dict(zip(keys, zip(low, high))), initial_mean=dict(zip(keys, mean)),
                initial_std=dict(zip(keys, std)), algorithm="diagonal CEM")
    write_json(output / "run.json", meta)
    with (output / "candidates.jsonl").open("w", buffering=1) as log, (
        output / "curve.csv"
    ).open("w", buffering=1) as curve, ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker
    ) as pool:
        writer = csv.writer(curve)
        writer.writerow(("round", "best_score", "mean_score", "incumbent_score",
                         "best_worst_steps", "best_worst_forward_m", "best_falls",
                         "best_worst_slip_mps"))
        for generation in range(args.rounds):
            samples = np.clip(rng.normal(mean, std, (args.population, len(keys))), low, high)
            samples[0] = mean
            if best is not None:
                samples[1] = [best["params"][key] for key in keys]
            params = [dict(zip(keys, sample)) for sample in samples]
            rows = []
            for i, (value, metrics) in enumerate(pool.map(
                evaluate_trial, [(parameters, 10.) for parameters in params]
            )):
                row = dict(round=generation, candidate=i, score=value, params=params[i],
                           metrics=metrics, source=meta["source"]["controller.py"])
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
            ranked = sorted(rows, key=lambda row: row["score"], reverse=True)
            leader = ranked[0]
            if best is None or leader["score"] > best["score"]:
                best = leader
                write_json(output / "best.json", dict(best, source=meta["source"], seed=args.seed,
                    training_run=output.name, selected_utc=datetime.now(timezone.utc).isoformat()))
            elite_ids = [row["candidate"] for row in ranked[:max(3, args.population//5)]]
            elite = samples[elite_ids]
            mean = .30 * mean + .70 * elite.mean(axis=0)
            std = np.maximum(.12*spread, .32*std + .68*elite.std(axis=0))
            m = leader["metrics"]
            summary = (generation, leader["score"], np.mean([row["score"] for row in rows]),
                       best["score"], min(x["alternating_steps"] for x in m),
                       min(x["forward_m"] for x in m), sum(x["fell"] for x in m),
                       max(x["slip_speed_mps"] for x in m))
            writer.writerow(summary)
            print("round %02d best %.3f mean %.3f incumbent %.3f "
                  "min steps %d min x %.2f falls %d max slip %.3f m/s" % summary, flush=True)
    print(output / "best.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=80419)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, default=HERE/"artifacts"/"cem_repeat")
    parser.add_argument("--start", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
