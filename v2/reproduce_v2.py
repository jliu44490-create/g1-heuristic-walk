"""Offline reproduction. Re-evaluate any archived candidate, or replay the full training journal."""
import argparse
import subprocess
import sys
from pathlib import Path

from integrity import HERE, atomic, read


def run_python(script, args):
    return subprocess.run([sys.executable, "-B", str(HERE/script), *map(str, args)], check=True)


def replay_single(a, history, frozen):
    if a.revision == "best":
        snap = frozen["arms"][a.arm]
        candidate, expected = snap["candidate"], snap["aggregate"]
    else:
        snap = history[a.arm][a.revision]
        candidate, expected = snap["candidate"], snap["record"]["aggregate"]
    a.output.mkdir(exist_ok=False)
    path = a.output/"candidate.json"
    atomic(path, candidate)
    args = [sys.executable, "-I", "-B", str(HERE/"evaluate_v2.py"), "--lock-sha", frozen["lock"],
            "--workers", str(a.workers), "train", "--candidate", str(path),
            "--output", str(a.output/"evaluation")]
    evaluated = subprocess.run(args)
    if evaluated.returncode and expected is not None:
        evaluated.check_returncode()
    observed = read(a.output/"evaluation/result.json")["aggregate"] if not evaluated.returncode else None
    keys = ("successes", "falls", "invalid", "episodes", "steps", "score")
    deterministic = all(expected[k] == observed[k] for k in keys) if expected and observed else expected == observed
    atomic(a.output/"receipt.json", dict(mode="offline-replay", source_arm=a.arm, source_revision=a.revision,
                                         expected=expected, actual=observed, deterministic=deterministic))
    if not deterministic:
        raise ValueError("replayed training result differs from recorded metrics")


def full(a, history, frozen):
    args = ["--run", a.output, "--workers", a.workers]
    run_python("train_v2.py", [*args, "init", "--mode", "offline", "--lock-sha", frozen["lock"]])
    inputs = a.output/"offline-inputs"
    inputs.mkdir()
    for arm in ("hl", "hl_cem", "cem"):
        for rev, item in sorted(history[arm].items()):
            prop = item["record"]["proposal"]
            if prop["origin"] == "cem-sample":
                seed = prop.get("exploratory_revision")
                run_python("train_v2.py", [*args, "cem", "--arm", arm,
                                           *(["--logic-seed", seed] if seed else [])])
                break
            source, context = inputs/f"{arm}-{rev}.dsl", inputs/f"{arm}-{rev}.json"
            source.write_text(item["candidate"]["source"])
            run_python("train_v2.py", [*args, "context", "--arm", arm, "--output", context])
            run_python("train_v2.py", [*args, "submit", "--arm", arm, "--context", context, "--source", source,
                                     "--origin", "offline-replay", "--rationale", prop["rationale"],
                                     "--prediction", prop["prediction"], "--experience-use",
                                     f"Offline reproduction of {arm}/{rev}: {prop['experience_use']}"])
        for rev, item in history[arm].items():
            old = item["record"]
            observed = read(a.output/arm/"revisions"/rev/"record.json")
            if (old["hashes"] != observed["hashes"] or old["accepted"] != observed["accepted"]
                    or old["best_after"] != observed["best_after"]):
                raise ValueError(f"training reproduction differs at {arm}/{rev}")
    run_python("train_v2.py", [*args, "freeze"])
    repeat = read(a.output/"frozen.json")
    if any(ref["identity"] != repeat["arms"][name]["identity"] for name, ref in frozen["arms"].items()):
        raise ValueError("replayed cohort selected different identities")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence", type=Path, default=HERE/"evidence")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--arm", choices=("fixed", "cem", "hl", "hl_cem"))
    ap.add_argument("--revision", default="best")
    a = ap.parse_args()
    history = read(a.evidence/"training_snapshots.json")
    frozen = read(a.evidence/"frozen.json")
    if a.arm:
        replay_single(a, history, frozen)
    else:
        full(a, history, frozen)
