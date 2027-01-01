"""Regression checks for the sealed evaluator, policy boundary and rollback."""
import shutil
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from integrity import LOCK, PROTOCOL, ROOT, SELECTED, atomic, file_hash, read, verify
from evaluate_v2 import case, ensure_distinct, gates, initial, trials, validate_candidate
from dsl import RuleError, apply, compile_rules
from model import NOMINAL
from train_v2 import best_state, decision, keys
from trial import Landing, floor_contact_indices, robot_for, simulate


class TestPolicy(unittest.TestCase):
    def test_forbidden(self):
        for text in ('import os', 'def sense():\n    command = open("h")',
                     'def phase():\n    contact_scale = roll.real',
                     'def sense():\n    x = 1', 'def sense():\n    xfrc_applied = 1',
                     'def sense():\n    m0 = holdout', 'def sense():\n    m0 = __import__("os")',
                     'def sense():\n    while 1:\n        m0 = 9',
                     'def sense():\n    m0 = x[0]', 'def sense():\n    m0 = 10**9',
                     'def sense(x):\n    command = x', 'def leg():\n    m0 = 1'):
            with self.subTest(text=text), self.assertRaises(RuleError):
                compile_rules(text)
        with self.assertRaises(ValueError):
            validate_candidate(dict(source="", params=read(SELECTED)["params"], friction=.65))
        params = read(SELECTED)["params"]
        params["stride_hz"] = 5000
        with self.assertRaises(ValueError):
            validate_candidate(dict(source="", params=params))

    def test_runtime_guards(self):
        for text, env in (('def sense():\n    m0 = 1 / x', {'x': 0.}),
                          ('def sense():\n    m0 = tmp_missing', {}),
                          ('def sense():\n    m0 = 1e4 * 1e4', {})):
            with self.subTest(text=text), self.assertRaises(RuleError):
                apply(compile_rules(text), "sense", env)
        good = compile_rules('def sense():\n    if vx > 0.1:\n        command = clip(vx, 0, 0.6)')
        self.assertEqual(apply(good, "sense", dict(vx=0.8))["command"], .6)

    def test_invalid_runtime_rollout(self):
        protocol = read(PROTOCOL)
        candidate = read(SELECTED)["params"]
        scenario = case("negative", NOMINAL, .30, .85, 0, 2000, 50)
        r = simulate(scenario, "def sense():\n    command = 1 / t\n", candidate, protocol)
        self.assertTrue(r["invalid"])
        self.assertFalse(r["success"])
        self.assertEqual(r["steps"], 0)
        self.assertEqual(r["failure_time_s"], 0)
        self.assertIn("policy_runtime", r["primary_failure"])


class TestEvaluator(unittest.TestCase):
    def test_lock_and_frozen_source_tamper(self):
        anchor = file_hash(LOCK)
        config = verify(anchor)
        with tempfile.TemporaryDirectory() as loc:
            sandbox = Path(loc)
            for name in ("v2/evaluator.lock.json", *config["files"]):
                dest = sandbox/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, dest)
            verify(anchor, sandbox)
            policy = sandbox/"v2/protocol.json"
            policy.write_text(policy.read_text().replace('"main_required": 22', '"main_required": 1'))
            with self.assertRaisesRegex(ValueError, "frozen file changed"):
                verify(anchor, sandbox)
            copied_lock = sandbox/"v2/evaluator.lock.json"
            copied_lock.write_text(copied_lock.read_text()+" ")
            with self.assertRaisesRegex(ValueError, "lock digest mismatch"):
                verify(anchor, sandbox)

    def test_landing_edges(self):
        foot = Landing()
        self.assertFalse(any(foot.observe(9.99) for _ in range(19)))
        self.assertFalse(any(foot.observe(30.) for _ in range(20)))
        self.assertFalse(any(foot.observe(10.) for _ in range(20)))
        self.assertFalse(any(foot.observe(30.) for _ in range(20)))
        self.assertFalse(any(foot.observe(0.) for _ in range(20)))
        self.assertFalse(any(foot.observe(30.) for _ in range(14)))
        self.assertFalse(foot.observe(29.99))
        self.assertFalse(any(foot.observe(30.) for _ in range(14)))
        self.assertTrue(foot.observe(30.))
        self.assertFalse(foot.observe(100.))

    def test_real_contact_friction_and_negative_verification(self):
        for mu in (.65, .85, 1.05):
            robot = robot_for(mu)
            data = mujoco.MjData(robot.model)
            robot.reset(data, NOMINAL)
            data.qpos[2] -= .04
            mujoco.mj_forward(robot.model, data)
            contacts, _, wrong = floor_contact_indices(robot, data, mu)
            self.assertGreater(len(contacts), 0)
            self.assertFalse(wrong)
            for index, _, _ in contacts:
                np.testing.assert_allclose(data.contact[index].friction[:2], mu, rtol=0, atol=1e-12)
            self.assertTrue(floor_contact_indices(robot, data, mu+.123)[2])

    def test_training_initials_and_numeric_dedup(self):
        protocol = read(PROTOCOL)
        states = [initial(seed, protocol) for seed in protocol["training"]["seeds"]]
        self.assertEqual(len(trials(protocol)), 9)
        ensure_distinct(states, 1e-12)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            ensure_distinct(states + [initial(protocol["training"]["seeds"][0], protocol)], 1e-12)
        self.assertEqual({r["push_y_n"] for r in trials(protocol)}, {-20, 0, 20})

    def test_gates_require_every_cell_and_each_speed(self):
        p = read(PROTOCOL)
        entries = [
            dict(scenario=dict(id=f"M{i}{j}{k}", friction=mu, push_y_n=push),
                 metrics=dict(success=not (i == 0 and j == 0 and k < 2)))
            for i, mu in enumerate((.65, .85, 1.05))
            for j, push in enumerate((0, -30, 30))
            for k in range(3)
        ] + [
            dict(scenario=dict(id=f"X{i}{j}", command_mps=speed), metrics=dict(success=(i == 0 or j == 0)))
            for i, speed in enumerate((.2, .4)) for j in range(3)
        ]
        result = gates(entries, p)
        self.assertEqual(result["main"], 25)
        self.assertFalse(result["main_pass"])
        self.assertFalse(result["speed_pass"])


class TestBest(unittest.TestCase):
    def test_falls_invalid_and_ties_cannot_replace_best(self):
        base = dict(successes=9, falls=0, invalid=0, score=120)
        for m in (dict(base, falls=1, score=122), dict(base, invalid=1, score=122), base,
                  dict(base, successes=8, score=130), dict(base, score=119)):
            self.assertFalse(decision(m, base)[0])
        self.assertTrue(decision(dict(base, score=121), base)[0])

    def test_rejected_journal_and_atomic_recovery(self):
        with tempfile.TemporaryDirectory() as loc:
            root = Path(loc)
            cand = dict(source="", params=read(SELECTED)["params"])
            baseline = dict(**keys(cand), candidate=cand, revision="baseline", aggregate=dict(),
                            evaluation="fixed/evaluation/result.json")
            folder = root/"hl"
            rev = folder/"revisions"/"001"
            rev.mkdir(parents=True)
            best = folder/"best.json"
            atomic(folder/"initial.json", baseline)
            atomic(best, baseline)
            fixed_hash = file_hash(best)
            candidate = dict(cand, source="def phase():\n    contact_scale = 0.8\n")
            atomic(rev/"candidate.json", candidate)
            record = dict(best_before=baseline["identity"], accepted=False)
            atomic(rev/"record.json", record)
            self.assertEqual(best_state(root, "hl"), baseline)
            self.assertEqual(file_hash(best), fixed_hash)
            atomic(rev/"record.json", dict(record, accepted=True, hashes=keys(candidate),
                                           aggregate={}, evaluation="r1"))
            with self.assertRaisesRegex(ValueError, "committed history"):
                best_state(root, "hl", repair=False)
            self.assertEqual(best_state(root, "hl")["candidate"], candidate)


if __name__ == "__main__":
    unittest.main()
