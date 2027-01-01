"""Load the repository MJCF and make the named position-to-torque mapping."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SCENE = HERE.parents[1] / "unitree_robots/g1/scene.xml"
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
       "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = tuple(f"{side}_{joint}" for side in SIDES for joint in LEG) + WAIST + tuple(
    f"{side}_{joint}" for side in SIDES for joint in ARM)
NEUTRAL = np.array([0.0] * 15 + [.2, .2, 0, 1.28, 0, 0, 0] + [.2, -.2, 0, 1.28, 0, 0, 0])
NOMINAL = {"name": "nominal", "rpy_deg": [0, 0, 0], "velocity": [0, 0, 0, 0, 0, 0]}
TRAIN_STATES = (NOMINAL, {"name": "train_roll", "rpy_deg": [.45, -.25, 0],
                          "velocity": [.025, -.018, 0, .025, .015, 0]},
                {"name": "train_pitch", "rpy_deg": [-.4, .55, 0],
                 "velocity": [-.018, .012, 0, -.025, -.02, .01]})
# Keep the entire trial on the scene's existing flat floor, away from obstacles.
START_XYZ = (-10.0, 0.0, .793)


class Robot:
    def __init__(self):
        model = self.model = mj.MjModel.from_xml_path(str(SCENE))
        if (model.nq, model.nv, model.nu, model.opt.timestep) != (36, 35, 29, .002):
            raise ValueError("Expected the native floating-base 29-DoF 2 ms scene")
        root = model.joint("floating_base_joint")
        if (root.type[0], root.qposadr[0], root.dofadr[0]) != (mj.mjtJoint.mjJNT_FREE, 0, 0):
            raise ValueError("Unexpected floating joint")
        actuators = [model.actuator(name).id for name in JOINTS]
        joints = [model.joint(name + "_joint").id for name in JOINTS]
        self.actuators = np.array(actuators)
        self.qpos = model.jnt_qposadr[joints]
        self.qvel = model.jnt_dofadr[joints]
        self.target_lo, self.target_hi = model.jnt_range[joints].T.copy()
        if not (np.all(model.actuator_trnid[actuators, 0] == joints)
                and np.all(model.actuator_trntype[actuators] == mj.mjtTrn.mjTRN_JOINT)
                and np.all(model.actuator_gaintype[actuators] == mj.mjtGain.mjGAIN_FIXED)
                and np.all(model.actuator_gainprm[actuators, 0] == 1)
                and np.all(model.actuator_biastype[actuators] == mj.mjtBias.mjBIAS_NONE)
                and np.all(model.actuator_gear[actuators, 0] == 1)
                and np.all(model.actuator_ctrllimited[actuators])
                and np.all(model.jnt_actfrclimited[joints])):
            raise ValueError("Expected unit-gear torque motors with actuator and joint limits")
        ctrl = model.actuator_ctrlrange[actuators]
        joint_limits = model.jnt_actfrcrange[joints]
        self.lo = np.maximum(ctrl[:, 0], joint_limits[:, 0])
        self.hi = np.minimum(ctrl[:, 1], joint_limits[:, 1])
        force_limited = model.actuator_forcelimited[actuators].astype(bool)
        force = model.actuator_forcerange[actuators]
        self.lo[force_limited] = np.maximum(self.lo[force_limited], force[force_limited, 0])
        self.hi[force_limited] = np.minimum(self.hi[force_limited], force[force_limited, 1])
        self.foot_body = [model.body(side + "_ankle_roll_link").id for side in SIDES]
        self.floor = model.geom("floor").id
        self.foot_geom = {}
        for geom in range(model.ngeom):
            body = model.geom_bodyid[geom]
            if body in self.foot_body and model.geom_contype[geom] != 0:
                self.foot_geom[geom] = self.foot_body.index(body)
        self.force = np.zeros(6)

    def reset(self, data, state):
        mj.mj_resetData(self.model, data)
        data.qpos[:3] = START_XYZ
        data.qpos[3:7] = Rotation.from_euler("xyz", state["rpy_deg"], degrees=True).as_quat(
            scalar_first=True)
        data.qpos[self.qpos] = NEUTRAL
        data.qvel[:6] = state["velocity"]
        mj.mj_forward(self.model, data)

    def torques(self, data, target, kp, kd):
        target = np.clip(target, self.target_lo, self.target_hi)
        torque = kp * (target - data.qpos[self.qpos]) - kd * data.qvel[self.qvel]
        data.ctrl[self.actuators] = np.clip(torque, self.lo, self.hi)

    def contacts(self, data, measure_slip=True):
        forces = [0., 0.]
        slip = [0., 0.]
        forbidden = False
        for i in range(data.ncon):
            contact = data.contact[i]
            first, second = contact.geom
            if first != self.floor and second != self.floor:
                # Non-floor terrain counts as an invalid rollout.
                if self.model.geom_bodyid[first] == 0 or self.model.geom_bodyid[second] == 0:
                    forbidden = True
                continue
            geom = second if first == self.floor else first
            side = self.foot_geom.get(geom)
            mj.mj_contactForce(self.model, data, i, self.force)
            load = self.force[0]
            if side is None:
                forbidden |= load > 1.
            elif load > 0:
                forces[side] += load
                if measure_slip:
                    body = self.foot_body[side]
                    wx, wy, wz, vx, vy, _ = data.cvel[body]
                    dx, dy, dz = contact.pos - data.subtree_com[1]
                    slip[side] += load * np.hypot(vx + wy*dz - wz*dy, vy + wz*dx - wx*dz)
        return forces, [s/max(f, 1e-9) for s, f in zip(slip, forces)], forbidden
