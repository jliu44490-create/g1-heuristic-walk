"""Contact-aware symmetric gait derived from the forward baseline (MIT)."""
from math import cos, pi, sin

import numpy as np

from baseline import KD, KP, body_motion, unit
from model import NEUTRAL

# Physical units in the names when applicable. Knee lift and stride are joint
# angles, rather than prescribed Cartesian motion or hand-set root displacement.
PARAMETERS = {
    #                       initial   lower   upper  CEM std
    "stride_hz":            (2.30,    1.45,   3.05,  .23),
    "stride_rad_per_mps":   (.156,     .09,    .36,  .055),
    "knee_lift_rad":        (.43,      .24,    .78,  .10),
    "lift_hip_share":       (.29,      .04,    .56,  .085),
    "pitch_rate_s":         (.050,     .00,    .17,  .035),
    "roll_rate_s":          (.045,     .00,    .16,  .025),
    "speed_feedback":       (.14,      .02,    .42,  .08),
    "lateral_feedback":     (.21,      .09,    .42,  .06),
    "contact_feedback":     (.48,      .08,   1.35,  .24),
    "support_roll_rad":     (.014,    -.05,    .08,  .025),
    "lean_rad":             (.048,     .00,    .13,  .025),
    "roll_width_rad":       (.025,     .00,    .10,  .02),
    "swing_offset":         (-.26,    -.50,    .07,  .07),
    "motor_kp_scale":       (.84,      .48,   1.15,  .10),
    "motor_kd_scale":       (1.09,     .65,   1.65,  .16),
    "heading_feedback":    (-.12,    -.42,    .10,  .13),
    "lane_feedback":        (.32,     -.35,   1.30,  .40),
    "heading_lane_gain":    (.26,     -.20,    .85,  .28),
}
DEFAULTS = {name: spec[0] for name, spec in PARAMETERS.items()}


class Controller:
    def __init__(self, robot, params):
        if params.keys() != PARAMETERS.keys():
            raise ValueError("Unexpected controller parameters")
        for name, value in params.items():
            if not PARAMETERS[name][1] <= value <= PARAMETERS[name][2]:
                raise ValueError(f"Parameter outside bounds: {name}={value}")
        self.robot, self.p = robot, params
        self.phase = self.crouch = self.walk = self.speed = 0.
        self.kp, self.kd = KP * params["motor_kp_scale"], KD * params["motor_kd_scale"]
        self.target = NEUTRAL.copy()
        self.dt = robot.model.opt.timestep

    def control(self, data, force):
        p = self.p
        roll, pitch, vx, vy = body_motion(data)
        wx, wy, wz = data.qvel[3:6]
        roll += p["roll_rate_s"]*wx
        pitch += p["pitch_rate_s"]*wy
        command = .52 if data.time >= 1.2 else 0.
        self.speed += .001 * min(.7 + 2*(self.speed < .5), max(-1., 4*(command-self.speed)))
        drive = .004*(33*self.speed**2 + 9*vx**2 > .1)
        self.crouch = unit(self.crouch + drive - .002)
        self.walk = unit(self.walk + drive*(self.crouch > .6) - .002)

        # Slow swing onset on an unloaded opposite foot. Speed the descending
        # phase when touchdown comes early. No forced phase skips or resets.
        wave, slope = sin(self.phase), cos(self.phase)
        side = 0 if wave >= 0 else 1
        stance_load = unit(force[1-side]/200.)
        swing_load = unit(force[side]/140.)
        rising = slope*(1 if side == 0 else -1) > 0
        contact_scale = (1. - .55*p["contact_feedback"]*(1.-stance_load)
                         if rising else 1. + .50*p["contact_feedback"]*swing_load)
        if self.walk > 0.:
            self.phase += self.dt * (2*pi*p["stride_hz"]) * contact_scale
        wave = sin(self.phase)
        step_wave = cos(self.phase + .8)
        knee = .40625*self.crouch
        lean = p["lean_rad"]*self.crouch
        pitch_error = pitch + lean
        speed_error = min(.65, max(-.30, vx - command))
        qw, _, _, qz = data.qpos[3:7]
        heading = 2*qw*qz
        # Lean and turn toward the nominal straight lane using lateral pose,
        # angular velocity and body-frame lateral velocity as feedback.
        lateral = vy + p["lane_feedback"]*data.qpos[1]
        yaw_error = heading + .13*wz + p["heading_lane_gain"]*data.qpos[1]
        for i, sign in enumerate((1, -1)):
            swing = unit((sign*wave + p["swing_offset"])/(1. + p["swing_offset"]))
            stance = 1. - swing
            load_blend = unit(force[i]/220.)
            lift = self.walk*p["knee_lift_rad"]*swing
            hip_bend = p["lift_hip_share"]*lift
            stride = self.walk * (self.speed*p["stride_rad_per_mps"]
                                  - .05*speed_error)*sign*step_wave
            hip_roll = (p["roll_width_rad"]*sign*self.crouch
                        + self.walk*swing*(p["lateral_feedback"]*lateral-roll)
                        - (.1*stance + p["support_roll_rad"]*load_blend)*roll)
            correction = .20*stance*pitch_error
            self.target[6*i:6*i+6] = (
                -.28125*knee + .5*lean + stride + correction
                - self.walk*swing*pitch_error - hip_bend,
                hip_roll, p["heading_feedback"]*self.walk*yaw_error, knee + lift,
                -.71875*knee - (.90625-p["lift_hip_share"])*lift
                + p["speed_feedback"]*speed_error*self.crouch + correction,
                -.7*hip_roll,
            )
            self.target[16+7*i] = .2 - .6*stride
            self.target[19+7*i] = 1.4
        self.target[12:15] = (-.18*yaw_error, -.20*roll, -.20*pitch_error)
        self.robot.torques(data, self.target, self.kp, self.kd)
