"""V1 closed loop and numeric edit points. Torque authority stays with Robot."""
from math import cos, pi, sin

from baseline import body_motion, unit
from controller import Controller, PARAMETERS
from dsl import apply, clamp, compile_rules

MEMORY = tuple(f"m{i}" for i in range(8))


def validate_params(p):
    if type(p) is not dict or p.keys() != PARAMETERS.keys():
        raise ValueError("parameter names differ from released V1")
    for name, value in p.items():
        low, high = PARAMETERS[name][1:3]
        if type(value) not in (float, int) or not low <= value <= high:
            raise ValueError(f"{name}: expected scalar in [{low}, {high}]")


def make_policy(robot, source, params, command):
    validate_params(params)
    return EditableController(robot, params, compile_rules(source), command) if source.strip() else Controller(robot, params)


class EditableController(Controller):
    def __init__(self, robot, params, stages, command):
        super().__init__(robot, params)
        self.stages = stages
        self.command_mps = command
        self.memory = dict.fromkeys(MEMORY, 0.)

    def control(self, data, force):
        p = self.p
        roll, pitch, vx, vy = map(float, body_motion(data))
        wx, wy, wz = map(float, data.qvel[3:6])
        roll += p["roll_rate_s"]*wx
        pitch += p["pitch_rate_s"]*wy
        qw, _, _, qz = map(float, data.qpos[3:7])
        heading = 2*qw*qz
        x, y, z = map(float, data.qpos[:3])
        world_vx, world_vy = map(float, data.qvel[:2])
        command = .52 if data.time >= 1.2 else 0.
        env = dict(t=float(data.time), dt=float(self.dt), command_mps=self.command_mps,
                   x=x, y=y, z=z, world_vx=world_vx, world_vy=world_vy, roll=roll,
                   pitch=pitch, vx=vx, vy=vy, wx=wx, wy=wy, wz=wz, heading=heading,
                   left_n=float(force[0]), right_n=float(force[1]), speed=self.speed,
                   phase=self.phase, walk=self.walk, crouch=self.crouch, command=command,
                   **self.memory)
        apply(self.stages, "sense", env)
        self.memory.update((key, clamp(env[key], -10., 10.)) for key in MEMORY)
        env.update(self.memory)
        command = clamp(env["command"], 0., .85)
        self.speed += .001 * min(.7 + 2*(self.speed < .5), max(-1., 4*(command-self.speed)))
        drive = .004*(33*self.speed**2 + 9*vx**2 > .1)
        self.crouch = unit(self.crouch + drive - .002)
        self.walk = unit(self.walk + drive*(self.crouch > .6) - .002)
        env.update(speed=self.speed, walk=self.walk, crouch=self.crouch)

        wave, slope = sin(self.phase), cos(self.phase)
        side = 0 if wave >= 0 else 1
        stance_load = unit(force[1-side]/200.)
        swing_load = unit(force[side]/140.)
        rising = slope*(1 if side == 0 else -1) > 0
        contact_scale = (1. - .55*p["contact_feedback"]*(1.-stance_load)
                         if rising else 1. + .50*p["contact_feedback"]*swing_load)
        if "phase" in self.stages:
            phase = dict(env, contact_scale=contact_scale, stance_load=float(stance_load),
                         swing_load=float(swing_load), rising=rising, wave=wave, slope=slope, side=side)
            contact_scale = clamp(apply(self.stages, "phase", phase)["contact_scale"], .1, 2.)
        if self.walk > 0.:
            self.phase += self.dt * (2*pi*p["stride_hz"]) * contact_scale
        env["phase"] = self.phase
        wave = sin(self.phase)
        step_wave = cos(self.phase + .8)
        knee = .40625*self.crouch
        lean = p["lean_rad"]*self.crouch
        pitch_error = pitch + lean
        speed_error = min(.65, max(-.30, vx - command))
        lateral = vy + p["lane_feedback"]*y
        yaw_error = heading + .13*wz + p["heading_lane_gain"]*y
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
            hip_pitch = (-.28125*knee + .5*lean + stride + correction
                         - self.walk*swing*pitch_error - hip_bend)
            hip_yaw = p["heading_feedback"]*self.walk*yaw_error
            ankle_pitch = (-.71875*knee - (.90625-p["lift_hip_share"])*lift
                           + p["speed_feedback"]*speed_error*self.crouch + correction)
            targets = (hip_pitch, hip_roll, hip_yaw, knee + lift, ankle_pitch, -.7*hip_roll)
            if "leg" in self.stages:
                names = ("hip_pitch", "hip_roll", "hip_yaw", "knee_target", "ankle_pitch", "ankle_roll")
                leg = dict(env, sign=sign, i=i, swing=swing, stance=stance,
                           load_blend=float(load_blend), lift=lift, stride=stride,
                           pitch_error=pitch_error, speed_error=speed_error,
                           lateral=lateral, yaw_error=yaw_error, **dict(zip(names, targets)))
                apply(self.stages, "leg", leg)
                targets = tuple(leg[name] for name in names)
            self.target[6*i:6*i+6] = targets
            self.target[16+7*i] = .2 - .6*stride
            self.target[19+7*i] = 1.4
        waist = (-.18*yaw_error, -.20*roll, -.20*pitch_error)
        if "waist" in self.stages:
            names = ("waist_yaw", "waist_roll", "waist_pitch")
            stage = dict(env, pitch_error=pitch_error, yaw_error=yaw_error, **dict(zip(names, waist)))
            apply(self.stages, "waist", stage)
            waist = tuple(stage[name] for name in names)
        self.target[12:15] = waist
        self.robot.torques(data, self.target, self.kp, self.kd)
