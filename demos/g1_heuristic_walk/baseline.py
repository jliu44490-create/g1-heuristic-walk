"""Forward-walking subset adapted from Lixin Xu, MIT, see third_party/."""
from math import cos, sin

import numpy as np

from model import NEUTRAL

KP = np.full(29, 500.)
KD = np.array([10.319, 15.803, 5.784, 9.0796, 4.9239, 4.5444] * 2
              + [10.263, 16.198, 9.280]
              + [10.818, 9.970, 7.347, 7.111, 4.553, 4.957, 4.738] * 2)


def unit(value):
    return min(1., max(0., value))


def body_motion(data):
    qw, qx, qy, qz = data.qpos[3:7]
    vx, vy = data.qvel[:2]
    # Yaw-compensated small-angle tilt and heading-frame velocity.
    roll = 2*(qw*qx + qz*qy)
    pitch = 2*(qw*qy - qz*qx)
    c, s = qw*qw - qz*qz, 2*qw*qz
    return roll, pitch, c*vx + s*vy, c*vy - s*vx


class Baseline:
    def __init__(self, robot):
        self.robot = robot
        self.phase = self.crouch = self.walk = self.speed = 0.
        self.target = NEUTRAL.copy()

    def control(self, data, contacts):
        self.robot.torques(data, self.targets(data), KP, KD)

    def targets(self, data):
        roll, pitch, vx, vy = body_motion(data)
        command = .52 if data.time >= 1.2 else 0.
        fast = unit(max(self.speed, vx) - .5)
        self.speed += .001 * min(.7 + 2*(self.speed < .5), max(-1., 4*(command-self.speed)))
        drive = .004*(33*self.speed**2 + 9*vx**2 > .1)
        self.crouch = unit(self.crouch + drive - .002)
        self.walk = unit(self.walk + drive*(self.crouch > .6) - .002)
        self.phase += .03*(70/64 + 26/64*fast)*(self.walk > 0)
        knee = 26/64*self.crouch - .05*fast
        lean = 3/64*self.crouch
        error = pitch + lean
        offset = 73/64*fast - 20/64
        for i, sign in enumerate((1, -1)):
            swing = unit((sign*sin(self.phase) + offset)/(1 + offset))
            stance = 1 - swing
            toe = unit(self.speed-.5)*unit(sign*cos(self.phase))*stance
            lift = self.walk*(14/64 + 30/64*fast)*swing
            stride = self.walk*self.speed*(11/64 - .04*self.speed)*sign*cos(self.phase+.8)
            hip_roll = .02*sign*self.crouch + self.walk*swing*(.2*vy-roll) - .1*stance*roll
            correction = .2*stance*error
            self.target[6*i:6*i+6] = (
                (46/64-1)*knee + .5*lean + stride + correction - self.walk*swing*error,
                hip_roll, 0., knee + lift - .5*toe,
                -46/64*knee - 58/64*lift + .1*(toe + min(1., max(0., vx-command))) + correction,
                -.7*hip_roll,
            )
            self.target[16 + 7*i] = .2 - .6*stride
            self.target[19 + 7*i] = 1.4
        self.target[12:15] = (0., -.2*roll, -.2*error)
        return self.target
