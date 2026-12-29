"""Command-relative heading hold for the v18 walker. No global frame input."""
import math

import numpy as np

DT = .005
DECIMATION = 4
MIN_SPEED = .25
GAIN = 2.
LIMIT = .60
DEADBAND = .10
MIN_DENOM = .5


class ForwardHeading:
    """200 Hz gyro/gravity integration, consumed a full control tick late.

    Feed the *original* body twist every tick. Explicitly reset on a new
    command (even at the same speed), episode boundary or policy change.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.angle = self.delayed = 0.
        self.speed = None
        self.rates = []

    def sample(self, omega_yz, up_yz):
        if self.speed is None:
            return
        dot = float(omega_yz @ up_yz)
        denom = float(up_yz @ up_yz)
        if not math.isfinite(dot + denom) or len(self.rates) >= DECIMATION:
            self.reset()
            raise ValueError("Invalid heading sample or clock")
        self.rates.append(dot / max(MIN_DENOM, denom))

    def request(self, twist):
        vx, vy, wz = twist
        if not np.isfinite(twist).all():
            self.reset()
            raise ValueError("Invalid requested twist")
        if vx < MIN_SPEED or vy != 0. or wz != 0.:
            self.reset()
            return float(wz)
        if vx != self.speed:
            self.reset()
            self.speed = vx
        else:
            if len(self.rates) != DECIMATION:
                self.reset()
                raise ValueError("Missing 200 Hz heading samples")
            self.delayed = self.angle
            self.angle += sum(self.rates) * DT
            self.rates.clear()
        error = math.atan2(math.sin(self.delayed), math.cos(self.delayed))
        error = math.copysign(max(0., abs(error) - DEADBAND), error)
        return max(-LIMIT, min(LIMIT, -GAIN * error))
