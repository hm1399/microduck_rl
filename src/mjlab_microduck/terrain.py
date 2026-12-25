"""Geometry shared by the training tiles and independent BAM replay courses."""
from math import atan2, cos, hypot, sin


def deck(x0: float, z0: float, x1: float, z1: float, width: float, y: float = 0.0):
    """MuJoCo box whose *top* joins (x0,z0) and (x1,z1) exactly, in metres."""
    if x1 <= x0 or width <= 0:
        raise ValueError("Expected positive deck length and width")
    angle = atan2(z1 - z0, x1 - x0)
    half = 0.05
    # Rotate about -Y. Translate along the negative surface normal so the
    # leading and trailing corners meet their neighbours without a step.
    return dict(
        pos=((x0 + x1) / 2 + half * sin(angle), y, (z0 + z1) / 2 - half * cos(angle)),
        size=(hypot(x1 - x0, z1 - z0) / 2, width / 2, half),
        quat=(cos(angle / 2), 0.0, -sin(angle / 2), 0.0),
    )
