"""Work out where the white bar has dragged the slot box to.

The box only stands on the table, it is very light, and the bar has very little clearance in the slot. So the path the
hand took while holding the bar determines where the box is:
while the bar does not touch the slot walls the box stays, once it touches them the box is pushed along. The servos are
read 50 times a second, so replaying those readings tells where the box ended up, without needing to feel any force.
"""
from __future__ import annotations

import numpy as np

from .slots import Slots

REACH = 17.0        # how hard the box is to turn: turning 1 radian is like translating this many mm (bottom 50 x 40 mm, evenly loaded)


class BoxTrack:
    """At the start it is unknown which way the bar sits in the slot, so many possibilities are tracked at once. After a push or two they merge."""

    def __init__(self, geo: Slots, side: str, bar_xy, bar_yaw, count: int = 60, seed: int = 0):
        self.geo, self.off = geo, geo.y(side)
        l, t = geo.bar[0] / 2, geo.bar[1] / 2
        # all four corners of the bar must be inside the slot: offset along it ± half thickness x twist within the end clearance, across it ± half length x twist within the side clearance
        self.a = np.array([[sx, 0, sp * t] for sx in (1, -1) for sp in (1, -1)] + [[0, sy, sp * l] for sy in (1, -1) for sp in (1, -1)], float)
        self.g = np.r_[np.full(4, geo.end_gap), np.full(4, geo.side_gap)]
        self.b = np.c_[self.a[:, 0], self.a[:, 1], (self.a[:, 2] - self.a[:, 0] * self.off) / REACH]         # how much each of the above changes when the box moves a little
        self.n2 = (self.b ** 2).sum(1)
        rng, some = np.random.default_rng(seed), np.zeros((0, 3))
        while len(some) < count:
            p = rng.uniform(-1, 1, (4 * count, 3)) * [geo.end_gap, geo.side_gap, geo.side_gap / l]
            some = np.vstack([some, p[(p @ self.a.T <= self.g).all(1)]])
        yaw = bar_yaw - some[:count, 2]
        self.box = np.c_[np.asarray(bar_xy, float) - self._out(some[:count, :2] + [0, self.off], yaw), yaw]      # (x, y, heading in radians) of the box in each possibility

    @staticmethod
    def _out(p, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]]

    def offset(self, bar_xy, bar_yaw) -> np.ndarray:
        """(mm along the slot, mm across it, twist in radians) of the bar relative to the slot centre, one row per possibility."""
        d = self._out(np.asarray(bar_xy, float) - self.box[:, :2], -self.box[:, 2])
        return np.c_[d[:, 0], d[:, 1] - self.off, bar_yaw - self.box[:, 2]]

    def move(self, bar_xy, bar_yaw):
        """The bar has reached a new position. The box moves only if it must, and with the least effort."""
        short = self.offset(bar_xy, bar_yaw) @ self.a.T - self.g
        if (short <= 0).all():
            return
        force, step = np.zeros_like(short), np.zeros((len(short), 3))
        for _ in range(25):
            for i in range(8):
                new = np.maximum(0.0, force[:, i] + (short[:, i] - step @ self.b[i]) / self.n2[i])
                step += (new - force[:, i])[:, None] * self.b[i]
                force[:, i] = new
        self.box[:, :2] += self._out(step[:, :2], self.box[:, 2])
        self.box[:, 2] += step[:, 2] / REACH

    def slot(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Slot centre, slot heading (radians), and the largest disagreement between the possibilities (mm, mm, radians)."""
        centre = self.box[:, :2] + self._out(np.tile([0.0, self.off], (len(self.box), 1)), self.box[:, 2])
        return centre.mean(0), float(self.box[:, 2].mean()), np.r_[np.ptp(centre, axis=0), np.ptp(self.box[:, 2])]
