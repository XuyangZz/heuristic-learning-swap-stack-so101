"""Adds a slot box and a white bar to the simulated bench, for task 2. The box just sits on the table and slides when pushed, as on site."""
from __future__ import annotations

import mujoco
import numpy as np

from gso101.slots import SIDES, Slots
from sim.world import STIFF, SimWorld, StickyJoints          # noqa: F401  also imported from here elsewhere

HARD = 'contype="1" conaffinity="7" solref="0.004 1" solimp="0.97 0.995 0.0005"'


def _box(geo: Slots, friction: float, grams: float) -> str:
    """The box is built from a floor, three long walls and end walls, leaving two slots. Each slot hides a plug that is normally not in play."""
    (l, w, h), (sl, sw, depth) = geo.box, geo.slot
    out, density = [], grams / (l * w * h - 2 * sl * sw * depth) * 1e6

    def block(x, y, z, lx, ly, lz, extra=f'rgba="0.95 0.95 0.95 1" density="{density}"'):
        out.append(f'<geom type="box" pos="{x / 1000} {y / 1000} {z / 1000}" size="{lx / 2000} {ly / 2000} {lz / 2000}" '
                   f'friction="{friction} 0.01 0.001" {HARD} {extra}/>')

    block(0, 0, (h - depth) / 2, l, w, h - depth, f'name="box_floor" rgba="0.95 0.95 0.95 1" density="{density}"')
    mid, edge = geo.pitch / 2, geo.wall / 2 + sw
    for y0, y1 in ((-w / 2, -edge), (-geo.wall / 2, geo.wall / 2), (edge, w / 2)):
        block(0, (y0 + y1) / 2, h - depth / 2, l, y1 - y0, depth)
    end = (l - sl) / 2
    for side in (-1, 1):
        for y in (-mid, mid):
            block(side * (sl + end) / 2, y, h - depth / 2, end, sw, depth)
    for side in SIDES:
        block(0, geo.y(side), h - depth / 2, sl, sw, depth, f'name="plug_{side}" rgba="0.35 0.35 0.35 0" mass="0"')
    return "".join(out)


def _bar(geo: Slots, friction: float, chamfer: float, sticker: dict | None) -> tuple[str, str]:
    l, t, h = (v / 2000 for v in geo.bar)
    look = f'rgba="0.94 0.94 0.92 1" density="700" friction="{friction} 0.01 0.001" {HARD}'
    asset, shape = "", f'<geom name="bar" type="box" size="{l} {t} {h}" {look}/>'
    if chamfer:                          # a bar with its bottom edges sanded
        c = chamfer / 1000
        ring = lambda z, cut: [(sx * (l - cut), sy * (t - cut), z) for sx in (-1, 1) for sy in (-1, 1)]
        points = ring(-h, c) + ring(-h + 2 * c, 0) + ring(h, 0)
        asset = '<asset><mesh name="bar" vertex="' + " ".join(f"{v:.6f}" for p in points for v in p) + '"/></asset>'
        shape = f'<geom name="bar" type="mesh" mesh="bar" {look}/>'
    if sticker:
        shape += (f'<geom type="box" size="{sticker["length_mm"] / 2000} {sticker["width_mm"] / 2000} 0.0001" pos="0 0 {h + 0.0001}" '
                  'rgba="0.12 0.35 0.75 1" contype="0" conaffinity="0" mass="0"/>')
    return f'<body name="bar" pos="0 0 0.2"><freejoint/>{shape}</body>', asset


STACK = ((39.5, 15.0), (35.5, 12.0), (27.0, 37.0))        # the finished stack of task 3: (diameter, height) mm of each layer, bottom to top, 64 in all


def _things(things) -> str:
    """Other things placed on the table, each (x, y, ((diameter, height), ...)), stacked layer by layer from the bottom. They move when touched; tests use them to see whether the arm hit them."""
    out = []
    for i, (x, y, layers) in enumerate(things):
        z, body = 0.0, ""
        for d, h in layers:
            body += f'<geom type="cylinder" size="{d / 2000} {h / 2000}" pos="0 0 {(z + h / 2) / 1000}" rgba="0.95 0.95 0.95 1" density="600" friction="0.4 0.01 0.001" {HARD}/>'
            z += h
        out.append(f'<body name="thing{i}" pos="{x / 1000} {y / 1000} 0"><freejoint/>{body}</body>')
    return "".join(out)


class SlotWorld(SimWorld):
    def __init__(self, task: dict, geo: Slots | None = None, box=(225.0, 0.0, 0.0), bar="left", friction=0.35, sticker=False, box_g=30.0, desk=0.4, things=(), **kw):
        """geo are the true sizes of the objects, by default as in the config; pass other values to try what measuring them wrong does.

        box_g is the box's weight, desk the friction between box bottom and mat; neither was measured, so vary them when testing. A very heavy box (a few kg) is as good as glued down.
        things are other things placed on the table, see _things.
        """
        self.geo = geo or Slots.from_task(task)
        body, asset = _bar(self.geo, friction, task["bar"].get("chamfer_mm", 0.0), task["sticker"] if sticker else None)
        slide = f'<contact><pair geom1="table" geom2="box_floor" friction="{desk} {desk} 0.005 0.0001 0.0001" solref="0.004 1" solimp="0.97 0.995 0.0005"/></contact>'
        super().__init__(cube=(560, -250, 0), plate=(560, 250), assets=asset + slide,
                         bodies=f'<body name="slots" pos="0 0 0.3"><freejoint/>{_box(self.geo, friction, box_g)}</body>{body}{_things(things)}', **kw)
        self._home = [(float(x), float(y)) for x, y, _ in things]
        for i, (x, y) in enumerate(self._home):
            self._put(f"thing{i}", x, y, 0.05, 0.0)
        self._switch_plugs()
        # with default settings friction "creeps": with one end of the bar against something it turns a degree or two a second between the fingers, far below the slipping force.
        # compared repeatedly from one saved state: with a larger impratio it moves only about 0.2 degrees in 3 s, matching real static friction
        self.model.opt.impratio, self.model.opt.noslip_iterations = 500, 100
        self.set_box(*box, bar)

    def _put(self, name, x, y, z, yaw_deg):
        j, a = self.model.body(name).jntadr[0], np.radians(yaw_deg) / 2
        i, d = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
        self.data.qpos[i:i + 7] = [x / 1000, y / 1000, (self.table_z + z) / 1000, np.cos(a), 0, 0, np.sin(a)]
        self.data.qvel[d:d + 6] = 0

    def set_box(self, x, y, yaw_deg, bar):
        """Place the box and stand the bar in the bar slot. yaw_deg is the heading of the slots' long side (far end)."""
        with self._lock:
            a, side = np.radians(yaw_deg), self.geo.y(bar)
            self._put("slots", x, y, 0.05, yaw_deg)
            self._put("bar", x - np.sin(a) * side, y + np.cos(a) * side, self.geo.box[2] - self.geo.slot[2] + self.geo.bar[2] / 2 + 0.2, yaw_deg)
            mujoco.mj_forward(self.model, self.data)
            for _ in range(100):
                mujoco.mj_step(self.model, self.data)

    def move_box(self, x, y, yaw_deg):
        """Move only the box, leave the bar alone."""
        with self._lock:
            self._put("slots", x, y, 0.05, yaw_deg)
            mujoco.mj_forward(self.model, self.data)

    @property
    def box(self) -> tuple[float, float, float]:
        """The box's true (x, y, heading) now."""
        b = self.data.body("slots")
        r = b.xmat.reshape(3, 3)
        return float(b.xpos[0] * 1000), float(b.xpos[1] * 1000), float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))

    def disturbed(self) -> float:
        """The most any other thing was moved or tipped (mm or degrees). Near 0 if untouched."""
        worst = 0.0
        for i, (x, y) in enumerate(self._home):
            b = self.data.body(f"thing{i}")
            worst = max(worst, float(np.hypot(b.xpos[0] * 1000 - x, b.xpos[1] * 1000 - y)), float(np.degrees(np.arccos(np.clip(b.xmat[8], -1, 1)))))
        return worst

    def _switch_plugs(self, *on):
        for side in SIDES:
            g = self.model.geom(f"plug_{side}")
            g.contype[0], g.conaffinity[0], g.rgba[3] = (1, 7, 1.0) if side in on else (0, 0, 0.0)

    def plug(self, *sides: str):
        """Plug slots so the bar cannot go in however it tries."""
        with self._lock:
            self._switch_plugs(*sides)

    def bar_state(self):
        """The bar's true state: (x, y) in box coordinates, bottom above the slot floor, twist and tilt relative to the box. For tests and scoring only."""
        b, s = self.data.body("bar"), self.data.body("slots")
        turn = s.xmat.reshape(3, 3).T
        d, r = turn @ (b.xpos - s.xpos) * 1000, turn @ b.xmat.reshape(3, 3)
        return (d[0], d[1], d[2] - self.geo.bar[2] / 2 - (self.geo.box[2] - self.geo.slot[2]),
                (np.degrees(np.arctan2(r[1, 0], r[0, 0])) + 90) % 180 - 90,
                float(np.degrees(np.arccos(np.clip(r[2, 2], -1, 1)))))

    def box_lift(self) -> tuple[float, float]:
        """How high the box is off the table and how many degrees it is tipped. Both near 0 when lying flat."""
        b = self.data.body("slots")
        return float(b.xpos[2] * 1000 - self.table_z), float(np.degrees(np.arccos(np.clip(b.xmat[8], -1, 1))))

    def seated_in(self) -> str | None:
        """Which slot the bar is fully in. None if not all the way down, not in a slot, or the box is not flat."""
        x, y, up, _, tilt = self.bar_state()
        lift, lean = self.box_lift()
        for side in SIDES:
            if abs(y - self.geo.y(side)) < 2 and abs(x) < 2 and abs(up) < 1.2 and tilt < 6 and abs(lift) < 1 and lean < 2:
                return side
        return None
