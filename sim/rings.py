"""Adds a post on a base and two rings to the simulated bench, for task 3. All three just stand on the table and move when touched, as on site."""
from __future__ import annotations

import mujoco
import numpy as np

from gso101.rings import Parts
from sim.world import SimWorld

PETALS = 24             # rings and base are built from this many segments each; the clear hole size is unchanged
OVERLAP = 1.3           # each segment is this many times wider than its share, overlapping. No gaps, or a falling ring's little feet catch in them and it jams crooked
GRIP_LINE = 9.0         # length (mm) of the line where a ring touches a finger pad, taken from the short flat ring
SKIN = 'solref="0.004 1" solimp="0.97 0.995 0.0005"'
# what collides with what. Ring walls touch only the post and the hand; parts resting on each other or the table touch through a circle of tiny feet at the top and bottom edges, else there are hundreds of contact points and it is very slow
WALL, FEET, HAND = 8, 16, 1 | 2 | 4
TIP = 32                # a circle of tiny feet on the post top, touching only the table: a fallen post must rest its top on it, not sink in. It plays no part when stacking upright


def _petal(name: str, hole: float, bottom: float, top: float, height: float) -> str:
    """Shape of one segment. hole 0 means solid. The inner wall matches the regular polygon hole; the outer edge stays within the polygon's corners."""
    a, points = np.pi / PETALS, []
    for z, outer in ((0, bottom), (height, top)):
        inner, rim = hole / 2 / np.cos(OVERLAP * a), outer / 2 / np.cos(a)
        for r in (inner, rim):
            points += [(r * np.cos(OVERLAP * a), s * r * np.sin(OVERLAP * a), z) for s in ((-1, 1) if r else (0,))]
    return f'<mesh name="{name}" vertex="' + " ".join(f"{v / 1000:.6f}" for p in points for v in p) + '"/>'


def _body(name: str, density: float, friction: float, circles, solid: bool, more: str = "") -> str:
    """circles are where the feet go: (diameter, height) mm."""
    look = f'rgba="0.95 0.95 0.94 1" density="{density / OVERLAP:.0f}" friction="{friction} 0.0005 0.0001" {SKIN}'
    out = [f'<geom type="mesh" mesh="{name}" euler="0 0 {2 * np.pi * i / PETALS:.6f}" contype="{0 if solid else WALL}" conaffinity="{HAND | FEET}" {look}/>' for i in range(PETALS)]
    for d, z in circles:
        for a in np.arange(12) * np.pi / 6:
            out.append(f'<geom type="sphere" size="0.0002" pos="{d / 2000 * np.cos(a):.6f} {d / 2000 * np.sin(a):.6f} {z / 1000:.6f}" contype="{FEET}" conaffinity="0" mass="0" '
                       f'rgba="0 0 0 0" friction="{friction} 0.005 0.0001" {SKIN}/>')
    return f'<body name="{name}" pos="0 0 0.3"><freejoint/>{"".join(out)}{more.format(look=look)}</body>'


class RingWorld(SimWorld):
    def __init__(self, parts: Parts, peg=(225.0, 0.0), rings=None, friction=0.3, desk=0.45, density=600.0, more="", **kw):
        """friction is between parts, desk between parts and the mat, density the mean density of the printed parts (kg/m³, walls plus infill). None was measured; vary them when testing."""
        self.parts, p = parts, parts
        post = (f'<geom type="cylinder" size="{p.post / 2000} {p.post_height / 2000}" pos="0 0 {(p.base_height + p.post_height / 2) / 1000}" '
                f'contype="0" conaffinity="{HAND | WALL}" ' + "{look}/>")
        for a in np.arange(12) * np.pi / 6:
            post += (f'<geom type="sphere" size="0.0002" pos="{(p.post / 2 - 0.2) / 1000 * np.cos(a):.6f} {(p.post / 2 - 0.2) / 1000 * np.sin(a):.6f} {(p.top - 0.2) / 1000:.6f}" '
                     f'contype="{TIP}" conaffinity="0" mass="0" rgba="0 0 0 0" friction="{friction} 0.005 0.0001"/>')
        lift = 0.2                              # radius of the feet: their soles are exactly flush with the part's bottom face
        solid = _body("peg", density, friction, [(p.base - 1, lift), (p.base_top - 1, p.base_height - lift)], True, post)
        loose = [_body(n, density, friction, [(d, z) for z in (lift, r.height - lift) for d in (r.outer - 1, r.hole + 1)], False) for n, r in p.rings.items()]
        assets = "<asset>" + _petal("peg", 0, p.base, p.base_top, p.base_height) + "".join(_petal(n, r.hole, r.outer, r.outer, r.height) for n, r in p.rings.items()) + "</asset>"
        super().__init__(cube=(560, -250, 0), plate=(560, 250), assets=assets, grip_friction=kw.pop("grip_friction", 0.5),
                         bodies=solid + "".join(loose) + more, **kw)             # more: other things on the table
        m = self.model
        m.opt.impratio, m.opt.noslip_iterations = 500, 100          # see sim/slots.py: with default settings friction "creeps"
        table = m.geom("table")
        table.friction[:], table.contype[0], table.conaffinity[0] = [desk, 0.005, 0.0001], 0, HAND | FEET | TIP
        self._short_pads()
        # a round ring touches a pad along a vertical line, so turning about that contact also has friction: coefficient x contact length / 4. The simulation often finds only one contact point; without adding it the ring swings like a pendulum
        for name in ("pad_fixed", "pad_moving"):
            pad = m.geom(name)
            pad.condim[0], pad.friction[1] = 4, pad.friction[0] * GRIP_LINE / 4000
        spots = {"flat": (230.0, 90.0), "tall": (230.0, -90.0), **(rings or {})}
        self.lay(peg, **spots)

    def _short_pads(self):
        """A real finger is flat only 16 mm up from the tip; above that it recedes 2-4 mm and touches nothing. The pads in the original model are 28 mm long."""
        hand = self.data.body("gripper").xmat.reshape(3, 3)
        for name in ("pad_fixed", "pad_moving"):
            g, axis = self.model.geom(name), np.zeros(9)
            mujoco.mju_quat2Mat(axis, g.quat)
            up = np.sign(hand[:, 2] @ self.data.geom(name).xmat.reshape(3, 3)[:, 2])       # whether the long side of the pad points to the wrist or the fingertip
            g.pos[:] = g.pos - axis.reshape(3, 3)[:, 2] * up * (g.size[2] - 0.008)
            g.size[2] = 0.008

    def _put(self, name, xy, height=0.0, yaw=0.0, tilt=0.0):
        """height is the bottom face above the table. tilt is how many degrees it is tipped about the y axis."""
        j, a, b = self.model.body(name).jntadr[0], np.radians(yaw) / 2, np.radians(tilt) / 2
        i, d = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
        self.data.qpos[i:i + 7] = [xy[0] / 1000, xy[1] / 1000, (self.table_z + height + 0.05) / 1000, np.cos(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)]
        self.data.qvel[d:d + 6] = 0

    def lay(self, peg=None, **rings):
        """Place parts at (x, y) mm. Giving "peg" as a ring's position puts it on the post already (bottom to top by parts.order)."""
        with self._lock:
            if peg is not None:
                self._put("peg", peg)
                mujoco.mj_kinematics(self.model, self.data)
            level = self.parts.base_height
            for name in self.parts.order:
                if isinstance(rings.get(name), str):
                    self._put(name, self.where("peg")[:2], level)
                    level += self.parts.rings[name].height
                elif name in rings:
                    self._put(name, rings[name])
            mujoco.mj_forward(self.model, self.data)
            for _ in range(100):
                mujoco.mj_step(self.model, self.data)

    def where(self, name) -> tuple[float, float, float, float]:
        """A part's true pose: bottom centre (x, y, height above the table) and how many degrees it is crooked. For tests and scoring only."""
        b = self.data.body(name)
        return (float(b.xpos[0] * 1000), float(b.xpos[1] * 1000), float(b.xpos[2] * 1000 - self.table_z), float(np.degrees(np.arccos(np.clip(b.xmat[8], -1, 1)))))

    def stacked(self) -> list[str]:
        """Rings properly on the post, bottom to top. None count if the base has been knocked over."""
        x, y, z, tilt = self.where("peg")
        if abs(z) > 1.5 or tilt > 3:
            return []
        def lies(name):                                 # where its lower face is. Both ends of a ring are the same: one that fell over and was stood up again may be upside down
            rx, ry, rz, lean = self.where(name)
            return (rx, ry, rz, lean) if lean < 90 else (rx, ry, rz - self.parts.rings[name].height, 180.0 - lean)

        out, level, spare = [], self.parts.base_height, 1.5
        for name in sorted(self.parts.rings, key=lambda n: lies(n)[2]):
            rx, ry, rz, lean = lies(name)
            if np.hypot(rx - x, ry - y) < 2 and -1.5 < rz - level < spare and lean < 7:         # in simulation the flat ring sometimes rests five degrees off
                out.append(name)
                level += self.parts.rings[name].height
                spare += self.parts.rings[name].outer / 2 * np.sin(np.radians(lean))            # and then the next one sits that much higher on its raised side; to look at they are both on
        return out
