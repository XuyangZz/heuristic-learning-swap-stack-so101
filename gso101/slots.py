"""The slot box and the white bar: dimensions, and finding in a top-down photo where the box is and which slot the bar
is in.

Box frame: origin at the centre of the bottom face, x along the long side of the slots towards the end away from the arm,
y to the left, z up.
"Left" and "right" are as seen facing forwards, the same as left and right in the top-down photo. The box may be turned by
any angle: they are then as seen looking along the slots from the end nearer to the arm. Lying crosswise neither end is
nearer, and two photos could name the slots the other way round; so whoever has seen the box before passes on how it was
facing, and the slots keep their names.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .kinematics import PAN_AXIS_X
from .vision import Found, Scene, outline_points, _silhouette

SIDES = ("left", "right")
SIDE_NAMES = {"left": "left slot", "right": "right slot"}
CLEAR = 0.93                # the box outline matching this well needs no second try


def other(side: str) -> str:
    return SIDES[1 - SIDES.index(side)]


@dataclass(frozen=True)
class Slots:
    """Dimensions in mm."""
    box: tuple[float, float, float]         # length, width, height
    slot: tuple[float, float, float]        # length, width, depth
    bar: tuple[float, float, float]         # length, thickness, height
    wall: float                             # thickness of the wall between the two slots

    @classmethod
    def from_task(cls, task: dict) -> "Slots":
        b, s, r = task["box"], task["slot"], task["bar"]
        g = cls((b["length_mm"], b["width_mm"], b["height_mm"]), (s["length_mm"], s["width_mm"], s["depth_mm"]),
                (r["length_mm"], r["thick_mm"], r["height_mm"]), s["wall_mm"])
        g.check()
        return g

    def check(self):
        """Say so early when the dimensions contradict each other; usually something was measured wrong or typed in the wrong field."""
        wrong = []
        if self.side_gap <= 0:
            wrong.append(f"slot width {self.slot[1]} is not larger than bar thickness {self.bar[1]}")
        if self.end_gap <= 0:
            wrong.append(f"slot length {self.slot[0]} is not larger than bar length {self.bar[0]}")
        if self.proud < 5:
            wrong.append(f"the bar sticks out of the box by only {self.proud:.1f}, the fingers cannot hold it (bar height minus slot depth must be at least 5)")
        if self.slot[2] >= self.box[2]:
            wrong.append(f"slot depth {self.slot[2]} is not smaller than box height {self.box[2]}")
        if self.slot[0] >= self.box[0] or 2 * self.slot[1] + self.wall >= self.box[1]:
            wrong.append("the two slots and the wall between them do not fit in the box")
        if wrong:
            raise ValueError("the task 2 dimensions do not add up: " + "; ".join(wrong))

    @property
    def pitch(self) -> float:
        """Distance between the centres of the two slots."""
        return self.slot[1] + self.wall

    @property
    def side_gap(self) -> float:
        """Clearance on each side in the thickness direction with the bar centred."""
        return (self.slot[1] - self.bar[1]) / 2

    @property
    def end_gap(self) -> float:
        return (self.slot[0] - self.bar[0]) / 2

    @property
    def proud(self) -> float:
        """How far the bar sticks out of the box when fully in."""
        return self.bar[2] - self.slot[2]

    def y(self, side: str) -> float:
        return self.pitch / 2 * (1 if side == "left" else -1)

    def with_gap(self, gap: float) -> "Slots":
        """Change only the clearance, not the slot spacing; for comparing fits in simulation."""
        width = self.bar[1] + 2 * gap
        return replace(self, slot=(self.slot[0], width, self.slot[2]), wall=self.pitch - width)

    def spec(self, top_only: bool = False, colour: str = "white") -> dict:
        """Description for the generic detector. An empty slot is dark, so the box is filled in solid from its outline."""
        return {"colour": colour, "fill": True, "min_score": 0.85, "shape": {"type": "box", "size_mm": list(self.box), "top_only": top_only}}


def polar(xy) -> tuple[float, float]:
    """Distance from the turning axis of the base (mm) and direction (degrees, left positive)."""
    return float(np.hypot(xy[0] - PAN_AXIS_X, xy[1])), float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))


def at(r: float, b: float) -> np.ndarray:
    return np.array([PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))])


WALL = 0.25                 # once more than this part of where the top of a bar would be seen shows a white wall anyway, look only at the rest
CROSSWISE = 75.0            # turned more than this from pointing at the arm, a person and the program may not mean the same slot by "left"


def turned(xy, yaw_deg: float) -> float:
    """Degrees the slots are turned from pointing straight at the arm, positive counterclockwise, -90 to 90."""
    return (yaw_deg - polar(xy)[1] + 90) % 180 - 90


@dataclass
class BoxView:
    """What one photo showed."""
    found: Found
    xy_mm: np.ndarray               # centre of the box, robot coordinates
    yaw_deg: float                  # direction of the box's x axis (towards the far end), robot coordinates
    yaw_table_deg: float            # the same direction in the camera's table coordinates
    bar: str | None                 # which slot the bar is in, None if it cannot be told
    note: str = ""
    maybe: str | None = None        # the more likely slot when it cannot be told for sure


def _rotation(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _turn(xy, deg):
    return _rotation(deg) @ np.asarray(xy, float)


def blue_mask(bgr) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    return ((b < -20) & (a > -14)).astype(np.uint8)         # the mat is greenish, with a below -20


def look_at_box(scene: Scene, task: dict, facing: float | None = None) -> BoxView | None:
    """Find the slot box and decide which slot the bar is in. Returns None if the box is not found, with the reason in scene.notes. No marker on the bar is needed.

    facing: yaw_deg of the box when it was last seen (or was left after dragging). Of the two ways to call the same box, take the one nearer to that."""
    geo = Slots.from_task(task)
    # far from the picture centre one side of the box shows, sometimes bright enough, sometimes in shadow. Try both outlines and keep the better.
    # In dim light white comes out pink (see vision.colour_masks): unless plain white fits well, try with the tinted parts too
    notes, found = len(scene.notes), None
    for colour in ("white", "pale"):
        seen = [f for f in (scene.find("slot box", geo.spec(top, colour)) for top in (False, True)) if f]
        found = max([*seen, *([found] if found else [])], key=lambda f: f.score, default=None)
        if found and found.score >= CLEAR:
            break
    if found is None:
        return None
    del scene.notes[notes:]
    cam = scene.cam
    xy = np.asarray(cam.to_robot(found.xy_mm), float)
    turn = cam.turn_deg(found.xy_mm)
    bearing = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))
    yaw = found.yaw_deg + turn
    off = (yaw - bearing + 90) % 180 - 90                   # the box looks the same turned 180 degrees; take the one pointing to the far end
    yaw = bearing + off if facing is None else facing + (yaw - facing + 90) % 180 - 90
    if abs(off) > task.get("max_box_turn_deg", 90):
        scene.notes.append(f"the slot box is turned too far: its long side is {off:.0f} degrees off from pointing straight at the base, please straighten it")
        return None
    side, note = _bar_side(scene, found, geo, task, yaw - turn)
    return BoxView(found, xy, yaw, yaw - turn, side, note, side or _likelier(shade(scene, found, geo, yaw - turn)))


def _likelier(dark: dict[str, float]) -> str:
    """The slot the bar is more likely in, from what shade measured."""
    known = [s for s in SIDES if np.isfinite(dark[s])]
    side = min(known or SIDES, key=lambda s: dark[s] if known else 0.0)
    return other(side) if len(known) == 1 and dark[side] > 5 else side


def _bar_side(scene, found, geo, task, yaw_table):
    """Which slot the bar is in. With blue tape on top of the bar, go by the tape; without it, by which slot is white. Returns (side, reason if it cannot be told)."""
    cam = scene.cam
    pts = outline_points(geo.spec()["shape"])
    area = np.zeros(scene.image.shape[:2], np.uint8)
    cv2.fillConvexPoly(area, np.round(_silhouette(cam, pts, *found.xy_mm, found.yaw_deg)).astype(np.int32), 1)
    mask = blue_mask(scene.image) & cv2.dilate(area, np.ones((7, 7), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        top = geo.box[2] + geo.proud
        a, b = cam.project(np.array([[*found.xy_mm, top], [found.xy_mm[0] + 10, found.xy_mm[1], top]]))
        expect = task["sticker"]["length_mm"] * task["sticker"]["width_mm"] * (np.hypot(*(b - a)) / 10) ** 2
        if stats[i, cv2.CC_STAT_AREA] > 0.3 * expect:
            local = _turn(cam.to_table([centres[i]], top)[0] - np.asarray(found.xy_mm), -yaw_table)
            side = "left" if local[1] > 0 else "right"
            dx, dy = local[0], local[1] - geo.y(side)
            if abs(dx) > 5 or abs(dy) > 0.25 * geo.pitch:           # normally off by only a millimetre or two
                return None, f"the blue tape is ({dx:.0f}, {dy:.0f}) mm from where it is when the bar is fully in; the bar may be crooked or not pushed down"
            return side, ""
    dark = shade(scene, found, geo, yaw_table)
    side = min(SIDES, key=lambda s: dark[s] if np.isfinite(dark[s]) else np.inf)
    if not dark[side] <= 5 and not np.isfinite(sum(dark.values())):
        return None, "seen this far from the side, a bar and the wall beside it look the same, cannot tell where the bar is"
    if dark[side] > 5:
        return None, f"both slots look empty (left {dark['left']:.0f}, right {dark['right']:.0f}), no white bar seen"
    if dark[other(side)] - dark[side] < 5:
        return None, "the two slots look equally white, cannot tell where the bar is. Turn off a few lamps so the empty slot has a shadow, and try again"
    return side, ""


def shade(scene, found, geo, yaw_table) -> dict[str, float]:
    """For each slot, how much its darkest tenth differs from the walls on both sides of it: darker (brightness on a 0-100 scale) plus half of redder.

    The bar is as white as the box, so from above a slot with the bar in it looks like the walls beside it; an empty slot shows
    the floor two centimetres down, partly in shadow and tinted pink by the light coming back off its own walls. The walls next
    to the slot are the measure because light falls unevenly on the box: against its brightest part, a bar standing in the arm's
    shadow looked as dark as an empty slot, and with every lamp on the empty slot looked as white as the bar.
    In 190 real photos of 2026-12-30, dim and bright, the slot with the bar measured under 2 and the empty one at least 7 more.
    The bar need not be in the middle of the slot and may rest against either side, so look at shifts within the clearance
    and take the whitest.
    The bar sticks out of the box: far to the side its top is seen up to a wall's width farther out, right where without a bar
    one would see the white wall. Such places say nothing, so they are left out; nan if nothing else is left of a slot
    (2026-12-31, simulation: 35 cm out and 77 degrees to the right both slots looked equally white, or the wrong one whiter).
    """
    lab = cv2.cvtColor(scene.image, cv2.COLOR_BGR2LAB).astype(np.float32)

    def inside(length, width, x0, y0, z):
        x, w = np.meshgrid(np.linspace(-length / 2, length / 2, 60), np.linspace(-width / 2, width / 2, 24))
        world = np.stack([x.ravel() + x0, w.ravel() + y0], 1) @ _rotation(yaw_table).T + np.asarray(found.xy_mm)
        uv = scene.cam.project(np.c_[world, np.full(len(world), z)]).astype(np.float32)
        if z > geo.box[2]:
            bare = np.abs((scene.cam.to_table(uv, geo.box[2]) - np.asarray(found.xy_mm)) @ _rotation(yaw_table))            # what these pixels show if there is no bar; the box is the same both ways round
            wall = (bare < np.array(geo.box[:2]) / 2 + 1).all(1) & ~((bare[:, 0] < geo.slot[0] / 2 - 1) & (np.abs(bare[:, 1] - geo.pitch / 2) < geo.slot[1] / 2 - 1))
            if wall.mean() > WALL:
                uv = uv[~wall] if wall.mean() < 0.9 else uv[:0]
        light, red, _ = cv2.remap(lab, uv[:, 0], uv[:, 1], cv2.INTER_LINEAR).reshape(-1, 3).T if len(uv) else np.zeros((3, 0))
        return light / 2.55, red

    out, top, shifts = {}, geo.box[2] + geo.proud, [(dx, dy) for dx in (-geo.end_gap, 0, geo.end_gap) for dy in (-geo.side_gap, 0, geo.side_gap)]
    outer = (geo.box[1] / 2 + geo.pitch / 2 + geo.slot[1] / 2) / 2                  # the middle of the wall on the outside of a slot
    for side in SIDES:
        walls = [inside(geo.bar[0] - 3, 3.0, 0.0, y, geo.box[2]) for y in (0.0, np.sign(geo.y(side)) * outer)]
        light, red = (np.mean([np.median(w[k]) for w in walls]) for k in (0, 1))
        looks = [inside(geo.bar[0] - 3, geo.bar[1] - 2, dx, geo.y(side) + dy, top) for dx, dy in shifts]
        out[side] = float(min((light - np.percentile(v[0], 10) + max(np.percentile(v[1], 75) - red, 0) / 2 for v in looks if len(v[0])), default=np.nan))
    return out


def close_up(scene: Scene, view: BoxView, size_mm: float = 80.0, pixels: int = 768, strong: bool = False) -> np.ndarray:
    """Close-up of the slot box. Up is still away from the arm.

    strong=True is the version for the model: contrast raised so that anything a little darker than white turns clearly grey.
    In the plain picture an empty slot is only a tenth darker than the box top and the model takes it for a white bar
    (tried with real photos on 2026-12-24).
    """
    u, v = view.found.pixel
    a, b = scene.cam.project(np.array([[*view.found.xy_mm, 15.0], [view.found.xy_mm[0] + 10, view.found.xy_mm[1], 15.0]]))
    half = size_mm / 2 * float(np.hypot(*(b - a))) / 10
    m = np.array([[pixels / (2 * half), 0, pixels / 2 - u * pixels / (2 * half)], [0, pixels / (2 * half), pixels / 2 - v * pixels / (2 * half)]])
    img = cv2.warpAffine(scene.image, m, (pixels, pixels), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if not strong:
        return img
    light = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0] / 255.0
    gain = np.clip(light / np.percentile(light, 99), 0, 1) ** 5 / np.maximum(light, 1e-3)
    return np.clip(img * gain[..., None], 0, 255).astype(np.uint8)


def annotate(scene: Scene, view: BoxView, geo: Slots) -> np.ndarray:
    """Draw the box outline and the two slots, for a person to check."""
    img = scene.annotate([], {})
    cam, xy = scene.cam, np.asarray(view.found.xy_mm)
    hull = _silhouette(cam, outline_points(geo.spec()["shape"]), *view.found.xy_mm, view.found.yaw_deg)
    cv2.polylines(img, [np.round(hull).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
    for side in SIDES:
        c = np.array([[sx * geo.slot[0] / 2, geo.y(side) + sy * geo.slot[1] / 2] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        world = np.array([[*(xy + _turn(p, view.yaw_table_deg)), geo.box[2]] for p in c])
        cv2.polylines(img, [np.round(cam.project(world)).astype(np.int32)], True, (255, 0, 255) if side == view.bar else (160, 160, 160), 1, cv2.LINE_AA)
    text = f"{view.bar or '?'} ({view.xy_mm[0]:.0f},{view.xy_mm[1]:.0f}) {view.yaw_deg:.0f}deg {view.found.score:.2f}"
    u, v = (int(round(c)) for c in view.found.pixel)
    cv2.putText(img, text, (u + 45, v - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
    return img
