"""Motion executor: sends goals to the servos at 50 Hz, compensates gravity sag, limits speed and detects collisions.

The executor that ships with the servo driver is not used, for three reasons: it has no speed limit or workspace
bounds; every new motion starts from the measured position again, so sag piles up segment by segment; and it has no
continuous paths. The servo driver itself is still used.

The real arm and the simulator share this code. The real arm runs it in a background thread; the simulator has no
thread and the caller advances it, so results are reproducible.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from .kinematics import ArmWeight
from .safety import densify


class MotionFault(RuntimeError):
    """Error too large or communication lost; the arm has stopped where it is."""


@dataclass
class MoveResult:
    status: str                 # done / contact / stuck / held
    error_deg: float            # largest joint error at the end
    seconds: float
    measured_deg: list[float]   # five joints + gripper reading
    peak_deg: float = 0.0       # largest error on the way, only of joints that move in this segment. For settle and glide: most degrees pushed
    trace: list | None = None   # gentle touch: goal and measurement every cycle, five joints each; glide going down: per cycle [mm below start,
                                # push used]; feeling its way: [mm above the end, degrees behind]
    push: float | None = None   # push used while glide lowers, see press of glide. None if it hardly slid down
    felt_deg: list | None = None            # the five joint readings at the moment glide touched something while feeling its way; the hand has already backed off


def _timed(start, path, vmax, amax, dt, least=0.0, soft=0.16):
    """Turn a list of poses into one goal per control cycle: trapezoidal speed, corners smoothed over soft seconds. least is
    the minimum seconds for each segment."""
    pts = np.vstack([start[None, :5], path])
    seg = np.maximum(np.abs(np.diff(pts, axis=0)).max(axis=1) / vmax, least)
    keep = np.r_[True, seg > 1e-9]
    pts, tau = pts[keep], np.r_[0.0, np.cumsum(seg[seg > 1e-9])]
    total, rate = tau[-1], amax / vmax
    if total <= 0:
        return pts[-1:]
    peak = min(1.0, np.sqrt(total * rate))
    ramp = peak / rate
    t = np.arange(1, int(np.ceil((total / peak + ramp) / dt)) + 1) * dt
    end = total / peak + ramp
    s = np.where(t < ramp, 0.5 * rate * t * t, peak * (t - 0.5 * ramp))
    s = np.where(t > end - ramp, total - 0.5 * rate * np.maximum(end - t, 0) ** 2, s)
    samples = np.stack([np.interp(np.clip(s, 0, total), tau, pts[:, i]) for i in range(5)], axis=1)
    n = max(1, int(round(soft / dt)))
    padded = np.vstack([np.repeat(pts[:1], n, 0), samples, np.repeat(pts[-1:], n, 0)])
    csum = np.cumsum(np.vstack([np.zeros((1, 5)), padded]), axis=0)
    samples = ((csum[n:] - csum[:-n]) / n)[1:]
    samples[-1] = pts[-1]
    return samples


class _Track:
    """Move along a path: trapezoidal speed, smoothed corners, then wait until the joints arrive."""

    def __init__(self, start, path, vmax, amax, dt, contact, settle_s, gentle=False, tol=None, stall=0.0, press=None):
        self.samples = _timed(start, path, vmax, amax, dt)
        self.moving = np.ptp(np.vstack([start[None, :5], path]), axis=0) > 0.05        # joints that actually move in this segment
        self.k, self.t, self.dt = 0, 0.0, dt
        self.contact, self.settle_s, self.quiet = contact, 0.4 if gentle else settle_s, 0
        self.gentle, self.tol, self.stall, self.peak = gentle, tol, stall, 0.0
        self.press = None if press is None else (np.asarray(press[0], float), float(press[1]), float(press[2]) if len(press) > 2 else 15.0)
        self.trace, self.behind, self.steady = [], [], None
        self.slow = None             # the slowly changing part of the error: gravity drift from the change of pose, not a collision

    def blocked(self, ref, measured):
        """Gentle touch: the fingertip first follows the command steadily, then falls behind more and more; press[1] mm
        more means contact, no force has to build up.

        Real joints have a lot of friction: for a second or two after starting or reversing the lag keeps rising, and
        that is not a contact. So a steady stretch (0.8 s) must be seen first.
        """
        rise, limit, most = self.press      # rise: mm the fingertip rises per degree of each joint; most: this many mm behind is too much in any case
        self.trace.append([*ref.tolist(), *measured.tolist()])
        self.behind.append(float(rise @ (measured - ref)))
        n = int(0.8 / self.dt)
        if len(self.behind) >= n:
            part = np.array(self.behind[-n:])
            quarter = n // 4
            ends = part[:quarter].mean(), part[-quarter:].mean()
            if abs(ends[0] - ends[1]) < 0.35 and np.ptp(part) < 1.2:
                self.steady = float(np.median(part))
        now = np.mean(self.behind[-4:])
        return self.steady is not None and now - self.steady > limit or now - min(self.behind) > most

    def push(self, force_deg, expected):
        """What is left after removing normal following error and gravity drift. On contact the error jumps."""
        extra = force_deg - expected
        if self.slow is None:
            self.slow = extra.copy()
        self.slow += (extra - self.slow) * self.dt / 0.7
        return float((np.abs(extra - self.slow) - 0.35 * np.abs(expected) - 0.3).max())

    def target(self, ref):
        self.t += self.dt
        out = ref.copy()
        out[:5] = self.samples[min(self.k, len(self.samples) - 1)]
        self.k += 1
        return out

    def finished(self, err, tol):
        if self.k < len(self.samples):
            return False
        self.quiet = self.quiet + 1 if np.abs(err).max() < (self.tol or tol) else 0
        return self.quiet >= 5 or self.t > len(self.samples) * self.dt + self.settle_s


class _Settle:
    """Bring every joint exactly to a spot nearby. Only for the last few tenths of a degree; use _Glide to travel.

    A real joint sticks when at rest, and raising the force slowly makes it overshoot when it breaks free. So push
    briefly, wait and look, push again, and drop the force as soon as it moves. If it will not move, push a bit harder;
    if it overshoots, a bit softer; each joint and direction keeps its own strength. If it still does not move at the
    limit, something is in the way.
    """
    PUSH, WAIT = 3, 6               # push for this many control cycles, then wait this many
    MOVED = 0.12                    # turned this many degrees means it is moving
    NEARBY, WALK = 1.5, 0.3         # farther off than this (deg) it walks there first, this much per cycle. Given the whole way at once the arm lashed out 16 cm in 0.3 s (2026-12-31)

    def __init__(self, goal, tol, seconds, most, dt):
        self.goal, self.tol, self.most, self.dt = np.asarray(goal, float), tol, most, dt
        self.size = np.full((5, 2), min(1.0, most))
        self.kick, self.first, self.before, self.off = np.zeros(5), np.zeros(5), None, np.zeros(5)
        self.k, self.t, self.left, self.walking = 0, 0.0, int(seconds / dt), False
        self.good = self.idle = 0
        self.peak = 0.0

    def target(self, ref):
        self.t += self.dt
        out, way = ref.copy(), self.goal - ref[:5]
        self.walking = bool(np.abs(way).max() > self.NEARBY)
        out[:5] = ref[:5] + way * self.WALK / np.abs(way).max() if self.walking else self.goal
        return out

    def push(self, measured) -> np.ndarray:
        """Extra amount added to the servo goal this cycle."""
        if self.walking:
            return np.zeros(5)
        beat = self.k % (self.PUSH + self.WAIT)
        self.k += 1
        if beat == 0:
            off = self.goal - measured
            if self.before is not None:
                went, tried = (measured - self.before) * np.sign(self.first), self.first != 0
                way = (self.first < 0).astype(int)
                for j in np.flatnonzero(tried):
                    if went[j] < 0.05:
                        self.size[j, way[j]] = min(self.size[j, way[j]] * 1.4, self.most)
                    elif went[j] > abs(self.off[j]) + 0.15:
                        self.size[j, way[j]] = max(self.size[j, way[j]] * 0.65, 0.3)
                full = np.array([self.size[j, way[j]] >= self.most for j in np.flatnonzero(tried)])
                self.idle = self.idle + 1 if tried.any() and full.any() and (went[tried] < 0.05).all() else 0
            wrong = np.abs(off) > self.tol
            self.good = 0 if wrong.any() else self.good + 1
            self.kick = np.where(wrong, np.sign(off) * self.size[np.arange(5), (off < 0).astype(int)], 0.0)
            self.first, self.before, self.off = self.kick.copy(), measured.copy(), off
            self.peak = max(self.peak, float(np.abs(self.kick).max()))
        elif beat < self.PUSH:
            self.kick = np.where((measured - self.before) * np.sign(self.first) > self.MOVED, 0.0, self.kick)
        return self.kick if beat < self.PUSH else np.zeros(5)

    def status(self):
        """done: arrived; stuck: no movement even at the push limit, or out of time; None: not finished."""
        if self.good >= 2:
            return "done"
        return "stuck" if self.idle >= 3 or self.k >= self.left else None


def _near(path, points) -> list[int]:
    """For each pose in points, the index of the nearest pose on path."""
    path = np.asarray(path, float)
    return [int(np.abs(path - p).max(1).argmin()) for p in points]


def _unhurried(start, path, feel) -> np.ndarray:
    """Minimum seconds for each downward segment: feel gives the fastest mm per second downwards along the way."""
    if feel is None or feel[2] is None:
        return 0.0
    pts = np.vstack([start[None, :5], path])
    i = _near(feel[0], (pts[1:] + pts[:-1]) / 2)
    down = -(np.asarray(feel[1], float)[i, 1] * np.diff(pts, axis=0)).sum(1)
    return np.maximum(down, 0.0) / np.asarray(feel[2], float)[i]


EASE, PULSE = 0.5, 6         # on regripping: open the goal this many % beyond the present reading, over this many cycles (the goal changes by at
                             # most 4 % per cycle; the first two cycles are still coming back)


class _Feel:
    """Feel the way while going down: has the hand touched something?

    At the moment of contact the joints fall a little behind the command. But the base only rests on the desk: at 2-3 N
    it tips up and the joints go on down, so the lag is small, about as big as a joint sticking in mid-air, and one look
    cannot tell them apart. So be suspicious: stop as soon as enough lag has accumulated, and let the caller lift and go
    again to decide whether it was real. When the fingertip slides sideways on the desk, friction cancels most of the
    force in shoulder and elbow and only the wrist shows it, so the three cases "pressing straight down, pushing in,
    pushing out" are each computed and the most alike taken. Everything is in degrees: how many mm the hand moves in
    that direction, divided by how many mm it moves when every joint lags 1 deg, so one number works at any reach.
    A sticking joint in the air is usually one joint; hitting something makes several lag together, each by its lever
    arm, so the part that does not fit is subtracted. When sticking, the lag stops growing; when hitting something it
    keeps rising, so only what exceeds a moment earlier counts. On the real arm a steady 0.3 to 0.4 deg lag in mid-air
    was normal; judged on absolute values it stopped by mistake three or four times per descent.
    """
    SPARE, ODD = 0.2, 0.3           # lag below SPARE deg does not count; the part that does not fit is subtracted ODD times
    FULL, LAST, CLEAR = 1.0, 4.0, 8.0           # the excess is summed every cycle (0.02 s); stop at FULL; a sometimes positive, sometimes negative one cancels out.
                                                # Looser when the path is over and the last bit is being made up (LAST), and at heights with certainly nothing there (CLEAR)
    LAZY = 0.08                     # less than this many degrees per cycle counts as slow
    PITCH = np.array([False, True, True, True, False])          # the three joints that move up and down: shoulder lift, elbow, wrist pitch
    FRESH = 20                      # a joint that just started or reversed has friction to overcome: its lag does not count until it slides; if it still
                                    # has not slid after this many cycles it counts too
    RECENT, BEFORE = 6, 21          # the baseline is the mean from RECENT to BEFORE cycles ago: a contact rises within 0.1 s, too fast for the baseline

    def __init__(self, samples, path, pushes, pace=None, scale=1.0, back=(4.0, 1.5, 10.0), sure=np.inf):
        """path: poses along the way. pushes: there, how far the hand moves in three directions (up and in, straight up, up
        and out) when each joint turns 1 deg. pace: the fastest mm per second downwards there. scale multiplies the
        threshold, for places where touching the table is expected. back: how far to back off after contact: within
        back[0] mm of the end back back[1] mm, further away back back[2] mm. More than sure mm above the end there is
        certainly nothing and joints are often just starting: only a clear contact counts, one stuck joint does not."""
        moves = np.asarray(pushes, float)[_near(path, samples)]
        self.scale, self.back, self.rises, self.pushes = float(scale), back, moves[:, 1], moves / np.maximum(np.linalg.norm(moves, axis=2), 1.0)[..., None]
        self.steps = np.gradient(samples, axis=0) if len(samples) > 1 else np.zeros_like(samples)
        self.drops = (self.rises * self.steps).sum(1)               # how many mm each cycle should rise, negative going down
        self.level = np.cumsum(self.drops) - self.drops.sum()       # how many mm each goal is above the end
        self.way, self.base, self.fresh, self.slid = np.zeros(5), None, np.zeros(5, int), np.zeros(5, int)
        self.sure, self.near, self.sum, self.began, self.trace, self.lates = float(sure), False, 0.0, -np.inf, [], []

    def touched(self, at, ahead, way, going, over) -> bool:
        """at: which goal we are at; ahead: reading minus command of each joint; way: which way each moves; going: whether
        it slides; over: whether the path is finished."""
        i = min(int(at), len(self.rises) - 1)
        turned = np.ones(5, bool) if self.base is None else way != self.way
        self.base = np.where(turned, np.where(way == 0, ahead, 0.0), 0.0 if self.base is None else self.base)           # a joint that need not move counts from wherever it stopped
        self.fresh = np.where(turned & (way != 0) & (not over), self.FRESH, np.maximum(self.fresh - 1, 0))
        self.slid, down, near = np.where(going, self.slid + 1, 0), self.drops[i] < -0.04, self.level[i] < self.sure
        stuck = (way != 0) & ~going & self.PITCH
        if not near and stuck.sum() == 1 and (going & self.PITCH).any():
            self.fresh[stuck] = self.FRESH
        self.fresh[self.slid >= 4] = 0
        lazy = ~going & (np.abs(self.steps[i]) < self.LAZY)         # a joint moving slowly anyway moves in jerks; do not count it while it sticks
        self.way, off = way.copy(), np.where((self.fresh > 0) | lazy & (way != 0), 0.0, ahead - self.base)
        along = self.pushes[i] @ off
        late = float(np.max(along - self.ODD * np.linalg.norm((off - along[:, None] * self.pushes[i])[:, 1:4], axis=1)))
        if self.sum == 0.0:
            self.began = float(self.level[i])                       # lag that started at this height means the thing is probably around here
        usual = self.lates[-self.BEFORE:-self.RECENT]
        more = late - max(0.0, sum(usual) / len(usual) if len(usual) > 2 else 0.0)
        self.lates.append(late)
        self.sum = max(0.0, self.sum + min(more, self.scale) - self.SPARE * self.scale) if (down or over) and near == self.near else 0.0
        self.near = near
        self.trace.append([round(float(self.level[i]), 1), round(late, 2)])
        return self.sum > (self.LAST if not down else self.FULL if near else self.CLEAR) * self.scale

    def way_out(self, at, samples, ahead) -> np.ndarray:
        """Contact: which poses lead back along the way we came from the present reading. Go back at least above the height
        where the lag started, or, with the base tipped, readings are low and it still presses after backing off."""
        i = min(int(at), len(samples) - 1)
        here = self.level[i] + float(self.rises[i] @ ahead)         # how high the hand really is above the end right now
        near, little, more = self.back
        up = max(here, self.began) + little if here < near else max(here + more, self.began + little)
        above = [k for k in range(i, -1, -1) if self.level[k] > here + 0.3]
        stop = next((n for n, k in enumerate(above) if self.level[k] >= up), len(above) - 1)
        return samples[above[:stop + 1]] if above else samples[i:i + 1] + ahead


class _Glide:
    """Follow a path continuously and smoothly, without shaking even when slow.

    Real joints have a lot of friction: shoulder and elbow need 2 deg more command to slide, and a bit more to break
    free after stopping. The plain way waits until the error has built up and then overshoots. Here friction is
    compensated in the direction of travel first; if a joint does not start, force is added little by little and
    taken back as soon as it moves. When a joint falls behind, the whole path slows down for it, so the hand does not
    veer to one side.
    """
    SLEW = 0.4                      # the friction compensation changes by at most this many degrees per cycle, so reversing does not jump
    LAG = 0.06                      # servo following delay, compensated by speed
    LEARN = 1.5                     # what is still missing once sliding steadily goes into the holding force at this rate per second

    def __init__(self, start, path, vmax, amax, dt, slip, firm, press=None, feel=None, tight=()):
        self.samples, self.dt, self.ready = _timed(start, path, vmax, amax, dt, _unhurried(start, path, feel)), dt, False
        self.feel, self.felt, self.quick = None if feel is None else _Feel(self.samples, *feel), None, (2 * vmax, 2 * amax)
        self.slip = np.asarray(slip, float)
        self.most = self.slip * max(firm, 1.0)
        self.at, self.rate, self.t, self.still, self.rest = 0.0, 1.0, 0.0, 0.0, 0
        self.give, self.boost, self.seen = np.zeros(5), np.zeros(5), deque(maxlen=5)
        self.last, self.peak, self.state, self.learn = len(self.samples) - 1, 0.0, None, np.zeros(5)
        # stop on contact when lowering something: (mm the held object rises per degree of each joint, how many mm of sudden
        # extra lag means contact, the most push to use)
        self.below = None if press is None else (np.asarray(press[0], float), float(press[1]), float(press[2]) if len(press) > 2 else np.inf)
        self.way, self.slide, self.hard = np.zeros(5), [], 0        # direction of each joint; push used each cycle while sliding down; how many cycles the push has been too big
        self.usual, self.high, self.heights = 0.0, 0, deque(maxlen=6)           # heights: (commanded, actual) height of the last few cycles
        self.trace, self.top = [], None                                         # full record of the lowering, saved to the log to inspect the forces on the real arm
        self.tight = sorted(float(t) for t in tight)                            # at these fractions (0-1) of the way, grip again, see Executor.regrip

    def _touched(self, ref, measured, extra) -> bool:
        """While going down it suddenly stops moving although the command keeps going down: something holds it.

        When joint friction is higher than expected it lags all the way even when moving well, so compare with the lag
        while it moved well. The start has friction to overcome; lag then does not count unless it is very large.

        The base only rests on the desk; pressing hard tips it up and the joint readings go on down as if nothing were
        there. So the force used is checked too: if beyond holding the weight and overcoming friction it keeps needing
        extra force to slide, it is pushing on something. The force is measured as mm the hand could rise.
        """
        rise, limit, most = self.below
        behind = float(rise @ (measured - ref))
        self.heights.append((float(rise @ ref), float(rise @ measured)))
        asked, went = (a - b for a, b in zip(self.heights[0], self.heights[-1]))            # in 0.1 s: how many mm it should have gone down, and really did
        if len(self.heights) < self.heights.maxlen or asked < 0.3:
            self.high = 0
            return False
        push = behind - float(rise @ (self.give - self.way * self.slip + extra))
        self.top = self.heights[0][1] if self.top is None else self.top
        self.trace.append([round(self.top - self.heights[-1][1], 2), round(push, 2)])
        self.hard = self.hard + 1 if went > 0.4 and push > most else 0
        if self.hard >= 6:
            self.slide = [push] * 3             # report the force used at the end, to tell it apart from a sudden stop
            return True
        if went > 0.4:
            self.slide.append(push)
            self.usual = behind if self.usual == 0.0 else self.usual + 0.25 * (behind - self.usual)
        self.high = self.high + 1 if went < 0.4 and behind > (self.usual + limit if self.usual else limit + 3.0) else 0
        return self.high >= (3 if self.usual else 30)

    def _sample(self, at):
        at = min(max(at, 0.0), self.last)
        i = int(at)
        return self.samples[i] + (self.samples[min(i + 1, self.last)] - self.samples[i]) * (at - i)

    def target(self, ref):
        self.t += self.dt
        out = ref.copy()
        out[:5] = self._sample(self.at)
        return out

    def push(self, ref, measured, extra=0.0) -> np.ndarray:
        """Extra amount added to the servo goal this cycle. extra: degrees of holding force beyond what the weight needs."""
        self.seen.append(measured.copy())
        if not self.ready:                                                      # the holding force is not yet set: do not start
            return self.give
        pressed = self.below is not None and self.felt is None and self._touched(ref, measured, extra)
        if pressed and not self.feel:
            self.state = "contact"
            return np.zeros(5)
        ahead = self._sample(self.at + 8) - ref                                 # how far to go in the next 0.16 s
        off, over = ref - measured, self.at >= self.last
        way = np.where(np.abs(ahead) > 0.03, np.sign(ahead), 0.0)
        if over:                                                                # the path is over. Finish if far off, let it be if nearly there: going back and forth only shakes
            way = np.where(np.abs(off) > 0.6, np.sign(off), 0.0)
        self.way, lag = way, off * way
        going = (measured - self.seen[0]) * way > 0.13
        if self.feel and self.felt is None and (self.feel.touched(self.at, -off, way, going, over) or pressed):
            # turn round and back off at once. Stopping first and then moving would leave joint friction pressing for
            # another 300-400 ms
            self.felt = measured.copy()
            self.samples = _timed(measured, self.feel.way_out(self.at, self.samples, -off), min(self.quick[0], 20.0), max(self.quick[1], 160.0), self.dt)
            self.at, self.last, self.rate, self.still, self.rest, self.SLEW = 0.0, len(self.samples) - 1, 1.0, 0.0, 0, 1.0
            self.boost[:] = 0.0
            return self.give
        short = (lag > 0.3) & ~going
        # just broken free, the force added exceeds static friction by some margin: the holding force was underestimated.
        # Put the surplus into the holding force, or it will stick again after two steps
        spare = np.where(going, np.maximum(self.boost - 0.5 * self.slip, 0.0), 0.0)
        self.boost = np.where(short, np.minimum(self.boost + 0.15, self.most - self.slip), (self.boost - spare) * 0.6)
        self.give += np.clip(way * (self.slip + self.boost) - self.give, -self.SLEW, self.SLEW)
        self.peak = max(self.peak, float(np.abs(self.give).max()))
        self.learn = np.where(going & (not over), off * self.LEARN * self.dt, 0.0) + spare * way        # what is still missing while sliding steadily is slowly added as well
        self.give -= spare * way
        self.rate += 0.35 * (np.clip((1.2 - float(lag.max(initial=0.0))) / 0.8, 0.0, 1.0) - self.rate)
        speed = (self._sample(self.at + 1) - self._sample(self.at - 1)) / (2 * self.dt) * self.rate
        self.at += self.rate
        full = short & (self.boost >= self.most - self.slip - 1e-6)
        self.still = self.still + self.dt if full.any() else 0.0
        if self.still > 0.5:
            self.state = "stuck"
        if over:
            self.rest = self.rest + 1 if not way.any() and np.abs(self.give).max() < 0.05 else 0
            if self.rest >= 4 or self.t > len(self.samples) * self.dt * 4 + 3.0:
                self.state = self.state or "done"
        return self.give + self.LAG * speed

    def status(self):
        return self.state


class _Reach(_Glide):
    """Glide with the arm stretched out. There the joints are stiffer: the turning base carries the overturning moment, the shoulder the whole arm. On the real arm
    (2026-12-31) the base needed more than the 2.8 degrees of push that _Glide allows it, stood still, broke loose, shot past and was pushed back: the hand shook 4-9 mm.

    So the friction is learned on the way: while a joint slides, what it lags behind goes into slip, separately for each direction (that also takes in what the arm weighs more or
    less than thought). A joint at rest sticks up to 2.6 times as much; what it takes to break it loose is taken back at once. And once there it is let be: pushing a
    joint that has stopped a degree back costs more shaking than the degree is worth.
    """
    SLEW = 0.8
    LEARNS = 5.0                    # per second: how fast the friction follows what the joint lags behind
    BRAKE = 0.7                     # while a joint slows down, what it runs ahead or lags behind counts at once: it shot past its place by half a degree, 3 mm at the fingers
    SPREADS = np.array([1.0, 0.5, 0.5, 0.5, 1.0])       # how much of what is learned one way also counts for the other: all for joints that carry no weight
    CLOSE, BACK = 0.5, 1.5          # the way is over: this near (deg) is there; only farther off than BACK may a joint turn round
    SPARE = 5.0                     # most degrees of friction beyond what config/rig.yaml says

    def __init__(self, start, path, vmax, amax, dt, base, slip, firm):
        super().__init__(start, path, vmax, amax, dt, base, firm)
        self.samples = _timed(start, path, vmax, amax, dt, soft=0.32)
        self.last, self.base, self.firm = len(self.samples) - 1, np.asarray(base, float), max(firm, 1.0)
        self.both = slip                                # 5 x 2, for going up and down in angle; belongs to the executor, which remembers it
        self.came = np.zeros(5)

    def push(self, ref, measured, extra=0.0) -> np.ndarray:
        self.seen.append(measured.copy())
        if not self.ready:
            return self.give
        ahead, off, over = self._sample(self.at + 8) - ref, ref - measured, self.at >= self.last
        way = np.where(np.abs(ahead) > 0.03, np.sign(ahead), 0.0)
        if over:
            way = np.where(np.abs(off) > np.where(np.sign(off) == self.came, self.CLOSE, self.BACK), np.sign(off), 0.0)
        else:
            self.came = np.where(way != 0, way, self.came)
        self.way, lag, row, side = way, off * way, np.arange(5), (way < 0).astype(int)
        going = (measured - self.seen[0]) * way > 0.13
        slip = self.both[row, side]
        if not over:
            more = np.where(going & (way != 0), np.clip(lag, -1.0, 1.5) * self.LEARNS * self.dt, 0.0)
            loose = going & (self.boost > 0) & (way != 0)                       # just broken loose: sliding takes at least some 40 % of that
            more = np.where(loose, np.maximum(more, 0.4 * (slip + self.boost) - slip), more)
            self.both[row, side] = np.clip(slip + more, 0.5 * self.base, self.base + self.SPARE)
            self.both[row, 1 - side] = np.clip(self.both[row, 1 - side] + self.SPREADS * more, 0.5 * self.base, self.base + self.SPARE)
            slip = self.both[row, side]
        short, room = (lag > 0.3) & ~going, np.maximum((self.firm - 1.0) * self.base, 0.6 * self.firm * slip)
        self.boost = np.where(short, np.minimum(self.boost + 0.3, room), self.boost * 0.5)
        middle = (self.both[:, 0] - self.both[:, 1]) / 2 * (self.SPREADS < 1.0)          # at rest, hold in the middle of what sticks
        slowing = np.abs(self._sample(self.at + 10) - self._sample(self.at + 6)) < 0.9 * np.abs(self._sample(self.at + 2) - self._sample(self.at - 2))
        brake = np.where(going & slowing, self.BRAKE * np.clip(lag, -1.0, 1.0), 0.0)
        self.give += np.clip(np.where(way != 0, way * np.maximum(slip + self.boost + brake, 0.0), middle) - self.give, -self.SLEW, self.SLEW)
        self.peak = max(self.peak, float(np.abs(self.give).max()))
        self.rate += 0.25 * (np.clip((2.0 - float(lag.max(initial=0.0))) / 1.2, 0.0, 1.0) - self.rate)
        speed = (self._sample(self.at + 1) - self._sample(self.at - 1)) / (2 * self.dt) * self.rate
        self.at += self.rate
        self.still = self.still + self.dt if (short & (self.boost >= room - 1e-6)).any() else 0.0
        if self.still > 0.5:
            self.state = "stuck"
        if over:
            self.rest = self.rest + 1 if not way.any() and np.abs(self.give - middle).max() < 0.05 else 0
            if self.rest >= 4 or self.t > len(self.samples) * self.dt * 3 + 3.0:
                self.state = self.state or "done"
        return self.give + self.LAG * speed


class _Grip:
    """Open and close the gripper. Closing on something stops, then keeps only the squeeze, to avoid a long stall."""
    contact = False

    def __init__(self, target_pct, speed, squeeze, dt, lag_s):
        self.goal, self.speed, self.squeeze, self.dt = target_pct, speed, squeeze, dt
        self.lag_pct = 1.6 * speed * lag_s
        self.t, self.stalled, self.last = 0.0, 0, None

    def target(self, ref):
        self.t += self.dt
        out = ref.copy()
        out[5] += np.clip(self.goal - ref[5], -self.speed * self.dt, self.speed * self.dt)
        return out

    def step(self, ref, pct):
        """Return (finished, new gripper goal or None)."""
        moving = self.last is not None and abs(pct - self.last) > 0.06
        self.last = pct
        closing_blocked = self.goal < pct and pct - ref[5] > self.squeeze + self.lag_pct and not moving
        self.stalled = self.stalled + 1 if closing_blocked else 0
        if self.stalled >= 6:
            return True, max(0.0, pct - self.squeeze)
        arrived = abs(ref[5] - self.goal) < 1e-6 and (abs(pct - self.goal) < 1.5 or not moving)
        self.quiet = getattr(self, "quiet", 0) + 1 if arrived else 0
        if self.quiet >= 8 or self.t > 6.0:
            return True, (max(0.0, pct - self.squeeze) if pct - self.goal > self.squeeze else None)
        return False, None


KINDS = {_Track: 1.0, _Glide: 2.0, _Settle: 3.0, _Grip: 4.0, _Reach: 5.0}             # as written in Executor.log


class Executor:
    """The only place allowed to write goals to the servos."""

    def __init__(self, backend, rig: dict, limits_deg, threaded: bool = False):
        m = rig["motion"]
        self.backend, self.cfg = backend, m
        self.grip_cfg = rig["gripper"]
        self.limits = np.asarray(limits_deg, float)
        self.dt = 1.0 / m["control_hz"]
        now = np.asarray(backend.read(), float)
        self.ref, self.goal, self.measured = now.copy(), now.copy(), now.copy()
        self.droop = np.zeros(5)
        self.model = now[:5].copy()       # where the joints should be while following normally: the goal through a first-order lag
        self.speed_scale = 1.0
        self.weight, self.bias = ArmWeight(m["support_deg_per_nm"], rig["arm"].get("wrist_camera_kg", 0.06)), np.zeros(5)      # holding force for smooth moves: computed from the weight, plus a bias learned on the way
        self._job = self._result = None
        self._droop0 = np.zeros(5)
        self._frozen = False              # approaching gently or touching something: freeze sag compensation, or it pushes harder and harder
        self._relaxed = True              # at start-up the arm is folded: no compensation before the first motion
        self._over = 0.0
        self._tight, self._pulse = None, 0        # with something held, the goal the gripper should push to; "open a hair and grip again" in progress, cycles left
        self._trail = deque(maxlen=int(120 / self.dt))       # the readings of every cycle in the last two minutes
        self._box, self._cycles = np.zeros((int(300 / self.dt), 25)), 0             # and everything about the last five, see log
        self.far_slip = np.repeat(1.3 * np.asarray(m["friction_deg"], float)[:, None], 2, 1)      # friction with the arm stretched out, learned by _Reach
        self._error: Exception | None = None
        self._cond = threading.Condition(threading.RLock())
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="arm", daemon=True) if threaded else None
        if self._thread:
            self._thread.start()

    # ---- control loop ----
    def _loop(self):
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:      # serial port gone, etc. Stop writing goals; the servos stay at the last goal
                with self._cond:
                    self._error = exc
                    self._finish("held")
                return

    def tick(self):
        m = self.cfg
        measured = np.asarray(self.backend.read(), float)
        with self._cond:
            self.measured = measured
            self._trail.append((self.backend.now(), *measured[:5]))
            job, ref, kick = self._job, self.ref, np.zeros(5)
            target = job.target(ref) if job is not None else ref
            hurry = np.abs(target[:5] - ref[:5]).max() / (1.5 * m["max_speed_deg_s"] * self.dt)
            if hurry > 1.0:                       # whatever a move asks for, the goal never jumps
                target[:5] = ref[:5] + (target[:5] - ref[:5]) / hurry
            speed = np.abs(target[:5] - ref[:5]) / self.dt
            self.ref = target.copy()
            err = self.ref[:5] - measured[:5]
            if speed.max() < 2.0 and not self._relaxed and not self._frozen:
                self.droop = np.clip(self.droop + m["droop_gain_per_s"] * self.dt * np.clip(err, -4, 4),
                                     -m["droop_limit_deg"], m["droop_limit_deg"])
            self.model += (self.ref[:5] - self.model) * self.dt / m["lag_s"]
            expected = self.ref[:5] - self.model
            if isinstance(job, _Track):
                job.peak = max(job.peak, float(np.abs(err[job.moving]).max(initial=0.0)))
                hit = bool(job.press) and job.blocked(self.ref[:5], measured[:5])
                hit = hit or job.contact and job.push(err + self.droop - self._droop0, expected) > job.contact
                if hit or (job.stall and job.peak > job.stall):
                    self.droop = self._droop0.copy()      # take back the push built up while pressing, so it does not spring when let go
                    self._stop_here(measured, "contact")
                elif job.finished(err, m["settle_tol_deg"]):
                    self._finish("done")
            elif isinstance(job, _Settle):
                kick = job.push(measured[:5])
                if job.status():
                    kick = np.zeros(5)
                    if job.status() == "stuck":                 # stop where it is, leave no push in the servos
                        self._stop_here(measured, "stuck")
                    else:
                        self._finish("done")
            elif isinstance(job, _Glide):
                weight = self.weight(self.ref)
                kick = job.push(self.ref[:5], measured[:5], self.droop - weight)
                # the holding force comes from the arm's weight; what is found missing on the way goes slowly into bias. Get it
                # right before starting, or the start jerks or sticks
                self.bias = np.clip(self.bias + job.learn, -2.0, 2.0)
                short = weight + (0.0 if isinstance(job, _Reach) else self.bias) - self.droop
                self.droop = np.clip(self.droop + np.clip(short, -0.25, 0.25), -m["droop_limit_deg"], m["droop_limit_deg"])
                job.ready = job.ready or np.abs(short).max() < 0.3
                if job.ready and job.tight and job.at >= job.tight[0] * job.last:
                    job.tight.pop(0)
                    self.regrip()
                if job.status() in ("stuck", "contact"):        # blocked: stop where it is, leave no push in the servos
                    self.droop, kick = self._droop0.copy(), np.zeros(5)
                    self._stop_here(measured, job.status())
                elif job.status():
                    self._finish("done" if job.felt is None else "contact")
            elif isinstance(job, _Grip):
                done, pct = job.step(self.ref, measured[5])
                if done:
                    self._tight = pct
                    if pct is not None:
                        self.ref[5] = pct
                    self._finish("done")
            if self._pulse and not isinstance(job, _Grip):
                self._pulse -= 1
                self.ref[5] = measured[5] + EASE if self._pulse else self._tight
            self._over = self._over + self.dt if np.abs(err - expected).max() > m["fault_error_deg"] else 0.0
            if self._over > m["fault_time_s"]:
                self._over = 0.0
                self._stop_here(measured, "fault")
            goal = self.ref.copy()
            goal[:5] = np.clip(goal[:5] + self.droop, self.limits[:, 0], self.limits[:, 1])
            self.droop = goal[:5] - self.ref[:5]          # when clipped at a limit take it back too, so compensation does not build up in the background
            goal[:5] = np.clip(goal[:5] + kick, self.limits[:, 0], self.limits[:, 1])
            goal[5] = np.clip(goal[5], 0.0, 100.0)
            self.goal = self.goal + np.clip(goal - self.goal, -m["max_step_deg"], m["max_step_deg"])
            self._box[self._cycles % len(self._box)] = (self._trail[-1][0], *self.ref, *measured, *self.goal, *self.droop, KINDS.get(type(job), 0.0))
            self._cycles += 1
            self.backend.write(self.goal)
        self.backend.tick()

    def _stop_here(self, measured, status):
        self.ref[:5] = self.model = measured[:5].copy()
        self._finish(status)

    def _finish(self, status):
        job, self._job = self._job, None
        if job is not None:
            err = float(np.abs(self.ref[:5] - self.measured[:5]).max())
            self._result = MoveResult(status, err, round(job.t, 2), [round(float(v), 2) for v in self.measured], round(getattr(job, "peak", 0.0), 3))
            if getattr(job, "press", None) or getattr(job, "below", None):
                self._result.trace = job.trace
            elif getattr(job, "feel", None):
                self._result.trace = job.feel.trace
            if getattr(job, "felt", None) is not None:
                self._result.felt_deg = np.round(job.felt, 2).tolist()
            if len(getattr(job, "slide", ())) > 2:
                self._result.push = round(float(np.median(job.slide)), 2)
        self._cond.notify_all()

    def _run(self, job) -> MoveResult:
        with self._cond:
            if self._error is not None:
                raise MotionFault(f"the executor has stopped: {self._error}")
            if self._job is not None:
                raise RuntimeError("the previous motion has not finished")
            self._result, self._droop0, self._job = None, self.droop.copy(), job
            self._relaxed = self._relaxed and isinstance(job, _Grip)
            if isinstance(job, (_Track, _Settle, _Glide)):
                self._frozen = isinstance(job, (_Settle, _Glide)) or job.gentle
        while True:
            with self._cond:
                if self._result is not None:
                    result = self._result
                    break
                if self._thread:
                    self._cond.wait(0.1)
            if not self._thread:
                self.tick()
        if self._error is not None:
            raise MotionFault(f"communication failed: {self._error}")
        if result.status == "fault":
            raise MotionFault(f"the real position is far from the goal, it may have hit something; stopped at {result.measured_deg}")
        return result

    # ---- public interface ----
    def follow(self, path_deg, speed_scale: float = 1.0, contact: float = 0.0, gentle: bool = False,
               tol_deg: float | None = None, stall_deg: float = 0.0, press=None) -> MoveResult:
        """Move along a joint path. With contact > 0, stop and return contact when the error exceeds it; that is not a fault.

        gentle=True for the last short approach: from then on sag compensation is frozen until the next normal motion.
        Otherwise, once something rests on the table the compensation thinks it has not arrived and keeps adding force,
        and at release the arm drops.

        tol_deg is the arrival accuracy, settle_tol_deg from the config if not given.
        With stall_deg > 0, stop when the absolute error of a moving joint exceeds it, also returning contact. Used when
        turning back and forth: at a reversal servo friction flips and the "sudden increase" test of contact misfires.
        press=(mm the fingertip rises per degree of each joint, how many mm behind to stop, how many mm behind it may be
        in any case while a joint still sticks, 15 if left out) for gentle touching; the result then carries the full trace.
        """
        path = densify(np.vstack([self.ref[None, :5], np.atleast_2d(path_deg)]))[1:]
        scale = float(np.clip(speed_scale * self.speed_scale, 0.05, 1.0))
        return self._run(_Track(self.ref, path, self.cfg["max_speed_deg_s"] * scale, self.cfg["max_accel_deg_s2"] * scale,
                                self.dt, contact, self.cfg["settle_timeout_s"], gentle, tol_deg, stall_deg, press))

    def settle(self, joints_deg, tol_deg: float = 0.13, seconds: float = 3.0, most_deg: float = 5.0) -> MoveResult:
        """Settle nearby: done when every joint is within tol_deg. stuck when most_deg of push does not move it, or time is up."""
        return self._run(_Settle(np.asarray(joints_deg, float)[:5], tol_deg, seconds, most_deg, self.dt))

    def glide(self, path_deg, speed_scale: float = 0.2, firm: float = 2.2, press=None, feel=None, tight=()) -> MoveResult:
        """Go along a joint path continuously and smoothly, for places close to things where it must not shake.

        firm is how many times the sliding friction may be used at most, which sets how hard it presses on contact; if
        even that does not move it, stop and return stuck.
        press=(mm the held object rises per degree of each joint, mm, force): when lowering, this many mm above the
        command means contact: stop at once and return contact. The third number is optional: needing this much extra
        force beyond weight and friction all the time counts as contact too; also in mm, how far that force could lift.
        push in the result is the force used while sliding down. Lower a short way in the air first to measure it, so
        a poor friction estimate does not matter.
        feel=(poses along the way, mm the hand moves in three directions per degree of each joint there, fastest mm/s
        downwards there, threshold multiplier, how far to back off on contact, mm above the end with certainly nothing
        there), see _Feel: for paths that should touch nothing. Anything odd on the way down turns back a few mm and
        returns contact, felt_deg being the reading at that moment. It is suspicious and may stop in the air; going
        again slowly tells whether it was real.
        tight: fractions of the way (0-1) where to grip again, see regrip.
        """
        path = densify(np.vstack([self.ref[None, :5], np.atleast_2d(path_deg)]))[1:]
        scale = float(np.clip(speed_scale * self.speed_scale, 0.02, 1.0))
        return self._run(_Glide(self.ref, path, self.cfg["max_speed_deg_s"] * scale, self.cfg["max_accel_deg_s2"] * scale,
                                self.dt, self.cfg["friction_deg"], firm, press, feel, tight))

    def reach(self, path_deg, speed_scale: float = 0.5, firm: float = 3.5) -> MoveResult:
        """glide for the arm stretched out: starts and stops more softly and learns the friction on the way, see _Reach."""
        path = densify(np.vstack([self.ref[None, :5], np.atleast_2d(path_deg)]))[1:]
        scale = float(np.clip(speed_scale * self.speed_scale, 0.02, 1.0))
        return self._run(_Reach(self.ref, path, self.cfg["max_speed_deg_s"] * scale, self.cfg["max_accel_deg_s2"] * 0.35, self.dt, self.cfg["friction_deg"], self.far_slip, firm))

    def grip(self, target_pct: float, speed_scale: float = 1.0) -> MoveResult:
        target = float(np.clip(target_pct, 0.0, self.grip_cfg["max_open_pct"]))
        speed = self.grip_cfg["speed_pct_s"] * float(np.clip(speed_scale, 0.1, 1.0))
        with self._cond:
            self._tight, self._pulse = None, 0
        return self._run(_Grip(target, speed, self.grip_cfg["squeeze_pct"], self.dt, self.cfg["lag_s"]))

    def regrip(self) -> None:
        """Grip with full force again while holding something: move the goal a hair towards open and push back. No waiting,
        done on the move. Does nothing if nothing is held.

        A gripper servo pushing on something all the time goes into overload protection after about 1.7 s: the force
        drops from 435 to 100 (of 1000) and a held ring tilts at the slightest touch and slides up. Reversing the goal
        gives full force again for another 1.6 s (measured on the real arm). Open too far and it drops: 0.6 % more open
        is fine, 1.5 % loses it. The simulated gripper does not do this (backend.tires is false). Not done when the
        gripper is hot (backend.hot_hand) either: the protection exists against burning, and ten minutes of repeated
        full force heats it from 44 to 52 C."""
        with self._cond:
            if self._tight is not None and getattr(self.backend, "tires", False) and not getattr(self.backend, "hot_hand", False):
                self._pulse = PULSE

    def relax(self) -> None:
        """Relax at the rest pose: set the goal to the measured position and stop compensating sag.

        Folded, the links prop each other up; compensating further only makes two joints fight and heats the servos.
        """
        with self._cond:
            self.ref[:5], self.droop, self._relaxed = self.measured[:5], np.zeros(5), True
            self.model = self.measured[:5].copy()

    def comply(self) -> None:
        """Give way to outside forces: set the goal to the measured position and stop pushing in any direction, keeping only
        the part of the compensation that holds the arm up.

        Used after gripping something stuck in a slot, so hand and slot do not fight; and before letting go, so the
        fingers do not spring. Base rotation and wrist roll are not loaded by gravity: their compensation is all against
        friction and would keep pushing one way, so it is cleared.
        """
        with self._cond:
            self.droop[[0, 4]] = 0.0
            self.ref[:5], self._frozen = self.measured[:5], True
            self.model = self.measured[:5].copy()

    def hold(self) -> None:
        """Interrupt the current motion at once and stay at the present goal. Callable from other threads."""
        with self._cond:
            self._finish("held")

    def state(self) -> dict:
        with self._cond:
            return {"measured": self.measured.tolist(), "ref": self.ref.tolist(), "droop": self.droop.tolist(),
                    "busy": self._job is not None, "error": str(self._error) if self._error else None}

    def trail(self, since: float) -> np.ndarray:
        """The way travelled since since, one row per control cycle: time and the five joint readings."""
        with self._cond:
            return np.array([row for row in self._trail if row[0] >= since]).reshape(-1, 6)

    def log(self, since: float) -> np.ndarray:
        """Everything about the last five minutes, one row per control cycle: time, where each joint should be (6), is (6), what the servos were told (6), the sag made up for (5), kind of move."""
        with self._cond:                        # copied at once: whoever reads must not hold up the control loop
            rows = np.roll(self._box, -self._cycles, 0) if self._cycles > len(self._box) else self._box[:self._cycles].copy()
        return rows[rows[:, 0] >= since]

    def frame(self, name: str):
        return self.backend.frame(name)

    def now(self) -> float:
        return self.backend.now()

    def idle(self, seconds: float) -> None:
        """Wait in place. The simulator advances time; the real arm just waits."""
        end = self.now() + seconds
        while self.now() < end:
            if self._thread:
                self._stop.wait(0.02)
            else:
                self.tick()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def result_dict(r: MoveResult) -> dict:
    return asdict(r)
