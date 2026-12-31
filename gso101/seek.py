"""Probe around the top of the post, one try at a time: which way to offset and how low to go next. Every try is
remembered with whether it worked, so over time the places that most often work are tried first.

Positions are counted from where the post is thought to be: side is mm to the left, deep is mm lower than usual. The
believed position and height are always a few millimetres off, and on the same machine with the same setup the error
tends to repeat,
so wherever it worked last time is tried first. Near a place that has just failed it does not try for a while.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIDES, DEEPS = np.arange(-5.0, 5.1, 1.0), np.arange(-3.0, 5.1, 1.0)
WIDE = np.array([1.5, 1.5])         # how large a neighbourhood one result says something about (mm)
START = np.array([3.0, 3.0])        # before any try, assume the middle is best and anything this far to either side is possible
FAITH = 2.0                         # how many real results the untried opinion is worth
FRESH = 3.0                         # a try that just failed with the ring now in hand counts as this many old ones
KEEP = 80                           # keep only this many of the most recent tries


class Seek:
    def __init__(self, file: str | Path | None = None, grid=(SIDES, DEEPS), start=START):
        """grid is which values to try in the two directions, start is how large a region is plausible before any try. The default is for catching the post (to the left, lower); for rubbing on top of the post it is (outwards, leftwards), see stack.PECK."""
        self.file, self.past, self.start = Path(file) if file else None, [], np.asarray(start, float)
        if self.file and self.file.exists():
            self.past = [tuple(t) for t in json.loads(self.file.read_text(encoding="utf-8"))["tries"]]
        self.grid = np.array([(s, d) for s in grid[0] for d in grid[1]])

    def chance(self, now=()) -> np.ndarray:
        """The estimated chance of success at each place. now holds the (side, deep) already tried without success with the ring in hand."""
        guess = 0.7 * np.exp(-0.5 * ((self.grid / self.start)**2).sum(1))
        up, down = FAITH * guess, np.full(len(self.grid), FAITH)
        for (side, deep, ok), most in [*((t, 1.0) for t in self.past[-KEEP:]), *(((*t, 0), FRESH) for t in now)]:
            w = most * np.exp(-0.5 * (((self.grid - [side, deep]) / WIDE)**2).sum(1))
            up, down = up + w * ok, down + w
        return up / down

    def next(self, now=()) -> tuple[float, float]:
        """Where to try next. Among equally good places, the one nearest the middle."""
        p = self.chance(now) - 1e-4 * np.abs(self.grid).sum(1)
        return tuple(float(v) for v in self.grid[int(p.argmax())])

    def add(self, side: float, deep: float, ok: bool) -> None:
        self.past = [*self.past, (round(float(side), 2), round(float(deep), 2), int(ok))][-3 * KEEP:]
        self._save()

    def take_back(self, side: float, deep: float) -> None:
        """A try recorded as a success later turned out, from the photo, not to have gone on: mark it failed, or it would be tried first again."""
        one = (round(float(side), 2), round(float(deep), 2))
        for i in range(len(self.past) - 1, -1, -1):
            if tuple(self.past[i]) == (*one, 1):
                self.past[i] = (*one, 0)
                self._save()
                return

    def _save(self) -> None:
        if self.file:
            self.file.write_text(json.dumps({"tries": self.past}), encoding="utf-8")
