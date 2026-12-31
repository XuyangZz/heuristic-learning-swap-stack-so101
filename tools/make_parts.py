"""Write STL files of the task objects from the sizes in config/tasks/*.yaml, to print them yourself.

  python tools/make_parts.py          -> docs/parts/*.stl

These are generated from the authors' measured sizes; they are not their original print files. Print at 100 % scale.
Printed holes usually come out a little small: check that each ring slides over the post (the sizes leave 0.5 mm of play
on each side). The white plate is a paper plate, about 140 mm across and 14 mm high.
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gso101.config import ROOT, load_yaml          # noqa: E402

SEGMENTS = 96          # facets around a circle


def turned(profile) -> list:
    """Triangles of a solid of revolution about z: profile is a closed outline of (radius, height) points."""
    ring = [(math.cos(2 * math.pi * i / SEGMENTS), math.sin(2 * math.pi * i / SEGMENTS)) for i in range(SEGMENTS)]
    out = []
    for (r0, z0), (r1, z1) in zip(profile, profile[1:] + profile[:1]):
        for (c0, s0), (c1, s1) in zip(ring, ring[1:] + ring[:1]):
            a, b, c, d = (r0 * c0, r0 * s0, z0), (r0 * c1, r0 * s1, z0), (r1 * c1, r1 * s1, z1), (r1 * c0, r1 * s0, z1)
            out += [t for t in ((a, b, c), (a, c, d)) if len(set(t)) == 3]
    return outward(out)


def blocks(xs, ys, zs, solid) -> list:
    """Triangles of the surface of a grid of boxes: xs, ys, zs are the cut positions, solid(i, j, k) says which cells are material."""
    cells = {(i, j, k) for i in range(len(xs) - 1) for j in range(len(ys) - 1) for k in range(len(zs) - 1) if solid(i, j, k)}
    out = []
    for i, j, k in cells:
        lo, hi = (xs[i], ys[j], zs[k]), (xs[i + 1], ys[j + 1], zs[k + 1])
        for axis in range(3):
            for side, step in ((lo, -1), (hi, 1)):
                if tuple(n + step * (a == axis) for a, n in enumerate((i, j, k))) in cells:
                    continue
                u, v = (axis + 1) % 3, (axis + 2) % 3
                def corner(du, dv, side=side, axis=axis, u=u, v=v):
                    p = [0.0] * 3
                    p[axis], p[u], p[v] = side[axis], (hi if du else lo)[u], (hi if dv else lo)[v]
                    return tuple(p)
                q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)]
                if step < 0:
                    q = q[::-1]
                out += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return out


def volume(triangles) -> float:
    return sum(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]) for a, b, c in triangles) / 6


def outward(triangles) -> list:
    return triangles if volume(triangles) > 0 else [(a, c, b) for a, b, c in triangles]


def box(length, width, height) -> list:
    return blocks((0, length), (0, width), (0, height), lambda i, j, k: True)


def slot_box(task) -> list:
    """The box with its two slots, the slots along its long side."""
    (bl, bw, bh), slot, wall = (task["box"][k] for k in ("length_mm", "width_mm", "height_mm")), task["slot"], task["slot"]["wall_mm"]
    sl, sw, depth = slot["length_mm"], slot["width_mm"], slot["depth_mm"]
    xs = (0, (bl - sl) / 2, (bl + sl) / 2, bl)
    ys = (0, (bw - wall) / 2 - sw, (bw - wall) / 2, (bw + wall) / 2, (bw + wall) / 2 + sw, bw)
    return blocks(xs, ys, (0, bh - depth, bh), lambda i, j, k: not (k == 1 and i == 1 and j in (1, 3)))


def parts() -> dict[str, list]:
    cube = load_yaml("config/tasks/cube_plate.yaml")["objects"]["cube"]["shape"]["size_mm"]
    swap, stack = load_yaml("config/tasks/slot_swap.yaml"), load_yaml("config/tasks/ring_stack.yaml")
    peg = stack["peg"]
    top = peg["base_height_mm"] + peg["post_height_mm"]
    out = {"cube": box(*cube),
           "slot_box": slot_box(swap),
           "bar": box(swap["bar"]["length_mm"], swap["bar"]["thick_mm"], swap["bar"]["height_mm"]),
           "post": turned([(0, 0), (peg["base_mm"] / 2, 0), (peg["top_mm"] / 2, peg["base_height_mm"]), (peg["post_mm"] / 2, peg["base_height_mm"]),
                           (peg["post_mm"] / 2, top), (0, top)])}
    for name, ring in stack["rings"].items():
        hole, outer, high = ring["hole_mm"] / 2, ring["outer_mm"] / 2, ring["height_mm"]
        out[f"ring_{name}"] = turned([(hole, 0), (outer, 0), (outer, high), (hole, high)])
    return out


def save(path: Path, triangles):
    with path.open("wb") as f:
        f.write(b"gemini-so101 task object".ljust(80, b" ") + struct.pack("<I", len(triangles)))
        for t in triangles:
            f.write(struct.pack("<12fH", 0.0, 0.0, 0.0, *(v for p in t for v in p), 0))


def main():
    folder = ROOT / "docs" / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    for name, triangles in parts().items():
        save(folder / f"{name}.stl", triangles)
        print(f"{folder / name}.stl  {volume(triangles) / 1000:.1f} cm3")


if __name__ == "__main__":
    main()
