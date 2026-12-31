"""Gemini looks at the picture and decides, local code does the motion."""
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")     # renders on a server without a desktop; must be set before mujoco is first imported
