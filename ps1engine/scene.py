"""The base of every scene, and the loop that plays it."""
import collections
import importlib.util
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .character import STAND
from .render import Camera, Frame, Look, PointLight
from .textures import TextureSet

STEPS = 30          # simulation steps per second
FPS = 15            # drawings per second, half of the steps


class Scene:
    """Make a subclass with these methods:

        setup()        create textures, characters and set. Runs once, before each play
        step(t, dt)    move everything one step. Runs 30 times per second, always in order
        draw(t)        return a Frame. Runs 15 times per second, right after step(t)
        sound(mixer)   optional: add sounds. self.events has what log() wrote down
    """
    duration = 10.
    seed = 1
    fade = (0., 0.)                 # seconds of fade in from black and fade out to black

    def __init__(self, vertical=False):
        self.vertical = vertical
        self.width, self.height = (216, 384) if vertical else (384, 216)
        self.rng, self.look, self.textures = np.random.default_rng(self.seed), Look(), TextureSet(self.seed)
        self.characters, self.scenery, self.events = {}, [], []
        self.setup()

    def setup(self):
        pass

    def step(self, t, dt):
        pass

    def draw(self, t):
        raise NotImplementedError("the scene needs a draw(t) that returns a Frame")

    def sound(self, mixer):
        return None

    def log(self, t, what):
        """Writes down a moment, so that sound() can use it."""
        self.events.append((t, what))

    def brightness(self, t):
        a, b = self.fade
        return (min(1, t / a) if a else 1) * (min(1, max(0, (self.duration - t) / b)) if b else 1)


def play(scene, only=None, workers=None):
    """Runs the scene from the start and gives (second, picture), in order. only: seconds wanted, to skip the drawing of the rest.

    The steps run in one thread; the drawing, which is the slow part, is shared among several."""
    total = round(scene.duration * FPS)
    wanted = range(total) if only is None else {min(total - 1, max(0, round(t * FPS))) for t in only}
    last = total - 1 if only is None else max(wanted, default=-1)
    workers = workers or min(8, os.cpu_count() or 1)
    scene.textures.packed()
    with ThreadPoolExecutor(workers) as pool:
        waiting = collections.deque()
        for i in range(last * STEPS // FPS + 1):
            t = i / STEPS
            scene.step(t, 1 / STEPS)
            if i % (STEPS // FPS) or i * FPS // STEPS not in wanted:
                continue
            frame = scene.draw(t)
            frame.exposure *= scene.brightness(t)
            waiting.append((t, pool.submit(frame.render, scene.textures, scene.width, scene.height)))
            while len(waiting) >= workers * 2:                          # keeps the memory small in long scenes
                t0, job = waiting.popleft()
                yield t0, job.result()
        while waiting:
            t0, job = waiting.popleft()
            yield t0, job.result()


def cast_pictures(scene, width=300, height=400):
    """For each character: front, three quarters, profile, back, then the face, its profile and the expressions."""
    lights = [PointLight((1.2, -4, 3.), (1, .66, .40), 9.5, 3., .75)]

    def shot(c, angle, close=False, expression=""):
        yaw = -math.pi / 2 + angle
        c.reset()
        c.expression = expression
        p = {**STAND, "position": (0., 0.), "yaw": yaw, "time": 1.}
        c.look_at = np.array([math.cos(yaw), math.sin(yaw)]) * 3
        mesh, head = c.place(p, 1 / STEPS), c.joints["head"]
        cam = Camera((0, -1.35, head[2] + .02), (head[0], head[1], head[2] - .05), 15 if height > width else 26) if close else Camera((0, -4.3, 1.15), (0, 0, .92), 17 if height > width else 27)
        f = Frame(cam, Look(**{**vars(scene.look), "exposure": 1.15, "shadow_center": (0, 0, 0)}), lights)
        for m in scene.scenery:
            f.add(m)
        f.add(mesh, grounded=True)
        c.reset()
        return f.render(scene.textures, width, height)
    has = lambda c, e: c.face + "_" + e in scene.textures.pixels
    rows = []
    for c in scene.characters.values():
        rows.append(np.hstack([shot(c, a) for a in (0, .8, math.pi / 2, math.pi)] + [shot(c, 0, True), shot(c, math.pi / 2, True)]
                              + [shot(c, .4, True, e if has(c, e) else "") for e in ("blink", "shout", "pain")]))
    if not rows:
        raise ValueError("the scene has nobody in self.characters")
    return np.vstack(rows)


def load(path, vertical=False):
    """Opens a scene file, or a folder with scene.py. The files beside it can be imported."""
    path = Path(path).resolve()
    path = path / "scene.py" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError("there is no scene in %s" % path)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ps1_scene_file", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    found = [v for v in vars(module).values() if isinstance(v, type) and issubclass(v, Scene) and v.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError("%s must have exactly one class made from Scene; it has %d" % (path.name, len(found)))
    return found[0](vertical)
