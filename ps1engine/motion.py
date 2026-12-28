"""Time: poses, impacts, particles, trails and camera shots."""
import bisect
import math

import numpy as np

from .mesh import basis, normalize, quad, rot_axis, vec
from .render import ADD, BLEND, SOLID

EASE = {
    "smooth": lambda f: f * f * (3 - 2 * f),
    "in": lambda f: f ** 2.4,                      # starts slow, arrives at full speed: the blow itself
    "out": lambda f: 1 - (1 - f) ** 2.6,           # leaves at once and settles: the reaction
    "linear": lambda f: f,
}


class Track:
    """Poses along time.

    poses: {name: {field: value}}. keys: [(second, ease, pose name, {fields to change})], in order of time.
    Fields in 'carry' keep the last value given, so a position does not have to be repeated in every key.
    Text fields (such as 'aim_at') change at once; numbers glide.
    """

    def __init__(self, poses, keys, carry=("position", "yaw", "aim_at")):
        self.keys, last = [], {}
        for t, ease, name, changes in keys:
            if ease not in EASE:
                raise ValueError("unknown ease %r at %.2f s; use one of %s" % (ease, t, ", ".join(EASE)))
            if self.keys and t < self.keys[-1][0]:
                raise ValueError("the key at %.2f s comes after a later one" % t)
            last = {**poses[name], **{k: last[k] for k in carry if k in last}, **changes}
            self.keys.append((t, ease, last))
        if not self.keys:
            raise ValueError("a track needs at least one key")
        self.times = [k[0] for k in self.keys]

    def at(self, t):
        i = max(0, bisect.bisect_right(self.times, t) - 1)
        a, b = self.keys[i], self.keys[min(i + 1, len(self.keys) - 1)]
        f = 0 if b[0] <= a[0] else EASE[b[1]](min(max((t - a[0]) / (b[0] - a[0]), 0), 1))
        pose = {"time": t}
        for k, v in b[2].items():
            if isinstance(v, str) or v is None or k not in a[2] or isinstance(a[2][k], str) or a[2][k] is None:
                pose[k] = v
            else:
                x = np.array(a[2][k], float) * (1 - f) + np.array(v, float) * f
                pose[k] = float(x) if x.ndim == 0 else x
        return pose


def hit_stop(t, hits, catch_up=.30):
    """Time as the bodies feel it. At each hit, (second, strength), the pose freezes and then catches up."""
    for h, strength in hits:
        hold = .10 + strength * .7
        if h <= t < h + hold:
            return h + .001
        if h + hold <= t < h + hold + catch_up:
            return h + .001 + (hold + catch_up) * (t - h - hold) / catch_up
    return t


def camera_shake(t, hits, rng):
    """(move the eye, move the target) for the moment t."""
    eye, target = np.zeros(3), np.zeros(3)
    for h, strength in hits:
        if 0 <= t - h < .45:
            k = strength * math.exp(-(t - h) * 9)
            eye, target = eye + rng.normal(size=3) * k * .6, target + rng.normal(size=3) * k
    return eye, target


def current_shot(shots, t, duration):
    """shots: [(start second, function, ...)]. Gives (index, progress from 0 to 1) of the shot on air."""
    i = max(0, bisect.bisect_right([s[0] for s in shots], t + 1e-6) - 1)
    end = shots[i + 1][0] if i + 1 < len(shots) else duration
    return i, min(max((t - shots[i][0]) / max(end - shots[i][0], 1e-6), 0), 1)


class Particles:
    """Sparks, chips, dust, breath."""

    def __init__(self, rng):
        self.rng, self.live = rng, []

    def one(self, position, velocity, life, color, texture="glow", mode=ADD, size=.035, gravity=6., alpha=1.):
        self.live.append(dict(p=np.array(position, float), v=np.array(velocity, float), age=0., life=life, color=np.array(color, float),
                              texture=texture, mode=mode, size=size, gravity=gravity, alpha=alpha))

    def burst(self, position, count, color, speed, texture="glow", mode=ADD, size=.035, gravity=6., life=.45, alpha=1.):
        r = self.rng
        for _ in range(count):
            d = r.normal(size=3)
            d[2] = abs(d[2]) * .9
            self.one(position, d * speed * (.4 + r.random()), life * (.5 + r.random()), color, texture, mode, size * (.6 + r.random()), gravity, alpha)

    def step(self, dt):
        for q in self.live:
            q["age"] += dt
            q["v"][2] -= q["gravity"] * dt
            q["p"] += q["v"] * dt
            q["v"] *= .985 if q["gravity"] > 5 else .95
            if q["mode"] == SOLID and q["p"][2] < .02:       # chips stop on the floor
                q["p"][2] = .02
                q["v"][:] = 0
        self.live = [q for q in self.live if q["age"] < q["life"]]

    def draw(self, frame):
        for q in self.live:
            f, m = q["age"] / q["life"], q["mode"]
            grow = 1 + 3 * f if q["texture"] == "puff" else 1 - .6 * f if m == ADD else 1
            color = q["color"] * ((1 - f) if m == ADD else 1 if m == BLEND else .7)
            frame.sprite(q["p"].copy(), q["size"] * grow, q["texture"], m, color, q["alpha"] * (1 - f) if m == BLEND else 1)


class Snow:
    """Flakes in a block of air that follows the camera. Also works for ash or rain, with other numbers."""

    def __init__(self, count=420, block=(16, 16, 7), wind=(-.7, -.25), fall=.75, size=.013, color=(1, .95, .88), seed=11):
        r = np.random.default_rng(seed)
        self.block, self.wind, self.fall, self.size, self.color = np.array(block, float), wind, fall, size, color
        self.start, self.vary = r.random((count, 3)) * self.block, r.random((count, 2))

    def draw(self, frame, t):
        cam = frame.camera
        center, j = cam.eye + cam.forward * 5, np.arange(len(self.start))
        move = np.stack([self.wind[0] * t + .25 * np.sin(t + j), np.full(len(j), self.wind[1] * t), -(self.fall + .5 * self.vary[:, 0]) * t], 1)
        p = (self.start + move - center + self.block / 2) % self.block - self.block / 2 + center
        near = np.linalg.norm(p - cam.eye, axis=1)
        for i in np.flatnonzero((p[:, 2] > 0) & (near > 1.7)):
            frame.sprite(p[i], self.size + self.size * .77 * self.vary[i, 1], "flake", BLEND, self.color, .85)


class Trail:
    """The light arc behind a fast weapon. Slow moves leave none."""

    def __init__(self, color=(.95, .80, .55), min_speed=6.5, length=7):
        self.color, self.min_speed, self.length, self.points = np.array(color), min_speed, length, []

    def add(self, t, middle, tip):
        self.points = (self.points + [(t, np.array(middle), np.array(tip))])[-self.length:]

    def draw(self, frame, t, since=0.):
        """since: start of the current shot, so an arc never crosses a cut."""
        for a, b in zip(self.points, self.points[1:]):
            speed = np.linalg.norm(b[2] - a[2]) / max(b[0] - a[0], 1e-6)
            if speed < self.min_speed or t - b[0] > .15 or a[0] < since:
                continue
            g = lambda x: max(0, 1 - (t - x[0]) / .17) * min(1, (speed - self.min_speed) / 6) * .42
            w = np.array([g(a), g(b), g(b) * .15, g(a) * .15])[[[0, 1, 2], [0, 2, 3]]][..., None]
            frame.add_raw(quad([a[2], b[2], b[1], a[1]], "white"), w * self.color)


class Debris:
    """Loose pieces that fly, spin and lie flat on the floor."""

    def __init__(self, floor=.05):
        self.floor, self.pieces = floor, []

    def throw(self, mesh, position, velocity, rotation, axis, spin):
        self.pieces.append(dict(mesh=mesh, p=np.array(position, float), v=np.array(velocity, float), r=np.array(rotation, float), axis=normalize(np.asarray(axis, float)), spin=spin))

    def step(self, dt):
        for d in self.pieces:
            if d["p"][2] > self.floor or d["v"][2] > 0:
                d["v"][2] -= 9 * dt
                d["p"] = d["p"] + d["v"] * dt
                d["r"] = rot_axis(d["axis"], d["spin"] * dt) @ d["r"]
            else:                                             # the x side of the piece ends up, or down
                d["p"][2] = self.floor
                x = d["r"][:, 0]
                z = vec(0, 0, 1 if x[2] >= 0 else -1)
                d["r"] = basis(np.cross(z, vec(.3, 1, 0)), z)

    def draw(self, frame):
        for d in self.pieces:
            frame.add(d["mesh"].at(d["r"], d["p"]))
