"""Starter scene, 8 s: someone walks through the woods at night and stops by a fire.

Everything is in this file, in the order you will want to change it: textures, person, place, movement, camera, sound."""
import math

import numpy as np

from ps1engine import (ADD, Camera, Character, Frame, Look, Particles, PointLight, Scene, Track, basis, body, box, grid, join, loft, normalize, pose, quad,
                       rot_z, simple_person, vec)

FIRE = vec(1.3, .5, 0)

# ---- movement: (second, ease, pose, what changes). The feet step by themselves when the position moves
POSES = dict(
    walk=pose(height=.90, lean=.10, right_hand=(.36, -.20, -.18), item_direction=(.10, 0, 1), left_hand=(.10, .32, -.46)),
    stop=pose(height=.92, lean=.02, right_hand=(.32, -.24, -.16), item_direction=(.05, 0, 1)),
    warm=pose(height=.80, lean=.26, right_hand=(.24, -.36, -.12), item_direction=(.12, -.10, 1), left_hand=(.46, .06, -.20), left_direction=(1, .1, .3), head_pitch=.12,
              left_foot=(.20, .15), right_foot=(-.20, -.16)))
WALK = Track(POSES, [
    (0, "linear", "walk", dict(position=(-4.6, -.5), yaw=.05)),
    (4.2, "linear", "walk", dict(position=(-.1, -.1), yaw=.25)),
    (4.8, "out", "stop", dict(position=(.15, 0), yaw=.35)),
    (5.6, "smooth", "stop", {}),
    (6.8, "smooth", "warm", dict(position=(.42, .12), yaw=.40))])

# ---- camera: (start, s from 0 to 1 -> eye, target, lens)
SHOTS = [
    (0, lambda s: (vec(-3.4 + 1.6 * s, -5.6, 1.1), vec(-2.6 + 2.4 * s, 0, 1.0), 42)),
    (3.0, lambda s: (vec(1.7, -2.7 + .3 * s, 1.55), vec(-1.0 + .9 * s, -.1, 1.25), 42)),
    (5.2, lambda s: (vec(2.6 - .3 * s, -3.0, 1.0), vec(.75, .2, .95), 40))]


class Traveler(Scene):
    duration = 8.
    seed = 3
    fade = (.4, .8)

    # ---------------------------------------------------------------- textures
    def paint(self):
        t = self.textures
        for name, color in (("cloth", (96, 60, 44)), ("trousers", (62, 58, 56)), ("hood", (58, 72, 58))):
            t.put(name, t.cloth(color))
        for name, color in (("skin", (182, 126, 94)), ("hand", (176, 120, 90)), ("leather", (84, 56, 36)), ("dark", (38, 32, 28)), ("gold", (170, 128, 62)), ("stone", (104, 104, 104))):
            t.put(name, t.solid(32, 32, color, .3))
        t.put("bark", t.planks((58, 46, 38), 8, 32, 32))
        hair = (72, 50, 34)
        t.put("hair", t.hair(hair))
        t.put("tips", t.hair(hair), t.fringe())
        body.draw_faces(t, "face", skin=(182, 126, 94), eye=(104, 78, 52), hair=hair, age=.3)
        t.put("ground", t.solid(128, 128, (66, 70, 50), .6, 6, 5))
        leaves = t.noise(64, 64, 8, 4)
        y, x = np.mgrid[:128, :64]
        crown = np.abs(x - 31.5) + t.rng.random((128, 64)) * 6 < 2 + 28 * ((y % 32) / 32 * .4 + y / 128 * .65)
        t.put("pine", np.array((34, 50, 44)) * (.5 + np.tile(leaves, (2, 1))[..., None]), crown * 255)
        yy, xx = np.mgrid[:128, :1024]
        sky = np.array((18, 24, 44)) + (np.array((74, 82, 104)) - (18, 24, 44)) * np.clip(yy / 128, 0, 1)[..., None] ** 2
        sky[(t.rng.random((128, 1024)) > .9985) & (yy < 90)] = 200, 206, 220                       # stars
        moon = np.hypot((xx - 300) * 1.25, yy - 60)
        sky[moon < 7] = 226, 226, 206
        t.put("sky", sky + np.array((40, 44, 50)) * np.exp(-(moon / 26)[..., None] ** 2), colors=128)

    # ---------------------------------------------------------------- person
    def person(self):
        head = join([body.bare_head("face"), body.short_hair("hair", "tips"), body.short_beard("tips"), body.moustache("hair")])
        parts = simple_person("face", head)
        parts["collar"] = loft([(.385, .088, .098, -.022), (.365, .118, .136, -.022), (.310, .146, .212, -.020), (.225, .164, .252, -.012)], "hood", 14, False, u_repeat=3)
        pack = join([box((-.31, -.15, -.10), (-.09, .15, .24), "leather", 3, (.85, .9)), loft([(.20, .06, .06), (-.20, .06, .06)], "hood", 8).at(basis((0, 1, 0), (1, 0, 0)), (-.20, 0, .29))])
        parts["chest"] = join([parts["chest"], pack])
        staff = loft([(.62, .010, .010), (.58, .024, .024), (.0, .018, .018), (-1.0, .015, .015)], "bark", 6)
        return Character(parts, "face", item=staff)

    # ---------------------------------------------------------------- place
    def place(self):
        r, o = np.random.default_rng(8), []
        a = np.linspace(-26, 26, 40)
        height = lambda x, y: .10 * math.sin(x * .7) * math.cos(y * .6) * min(1, math.hypot(x * .5, y) / 5)
        p = np.array([[(x, y, height(x, y)) for x in a] for y in a])
        o.append(grid(p, np.tile((0, 0, 1.), (40, 40, 1)), p[..., :2] * .25, "ground"))
        for _ in range(70):
            x, y = r.uniform(-20, 20), r.choice([r.uniform(2.6, 18), r.uniform(-20, -9)])
            s = r.uniform(4, 7.5)
            for q in (.3, .3 + math.pi / 2):                                                       # each tree is two crossed pictures
                d = vec(math.cos(q), math.sin(q), 0) * s * .26
                o.append(quad([vec(x, y, s) - d, vec(x, y, s) + d, vec(x, y, -.1) + d, vec(x, y, -.1) - d], "pine", normal=normalize(vec(-.2, -.7, .5))))
        for i in range(9):
            q = i / 9 * 2 * math.pi
            s = r.uniform(.09, .14)
            o.append(loft([(s, s * .4, s * .4), (s * .6, s, s * .9), (-.05, s, s)], "stone", 6).at(rot_z(q * 3), FIRE + vec(math.cos(q), math.sin(q), 0) * .48))
        for i in range(5):
            q = i / 5 * 2 * math.pi
            o.append(loft([(.55, .035, .035), (0, .05, .05)], "bark", 6).at(basis((-math.cos(q) * .6, -math.sin(q) * .6, .7), (0, 0, 1)), FIRE + vec(math.cos(q), math.sin(q), .05) * .32))
        o.append(loft([(1.5, .16, .16), (0, .18, .18)], "bark", 8).at(basis((.35, 1, 0), (0, 0, 1)), FIRE + vec(.75, -.35, .14)))                # a log to sit on
        return join(o)

    def setup(self):
        self.paint()
        self.look = Look(sun_direction=(-.45, .55, .6), sun_color=(.34, .42, .62), ambient_low=(.13, .15, .21), ambient_high=(.21, .25, .34),
                         fog_color=(.13, .16, .23), fog_density=1 / 20, exposure=1.35, shadow_center=(-.5, 0, 0), shadow_size=(8, 7, 30))
        self.characters = {"traveler": self.person()}
        self.scenery = [self.place()]
        self.embers = Particles(self.rng)

    # ---------------------------------------------------------------- 30 times per second
    def step(self, t, dt):
        c = self.characters["traveler"]
        c.look_at = FIRE[:2]
        c.expression = "blink" if t % 2.9 < .12 else ""
        self.mesh = c.place(WALK.at(t), dt)
        for _ in c.steps:
            self.log(t, "step")
        if self.rng.random() < .5:
            self.embers.one(FIRE + self.rng.normal(size=3) * (.1, .1, 0) + vec(0, 0, .4), (*self.rng.normal(size=2) * .15, 1.1), 1.5, (1.6, .7, .2), size=.018, gravity=-.2)
        self.embers.step(dt)

    # ---------------------------------------------------------------- 15 times per second
    def draw(self, t):
        i = max(k for k, s in enumerate(SHOTS) if s[0] <= t)
        end = SHOTS[i + 1][0] if i + 1 < len(SHOTS) else self.duration
        eye, target, fov = SHOTS[i][1]((t - SHOTS[i][0]) / (end - SHOTS[i][0]))
        flicker = 1 + .10 * math.sin(t * 13) + .07 * math.sin(t * 29 + 1)
        f = Frame(Camera(eye, target, fov), self.look, [PointLight(FIRE + vec(0, 0, .55), (1, .52, .20), 2.6 * flicker, .5, .8), PointLight(eye + vec(0, 0, 1), (.5, .6, .9), 1.1, 3., .75)])
        f.add(self.scenery[0])
        f.add(self.mesh, grounded=True)
        f.blob_shadow(*self.characters["traveler"].joints["pelvis"][:2])
        for m in range(2):
            f.sprite(FIRE + vec(.05 * math.sin(t * 7 + m), -.05 * m, .42), .30 - .06 * m, "fire%d" % ((int(t * 10) + m) % 4), ADD, height=.44 - .08 * m)
        f.sprite(FIRE + vec(0, 0, .4), 1.2, "glow", ADD, (.32, .14, .04))
        self.embers.draw(f)
        return f

    # ---------------------------------------------------------------- sound: same seconds as above
    def sound(self, m):
        m.add(m.edges(m.wind()), 0, .16, -.2, .1)
        m.fire(1.3, .2)
        m.add(m.edges(m.drone(((73.4, .6), (110, .5), (146.8, .25)))), 0, .06)
        for t, _ in self.events:
            m.add(m.step(), t, .35, wet=.1)
        for t, note in ((4.9, 146.8), (5.4, 220), (5.9, 261.6), (6.5, 220), (7.0, 174.6)):
            m.add(m.pluck(note), t, .30, .1, .6)
