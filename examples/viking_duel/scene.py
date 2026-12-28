"""Viking duel, 30 s: the complete example. A fight told in 14 shots, with sound.

choreography.py has the timing, warriors.py the people, village.py the place, paint.py the textures and score.py the sound."""
import math

import numpy as np

from ps1engine import ADD, BLEND, SOLID, Camera, Debris, Frame, Particles, PointLight, Scene, Snow, Trail, camera_shake, current_shot, hit_stop, vec

import choreography as plan
from paint import paint
from score import score
from village import BONFIRE, TORCHES, ground_height, sea, village
from warriors import blond, red

SPARK, WOOD, SNOW, DUST = (1.6, 1.0, .4), (.55, .38, .22), (.9, .87, .82), (.85, .8, .72)


class Duel(Scene):
    duration = plan.DURATION
    seed = 7

    def setup(self):
        paint(self.textures)
        self.characters = {"red": red(), "blond": blond()}
        self.scenery = [village()]
        self.air, self.debris, self.snow = Particles(self.rng), Debris(), Snow()
        self.trails = {"red": Trail(), "blond": Trail((.75, .88, 1.0))}
        self.pending = sorted([(t, "hit") for t, _ in plan.HITS] + [(t, "fall") for t, _ in plan.FALLS])
        self.stuck = None

    def step(self, t, dt):
        r, b = self.characters["red"], self.characters["blond"]
        body_time = hit_stop(t, plan.HITS)
        pr, pb = plan.RED.at(body_time), plan.BLOND.at(body_time)
        r.expression, b.expression = plan.expression("red", t), plan.expression("blond", t)
        r.look_at, b.look_at = pb["position"], pr["position"]
        if t >= plan.AXE_STUCK and self.stuck is None:
            self.stuck = r.joints["item_rotation"].copy(), r.joints["hand"].copy()
        self.meshes = [r.place(pr, dt, self.aim(pr, b), item_at=self.stuck), b.place(pb, dt, self.aim(pb, r), show_left=t < plan.SHIELD_BREAKS + .02)]
        self.stand = [vec(*p["position"], 0) for p in (pr, pb)]
        for name, c in self.characters.items():
            self.trails[name].add(t, c.joints["item_middle"], c.joints["item_tip"])
            for foot in c.steps:
                self.log(t, "step " + name)
                self.air.burst((*c.feet[foot], .03), 2, (.75, .7, .62), .5, "puff", BLEND, .09, 1.5, .5, .35)
        while self.pending and self.pending[0][0] <= t:
            self.impact(*self.pending.pop(0))
        self.breath_and_embers(t)
        self.air.step(dt)
        self.debris.step(dt)

    @staticmethod
    def aim(pose, enemy):
        if enemy.joints is None:
            return None
        j = enemy.joints
        return {"shield": lambda: j["left_center"] + j["left_normal"] * .06 + vec(0, 0, .12), "weapon": lambda: j["item_middle"],
                "throat": lambda: j["head"] + vec(.2, 0, -.20), "ground": lambda: plan.AXE_FALLS_AT}[pose["aim_at"]]()

    def impact(self, t, kind):
        """What flies at the exact point of contact."""
        r, b, burst = self.characters["red"].joints, self.characters["blond"].joints, self.air.burst
        if kind == "fall":
            burst(dict(plan.FALLS)[t], 30, SNOW, 1.6, "puff", BLEND, .10, 4, .8, .7)
        elif t == 11.05:                                  # axe on the shield
            burst(r["item_tip"], 22, SPARK, 2.4)
            burst(r["item_tip"], 10, WOOD, 1.6, "wood", SOLID, .03, 9, .8)
        elif t == 12.7:                                   # sword on the shield
            burst(r["left_center"] + r["left_normal"] * .1, 16, SPARK, 2.2)
            burst(r["left_center"], 8, WOOD, 1.5, "wood", SOLID, .03, 9, .8)
        elif t == 13.75:                                  # iron on iron
            burst(r["item_middle"], 34, (1.8, 1.3, .6), 3)
            burst(r["item_middle"], 1, (1.6, 1.2, .7), 0, "glow", ADD, .55, 0, .12)
        elif t == plan.SHIELD_BREAKS:
            burst(b["left_center"], 40, (.8, .55, .32), 3, "wood", SOLID, .045, 9, 1.1)
            burst(b["left_center"], 18, SPARK, 3)
            self.break_shield(b)
        elif t == 19.25:                                  # shield on the chest
            burst(r["left_center"] + r["left_normal"] * .1, 16, DUST, 1.6, "puff", BLEND, .10, 1, .5, .5)
        elif t == 21.8:                                   # axe in the ground
            at = plan.AXE_FALLS_AT + vec(0, 0, .10)
            burst(at, 45, SNOW, 2.6, "puff", BLEND, .09, 6, .8, .8)
            burst(at, 22, (.35, .27, .2), 2.6, "dark", SOLID, .03, 9, .9)
        elif t == 22.95:                                  # kick
            burst(r["chest"], 12, DUST, 1.4, "puff", BLEND, .09, 1, .45, .5)

    def break_shield(self, j):
        mesh = self.characters["blond"].left_item
        c = mesh.pos.mean(1)
        quarter = ((np.arctan2(c[:, 2], c[:, 1]) + math.pi) // (math.pi / 2)).astype(int).clip(0, 3)
        for k in range(4):
            piece = mesh.select(quarter == k)
            q = piece.pos.mean((0, 1))
            speed = j["left_rotation"] @ vec(.9, q[1] * 6, q[2] * 4) + vec(.5 + k * .3, -.9 + .5 * k, 1.5)
            self.debris.throw(piece.at(position=-q), j["left_center"] + j["left_rotation"] @ q, speed, j["left_rotation"], self.rng.normal(size=3), 7 + self.rng.random() * 5)

    def breath_and_embers(self, t):
        rng = self.rng
        for c, phase in zip(self.characters.values(), (0, .7)):
            if (t * .75 + phase) % 1 < .3:
                self.air.one(c.joints["mouth"], c.joints["face_forward"] * .45 + rng.normal(size=3) * .05 + vec(0, 0, .12), .9, (.95, .86, .76), "puff", BLEND, .045, -.15, .22)
        if round(t * 30) % 2 == 0:
            a = rng.random() * 6.28
            self.air.one((BONFIRE[0] + .25 * math.cos(a), BONFIRE[1] + .25 * math.sin(a), 1.1), (rng.normal() * .25, rng.normal() * .2, 1.3 + rng.random()), 1.8, (1.6, .7, .2), size=.035, gravity=-.3)

    def draw(self, t):
        i, s = current_shot(plan.SHOTS, t, self.duration)
        start, camera, key = plan.SHOTS[i]
        eye, target, fov = camera(s, *self.stand)
        shake_eye, shake_target = camera_shake(t, plan.HITS, self.rng)
        hand_held = vec(math.sin(t * 1.7), math.cos(t * 1.3), math.sin(t * 2.1)) * .012
        flicker = 1 + .10 * math.sin(t * 13) + .07 * math.sin(t * 29 + 1)
        lights = [PointLight((*BONFIRE, .9), (1, .50, .18), 3.2 * flicker), PointLight(key, (1, .66, .40), 9.5, 3., .75)]
        lights += [PointLight((x, y, 1.9), (1, .5, .18), .9 * flicker) for x, y in TORCHES]

        f = Frame(Camera(eye + hand_held + shake_eye, target + shake_target, fov), self.look, lights)
        f.add(self.scenery[0])
        f.add(sea(t))
        for mesh, c in zip(self.meshes, self.characters.values()):
            f.add(mesh, grounded=True)
            f.blob_shadow(*c.joints["pelvis"][:2])
        self.debris.draw(f)
        self.air.draw(f)
        self.snow.draw(f, t)
        self.draw_fires(f, t)
        for name, trail in self.trails.items():
            if name == "blond" or t < plan.AXE_STUCK - .85:
                trail.draw(f, t, since=start)
        return f

    @staticmethod
    def draw_fires(f, t):
        k, (x, y) = int(t * 10), BONFIRE
        for m in range(2):
            f.sprite((x + .12 * math.sin(t * 7 + m), y - .1 * m, .95), .62 - .1 * m, "fire%d" % ((k + m) % 4), ADD, (.8, .8, .8), height=1.0 - .15 * m)
        f.sprite((x, y, 1), 1.9, "glow", ADD, (.34, .15, .04))
        for m, (x, y) in enumerate(TORCHES):
            z = ground_height(x, y)
            f.sprite((x, y, 1.98 + z), .15, "fire%d" % ((k + m) % 4), ADD, height=.3)
            f.sprite((x, y, 1.95 + z), .7, "glow", ADD, (.28, .12, .03))

    def sound(self, mixer):
        score(mixer, self.events)
