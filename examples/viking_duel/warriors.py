"""The two fighters and what they carry."""
import math

import numpy as np

from ps1engine import Character, box, join, loft, rot_y, rot_z, smooth_grid, triangle, vec
from ps1engine import body


def shield(front):
    parts, n = [], 12
    for j in range(n):
        a, b = j / n * 2 * math.pi, (j + 1) / n * 2 * math.pi
        edge = lambda q, x: (x, .43 * math.cos(q), .43 * math.sin(q))
        uv = [(.5, .5)] + [(.5 + math.cos(q) * .5, .5 - math.sin(q) * .5) for q in (a, b)]
        m = triangle([(.04, 0, 0), edge(a, 0), edge(b, 0)], front, (1, 0, 0), uv)
        out = np.array([[1, .5 * math.cos(q), .5 * math.sin(q)] for q in ((a + b) / 2, a, b)])      # rounded light
        m.nrm[0] = out / np.linalg.norm(out, axis=1, keepdims=True)
        parts += [m, triangle([(.02, 0, 0), edge(a, -.02), edge(b, -.02)], "wood", (-1, 0, 0), uv)]
    parts.append(loft([(.10, .03, .03), (.075, .075, .075), (.02, .10, .10)], "iron", 8).at(rot_y(math.pi / 2)))
    return join(parts)


def axe():
    blade, middle = [(.02, .62), (.10, .60), (.22, .68), (.235, .52), (.19, .38), (.10, .49), (.02, .50)], (.1, .55)
    parts = [loft([(.62, .016, .02), (-.22, .018, .022)], "wood", 6), box((-.04, -.028, .49), (.03, .028, .62), "iron", 2)]
    for side in (1, -1):
        p = lambda q: (q[0], .022 * (1 - q[0] / .235) * side, q[1])
        for a, b in zip(blade, blade[1:] + blade[:1]):
            parts.append(triangle([p(middle), p(a), p(b)], "iron", (.25, side, .1), [(q[0] * 2, q[1] * 2) for q in (middle, a, b)]))
    return join(parts).at(scale=1.12)


def sword():
    return join([loft([(.95, .002, .002), (.86, .026, .007), (.08, .034, .009)], "iron", 6), box((-.10, -.02, .05), (.10, .02, .085), "gold", 4),
                 loft([(.05, .017, .017), (-.09, .017, .017)], "leather", 6), loft([(-.08, .02, .02), (-.105, .04, .025), (-.13, .02, .02)], "gold", 6)])


def helmet():
    """Dome with ribs, band and nose guard. No horns: they are a stage invention of the 19th century."""
    dome = [(.345, .006, .006), (.330, .040, .040), (.295, .086, .082), (.250, .117, .109), (.205, .131, .120), (.172, .134, .123)]
    parts = [loft([r + (-.010, 0) for r in dome], "iron", 12, False),
             loft([(.198, .139, .128, -.010, 0), (.190, .143, .132, -.010, 0), (.168, .143, .132, -.010, 0), (.162, .137, .126, -.010, 0)], "gold", 12, False)]
    for angle in (0, 90, 180, 270):
        q = math.radians(angle)
        d, e, line = vec(math.cos(q), math.sin(q), 0), vec(-math.sin(q), math.cos(q), 0), []
        for z, rx, ry in dome[1:]:
            c = vec(-.010, 0, z + .001) + d * ((rx if angle % 180 == 0 else ry) + .001)
            line.append([c - e * .012, c + d * .004, c + e * .012])
        parts.append(smooth_grid(line, [[(0, i * .3), (.2, i * .3), (.4, i * .3)] for i in range(len(line))], "gold"))
    guard = [(.130, .014, .186), (.130, .011, .160), (.139, .010, .125), (.150, .013, .102)]
    parts.append(smooth_grid([[(x - .006, -w, z), (x + .003, 0, z), (x - .006, w, z)] for x, w, z in guard], [[(0, i * .2), (.1, i * .2), (.2, i * .2)] for i in range(4)], "iron"))
    return join(parts)


def _full_beard(tips):
    side = body.to_the_side
    return join([body.shell(-98, 98, lambda a: side(a, .036, .135), lambda a: side(a, -.150, .0, 8, 85), lambda a, f: .006 + .020 * f * math.cos(math.radians(a) * .8), tips, 14, 5, .012, .012, 2.),
                 body.shell(-62, 62, lambda a: side(a, .026, .06), lambda a: side(a, -.195, -.06, 4, 60), lambda a, f: .012 + .012 * f, tips, 8, 5, .012, .012, 1.3)])


def _parts(name, head, armor, tunic, width, repeat):
    """What both have in common. armor: what covers chest and shoulders."""
    w = width
    waist = join([body.hips(armor, width=w, u_repeat=repeat), box((.085, -.185 * w, -.015), (.150, -.135 * w, .080), "leather", 5, (.8, .8)).at(rot_z(.12)),               # pouch
                  loft([(.02, .013, .020), (-.19, .011, .017), (-.225, .004, .006)], "leather", 6).at(rot_y(.35), (-.02, .200 * w, .07)),                                  # knife
                  loft([(.085, .012, .012), (.02, .010, .012)], "wood", 6).at(rot_y(.35), (-.02, .200 * w, .07))])
    bracer = [loft([(.185, .050, .049), (.175, .054, .053), (.06, .045, .043), (.05, .040, .039)], "leather", 9, False),
              loft([(.165, .056, .055), (.150, .0555, .0545)], "gold", 9, False), loft([(.085, .0495, .0475), (.070, .0485, .0465)], "gold", 9, False)]
    shin = join([loft([(.445, .060, .060), (.415, .078, .076, .006), (.375, .084, .082, .004), (.335, .074, .073, -.004)], name + "_trousers", 9),
                 loft([(.350, .064, .064, -.004), (.285, .070, .067, -.014), (.20, .062, .058, -.012), (.10, .047, .045, -.002), (.0, .044, .044)], "wraps", 9)])
    return dict(head=head, neck=body.neck(), chest=body.chest(armor, w, repeat, 1.4 if armor == "mail" else .8), hips=waist,
                skirt=body.skirt([(.07, .140 * w, .172 * w), (-.06, .156 * w, .186 * w), (-.19, .178 * w, .204 * w), (-.33, .196 * w, .222 * w)], tunic),
                upper_arm=body.limb(armor, .29, .058, .070), forearm=join([body.limb(tunic if armor == "mail" else "skin", .26, .036, .050, 1.10)] + bracer),
                thigh=body.limb(name + "_trousers", .44, .074, .104, 1.03, 9, .008), shin=shin, hand=body.fist())


def red():
    w = 1.1
    hair = body.shell(98, 262, lambda a: .17, lambda a: -.105 - .02 * math.cos(math.radians(a * 3)), lambda a, f: .010 + .012 * f, "red_tips", 10, 4, .010, .05, 2.)
    head = join([body.bare_head("red_face", tuck_top=.014), _full_beard("red_tips"), hair, helmet(), body.moustache("red_hair", .030)])
    p = _parts("red", head, "mail", "red_tunic", w, 3)
    p["skirt"] = join([p["skirt"], body.skirt([(.07, .146 * w, .178 * w), (-.08, .168 * w, .198 * w), (-.22, .194 * w, .222 * w)], "mail", 4, .016)])
    p["upper_arm"] = join([p["upper_arm"], loft([(.10, .074, .074), (.03, .079, .079)], "red_tunic", 9, False, v_repeat=1, v_start=.78)])
    p["foot"] = body.boot()
    p["collar"] = join([loft([(.355, .078, .082, -.012), (.335, .092, .112, -.014), (.300, .118, .180, -.012), (.255, .146, .232, -.006), (.205, .160, .246, .004)], "mail", 14, False, u_repeat=4, v_repeat=.8),
                        loft([(.372, .074, .076, -.010), (.345, .086, .096, -.012)], "red_tunic", 12, False, v_repeat=.3)])
    p["collar"].pos[..., :2] *= w
    return Character(p, "red_face", axe(), .62, shield("red_shield"), width=w)


def blond():
    head = join([body.bare_head("blond_face"), body.short_beard("blond_tips"), body.long_hair("blond_hair", "blond_tips"), body.moustache("blond_hair")])
    p = _parts("blond", head, "blue_tunic", "blue_tunic", 1., 2)
    p["foot"] = body.boot(cuff="fur")
    p["collar"] = join([loft([(.385, .088, .094, -.022), (.372, .112, .128, -.024), (.325, .146, .205, -.026), (.255, .170, .262, -.020)], "fur", 14, False, u_repeat=3),
                        loft([(.300, .160, .235, -.024), (.235, .182, .278, -.020), (.150, .176, .272, -.012)], "fur_tips", 14, False, u_repeat=3)])
    return Character(p, "blond_face", sword(), .9, shield("blue_shield"), cape="cape")
