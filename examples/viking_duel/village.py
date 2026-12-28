"""The place: shore, longhouses, ship, trees, stones and fires."""
import math

import numpy as np

from ps1engine import basis, box, grid, join, loft, normalize, quad, rot_x, rot_y, rot_z, texture_id, triangle, vec

from warriors import shield

BONFIRE = (4.6, 3.6)
TORCHES = [(-4.6, 3.4), (-7.2, -1.5), (6.4, -2.4)]


def ground_height(x, y):
    """Flat where they fight, uneven around, going down to the sea."""
    d = max(0, math.hypot(x, y) - 6)
    return .16 * math.sin(x * .6 + 1) * math.cos(y * .5) * min(d / 3, 1) + max(0, -y - 6) * .12 + max(0, abs(x) - 11) * .16 - max(0, y - 9) * .28


def _on_ground(mesh, x, y, turn=0.):
    return mesh.at(rot_z(turn), (x, y, ground_height(x, y)))


def _ground():
    xs = np.concatenate([np.linspace(-32, -7, 14)[:-1], np.linspace(-7, 7, 35), np.linspace(7, 32, 14)[1:]])
    ys = np.concatenate([np.linspace(-26, -6, 11)[:-1], np.linspace(-6, 6, 30), np.linspace(6, 13, 6)[1:]])
    h = ground_height
    p = np.array([[(x, y, h(x, y)) for x in xs] for y in ys])
    n = np.array([[normalize(vec(h(x - .3, y) - h(x + .3, y), h(x, y - .3) - h(x, y + .3), .6)) for x in xs] for y in ys])
    g = grid(p, n, p[..., :2] * .21, "ground0")
    c = g.pos.mean(1)
    r = np.hypot(c[:, 0], c[:, 1]) + .5 * np.sin(c[:, 0] * 1.7) * np.cos(c[:, 1] * 1.3)
    snow = np.where(c[:, 1] < 8, np.digitize(r, (5.6, 6.6, 7.6)), 0)                  # snow grows away from where people walk
    g.tex[:] = np.array([texture_id("ground%d" % i) for i in range(4)])[snow]
    return g


def _house(length=9, wide=2.6, high=3.6):
    q, n, l = [], 6, length
    for s in (1, -1):
        roof = [[(-l / 2 - .4 + (l + .8) * j / n, s * (wide + .5) * i / 3, high - (high - .7) * (i / 3) ** .9) for j in range(n + 1)] for i in range(4)]
        q.append(grid(roof, np.tile(normalize(vec(0, s * .8, .6)), (4, n + 1, 1)), [[(j * .8, i * .4) for j in range(n + 1)] for i in range(4)], "thatch"))
        q.append(box((-l / 2, s * wide - .1, 0), (l / 2, s * wide + .1, 1.3), "wood", .6))
    for e in (-1, 1):
        x = e * l / 2
        q.append(triangle([(x, -wide, 1.0), (x, wide, 1.0), (x, 0, high - .1)], "wood", (e, 0, 0), [(0, 1), (3, 1), (1.5, 0)]))
        q.append(quad([(x, -wide, 1.0), (x, wide, 1.0), (x, wide, -.2), (x, -wide, -.2)], "wood", ((0, 0), (3, 0), (3, 1), (0, 1)), (e, 0, 0)))
        q.append(quad([(x + e * .03, -.5, 1.75), (x + e * .03, .5, 1.75), (x + e * .03, .5, -.1), (x + e * .03, -.5, -.1)], "dark", normal=(e, 0, 0)))
        for s in (1, -1):
            q.append(loft([(1.5, .03, .05), (0, .06, .09)], "wood", 5).at(basis((0, -s * .75, .95), (1, 0, 0)), (x + e * .35, s * .55, high - .85)))
    return join(q)


def _longship():
    q, n, m = [], 15, 7
    p, nrm, uv = np.zeros((n, 2 * m - 1, 3)), np.zeros((n, 2 * m - 1, 3)), np.zeros((n, 2 * m - 1, 2))
    for i in range(n):
        s = i / (n - 1) * 2 - 1
        beam, keel, top = 1.35 * (1 - abs(s) ** 2.6) + .03, .05 + abs(s) ** 4, 1.05 + 1.5 * abs(s) ** 4
        for j in range(2 * m - 1):
            f = (j - (m - 1)) / (m - 1)
            p[i, j] = s * 5.6, beam * math.copysign(abs(f) ** .6, f), keel + (top - keel) * abs(f) ** 2.2
            nrm[i, j], uv[i, j] = normalize(vec(s * .4, f * 1.5, -.35)), (s * 3, abs(f) * 1.3)
    q.append(grid(p, nrm, uv, "hull"))
    curl = [(5.3, 1.5), (5.75, 2.5), (5.95, 3.3), (5.7, 3.9), (5.25, 3.9), (5.15, 3.5), (5.4, 3.35)]
    for s, line in ((1, curl), (-1, [(5.3, 1.5), (5.75, 2.4), (5.8, 3.2), (5.5, 3.7)])):
        for a, b in zip(line, line[1:]):
            a, b = vec(s * a[0], 0, a[1]), vec(s * b[0], 0, b[1])
            q.append(loft([(np.linalg.norm(b - a) + .04, .10, .07), (-.04, .12, .08)], "hull", 6).at(basis(b - a, (0, 1, 0)), a))
    q += [loft([(6.2, .06, .06), (.3, .11, .11)], "wood", 7), loft([(2.6, .05, .05), (-2.6, .05, .05)], "wood", 6).at(rot_x(math.pi / 2), (0, 0, 5.4))]
    sail = [[((.35 if 0 < i < 4 else 0) * math.sin(j * 1.3), -2.4 + 4.8 * j / 6, 5.35 - .42 * i - (.12 * math.sin(j * 2.2) if i else 0)) for j in range(7)] for i in range(5)]
    q.append(grid(sail, np.tile(normalize(vec(.3, -1, .2)), (5, 7, 1)), [[(j / 3, i / 5) for j in range(7)] for i in range(5)], "sail"))
    for i in range(7):
        for s in (1, -1):
            x = -3.3 + i * 1.1
            q.append(shield(("red_shield", "blue_shield")[i % 2]).at(rot_z(s * math.pi / 2), (x, s * 1.33 * (1 - abs(x / 5.6) ** 2.6) + s * .08, 1.02), .8))
    return join(q)


def village():
    r, o = np.random.default_rng(3), [_ground(), _longship().at(rot_z(.22) @ rot_x(.10), (2.2, 10.2, -.25))]
    o += [_on_ground(_house(), -10, 5.5, -.5), _on_ground(_house(7, 2.2, 3.1), 11.5, 1.5, 1.9), _on_ground(_house(), -13, -9, .9)]
    for i in range(34):                                                                                                             # palisade
        x = -15 + i * .42 + r.random() * .1
        o.append(_on_ground(loft([(2.5 + r.random() * .4, .01, .01), (2.1, .17, .17), (-.3, .2, .2)], "bark", 6), x, -11 + .02 * x * x))
    for x, y, s in ((-17, 9, 6), (-19, 3, 7.5), (16, 8, 7), (19, 5, 8), (21, -1, 7), (17, -6, 6.5), (-18, -3, 7), (14, -10, 7), (9, -13, 7), (20, 10, 6), (-21, 8, 8), (4, -14, 6.5), (-6, -15, 7), (24, 4, 9)):
        for a in (.3, .3 + math.pi / 2):                                                                                            # each tree is two crossed pictures
            d, c = vec(math.cos(a), math.sin(a), 0) * s * .27, vec(x, y, ground_height(x, y) - .2)
            o.append(quad([c - d + vec(0, 0, s), c + d + vec(0, 0, s), c + d, c - d], "pine", normal=normalize(vec(-.2, -.6, .6))))
    for _ in range(26):
        a, d = r.random() * 6.28, 6.6 + r.random() * 5
        s = .15 + r.random() * .4
        o.append(_on_ground(loft([(s * .8, s * .3, s * .35, .05), (s * .5, s * .85, s * .7), (-.1, s, s * .9)], "stone", 6), d * math.cos(a), d * math.sin(a) * .8, a * 3))
    o.append(loft([(2.3, .08, .22), (1.9, .14, .45), (1.0, .17, .52), (-.2, .17, .48)], "carved_stone", 8).at(rot_z(-1.9) @ rot_y(-.05), (-5.2, 4.3, 0)))
    for i in range(6):
        a = i * math.pi / 3
        o.append(loft([(1.15, .05, .05), (0, .08, .08)], "bark", 6).at(basis((-math.cos(a) * .6, -math.sin(a) * .6, .75), (0, 0, 1)), (BONFIRE[0] + math.cos(a) * .6, BONFIRE[1] + math.sin(a) * .6, .02)))
    o += [_on_ground(loft([(1.75, .05, .05), (1.5, .035, .035), (-.1, .04, .04)], "bark", 6), x, y) for x, y in TORCHES]
    o += [_on_ground(loft([(.85, .24, .24), (.45, .30, .30), (0, .24, .24)], "wood", 9), x, y) for x, y in ((-6.6, 1.2), (7.3, 2.6), (7.9, 2.0))]          # barrels
    return join(o)


def sea(t):
    xs, ys = np.linspace(-60, 60, 17), (9.5, 12, 15, 19, 25, 34, 48, 58)
    p = np.array([[(x, y, -.42 + .03 * math.sin(x + t + y)) for x in xs] for y in ys])
    return grid(p, np.tile(normalize(vec(.1, .35, 1)), (len(ys), len(xs), 1)), p[..., :2] * .16 + np.array((t * .02, -t * .035)), "water")
