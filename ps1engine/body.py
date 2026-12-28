"""Pieces to build people with: skull, face, hair, beard, limbs, hands, boots, skirts.

Every piece is a Mesh around its own joint. The names in quotes are textures: put them in your TextureSet.
Sizes in meters, for an adult of about 1.80 m.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from .mesh import basis, box, join, loft, normalize, quad, rot_x, rot_z, smooth_grid, triangle, vec
from .textures import to_image

# The skull: height, front, back and half width. Everything worn on the head follows these measures.
SKULL = np.array([(.300, .012, .040, .022), (.290, .050, .082, .062), (.262, .086, .116, .092), (.225, .104, .130, .107), (.185, .111, .133, .111),
                  (.166, .115, .131, .111), (.146, .104, .127, .109), (.118, .107, .118, .107), (.088, .105, .106, .100), (.062, .108, .092, .091),
                  (.034, .103, .078, .080), (.008, .106, .062, .062), (-.016, .088, .050, .042), (-.024, .040, .046, .030)])
ANGLES = [math.radians(x) for x in (-180, -140, -108, -84, -62, -42, -26, -12, 0, 12, 26, 42, 62, 84, 108, 140, 180)]


def _skull(z, column):
    return np.interp(z, SKULL[::-1, 0], SKULL[::-1, column])


def on_head(angle, z, offset=0, radius_from=None):
    """Point on the head at an angle (0 = front). radius_from: take the radius from another height, for hair that hangs loose."""
    q = z if radius_from is None else radius_from
    c, s = math.cos(angle), math.sin(angle)
    g = lambda v: math.copysign(abs(v) ** .86, v)
    return vec((_skull(q, 1 if c > 0 else 2) + offset) * g(c), (_skull(q, 3) + offset) * g(s), z)


def _face_uv(p, angle=None):
    u = .5 + .30 * p[1] / .113
    if angle is not None and abs(angle) > math.pi / 2:
        u = .5 + math.copysign(.30 + .19 * (abs(angle) - math.pi / 2) / (math.pi / 2), angle)
    return u, min(max((.30 - p[2]) / .33, .01), .99)


def _nose(texture):
    b1, b2 = (.112, -.008, .164), (.112, .008, .164)
    m1, m2 = (.128, -.0085, .122), (.128, .0085, .122)
    t1, t2 = (.143, -.010, .094), (.143, .010, .094)
    l1, l2 = (.106, -.025, .090), (.106, .025, .090)
    s1, s2 = (.100, -.018, .150), (.100, .018, .150)
    c1, c2, d = (.103, -.022, .118), (.103, .022, .118), (.112, 0, .079)
    faces = (((b1, b2, m2), (1, 0, .35)), ((b1, m2, m1), (1, 0, .35)), ((m1, m2, t2), (1, 0, .5)), ((m1, t2, t1), (1, 0, .5)),
             ((t1, t2, d), (.5, 0, -1)), ((t1, d, l1), (.2, -.6, -.9)), ((t2, d, l2), (.2, .6, -.9)),
             ((b1, m1, s1), (.5, -1, .1)), ((s1, m1, c1), (.5, -1, .1)), ((c1, m1, t1), (.6, -1, .2)), ((c1, t1, l1), (.6, -1, .1)),
             ((b2, m2, s2), (.5, 1, .1)), ((s2, m2, c2), (.5, 1, .1)), ((c2, m2, t2), (.6, 1, .2)), ((c2, t2, l2), (.6, 1, .1)))
    return join(triangle(p, texture, n, [_face_uv(q) for q in p]) for p, n in faces)


def bare_head(face, skin="skin", tuck_top=0.):
    """Head with nose and ears. face: the texture made by draw_face. tuck_top: shrinks the top, to fit under a helmet."""
    points, uvs = [], []
    for z in SKULL[:, 0]:
        p, u = [], []
        for a in ANGLES:
            q, g = on_head(a, z, -tuck_top if z > .19 else 0), abs(math.degrees(a))
            if 10 < g < 50:                                             # eye sockets, brow, cheeks
                q[0] += {.146: -.013, .166: .010, .118: .006, .088: -.007}.get(round(float(z), 3), 0) * (1 if g < 45 else .6)
            if 50 < g < 75 and z == .118:
                q[1] *= 1.03
            p.append(q)
            u.append(_face_uv(q, a))
        points.append(p)
        uvs.append(u)
    ear = loft([(.030, .006, .012), (.016, .012, .022), (-.012, .010, .016), (-.028, .005, .007)], skin, 6)
    return join([smooth_grid(points, uvs, face), _nose(face)] + [ear.at(rot_z(-s * .35), (-.012, s * .113, .128)) for s in (1, -1)])


def to_the_side(angle, center, side, start=35, end=95):
    """Goes from one value at the front to another at the side of the head. For the edges of hair and beard."""
    return center + (side - center) * min(max((abs(angle) - start) / (end - start), 0), 1) ** 1.1


def shell(start, end, top, bottom, offset, texture, columns=12, rows=5, volume=0., hang_from=.02, repeat=2., strand=.004):
    """Hair, beard or hood: a layer around the head between two angles (degrees).

    top, bottom: functions of the angle, giving the height. offset: function (angle, progress) giving the distance to the skin.
    Below hang_from it falls straight instead of following the chin."""
    points, uvs = [], []
    for i in range(rows + 1):
        f, p, u = i / rows, [], []
        for j in range(columns + 1):
            g = start + (end - start) * j / columns
            z = top(g) + (bottom(g) - top(g)) * f
            d = offset(g, f) + volume * math.sin(math.pi * min(f * 1.2, 1)) + (strand if j % 2 else -strand) * min(1, f * 2)
            p.append(on_head(math.radians(g), z, d, max(z, hang_from)))
            u.append((j / columns * repeat, f * .98))
        points.append(p)
        uvs.append(u)
    return smooth_grid(points, uvs, texture)


def moustache(hair, tip=.042):
    """tip: height of the ends; lower = longer."""
    parts = []
    for s in (1, -1):
        line = [(.118, .0, .076, .010), (.117, s * .018, .071, .010), (.106, s * .034, .056, .008), (.098, s * .040, tip, .003)]
        parts.append(smooth_grid([[(x - .004, y, z + w), (x + .009, y, z), (x - .002, y - s * .002, z - w)] for x, y, z, w in line],
                                 [[(i * .12, .2), (i * .12, .4), (i * .12, .6)] for i in range(4)], hair))
    return join(parts)


def short_beard(tips):
    return shell(-96, 96, lambda a: to_the_side(a, .034, .140), lambda a: to_the_side(a, -.058, .030, 10, 90), lambda a, f: .004 + .010 * f, tips, 14, 4, .006, .010, 2.)


def long_hair(hair, tips):
    """Parted, combed back and loose on the shoulders."""
    line = lambda a: .262 - .006 * math.cos(math.radians(a * 4)) if abs(a) < 30 else .262 - .100 * min((abs(a) - 30) / 55, 1)
    lock = loft([(.17, .010, .016), (.10, .012, .018), (.0, .011, .015), (-.075, .009, .010), (-.085, .012, .012), (-.12, .002, .002)], hair, 6, False)
    return join([shell(-180, 180, lambda a: .304, line, lambda a, f: .006 + .004 * f, hair, 18, 4, .008, .05, 3., .003),
                 shell(76, 284, lambda a: .245, lambda a: -.150 + .05 * (1 - min(abs(a - 76), abs(a - 284)) / 104), lambda a, f: .009 + .021 * f, tips, 14, 6, .010, .06, 2.5, .006)]
                + [lock.at(rot_x(s * .06), (.052, s * .104, .03)) for s in (1, -1)])


def short_hair(hair, tips):
    """Cropped, with an uneven edge."""
    line = lambda a: .250 - .006 * math.cos(math.radians(a * 5)) if abs(a) < 35 else .250 - .125 * min((abs(a) - 35) / 45, 1)
    return join([shell(-180, 180, lambda a: .304, line, lambda a, f: .007 + .005 * f, hair, 18, 4, .008, .05, 3., .003),
                 shell(80, 280, lambda a: .200, lambda a: .035, lambda a, f: .010 + .004 * f, tips, 14, 4, .006, .02, 2.5, .003)])


def limb(texture, length, start, end, bulge=1.12, sides=8, forward=0.):
    """Arm or leg segment, from the joint (z = length) to its end (z = 0). start: radius at the end, end: radius at the joint."""
    n, r0, r1 = length, start, end
    return loft([(n + .045, r1 * .55, r1 * .55), (n + .015, r1 * .95, r1 * .95), (n * .72, (r0 * .3 + r1 * .7) * bulge, (r0 * .3 + r1 * .7) * bulge, forward),
                 (n * .42, (r0 + r1) / 2 * bulge, (r0 + r1) / 2 * bulge, forward * .7), (n * .15, r0 * 1.02, r0 * 1.02), (-.03, r0 * .92, r0 * .92)], texture, sides)


def fist(texture="hand"):
    """Hand closed around a handle (the z axis): back, four bent fingers and thumb."""
    parts = [box((-.040, -.030, -.040), (.004, .034, .042), texture, 9, (.86, .86))]
    for i, l in enumerate((.040, .046, .045, .038)):
        z = -.043 + i * .0215
        parts += [box((-.030, -.036, z), (l - .008, -.012, z + .0195), texture, 9), box((l - .022, -.034, z + .001), (l, .018, z + .0185), texture, 9),
                  box((.000, .012, z + .002), (l - .004, .030, z + .0175), texture, 9)]
    parts.append(loft([(.055, .007, .007), (.038, .012, .011), (.0, .013, .013)], texture, 6).at(basis((.75, -.15, .45), (0, 1, 0)), (-.018, .030, .018)))
    return join(parts)


def boot(leather="leather", sole="dark", cuff=None):
    """Foot with heel, instep and toe. The leg of the boot goes up around the ankle."""
    rings = [(.205, .012, .010, .066), (.185, .026, .034, .062), (.130, .034, .047, .052), (.060, .040, .046, .040), (.0, .050, .040, .030), (-.055, .048, .037, .034), (-.080, .030, .026, .042)]
    foot = loft([(x, h, w, -(d - .036), 0) for x, h, w, d in rings], leather, 9).at(np.array([[0, 0, 1.], [0, 1, 0], [1, 0, 0]]))
    foot.pos[..., 2] = np.maximum(foot.pos[..., 2] - .046, -.092)
    return join([foot, box((-.082, -.036, -.100), (.190, .036, -.088), sole, 3),
                 loft([(.125, .063, .060), (.115, .070, .067), (.075, .066, .062), (.02, .056, .050), (-.03, .056, .046, .01)], leather, 9, False),
                 loft([(.150, .062, .060), (.128, .080, .077), (.098, .074, .071)], cuff or leather, 9, False)])


def neck(skin="skin"):
    return loft([(.43, .056, .056, .004), (.37, .058, .060), (.32, .068, .082, -.01), (.27, .085, .13, -.015)], skin, 9)


def chest(texture, width=1., u_repeat=2, v_repeat=.8):
    m = loft([(.335, .060, .070, -.012), (.305, .082, .125, -.012), (.262, .108, .192, -.008), (.205, .134, .218, .004), (.130, .146, .205, .010),
              (.045, .130, .176, .004), (-.045, .118, .156, .0), (-.11, .125, .158, .0)], texture, 14, u_repeat=u_repeat, v_repeat=v_repeat)
    m.pos[..., :2] *= width
    return m


def hips(texture, belt="leather", buckle="gold", width=1., u_repeat=2):
    w = width
    return join([loft([(.16, .122 * w, .158 * w), (.05, .132 * w, .166 * w), (.0, .138 * w, .170 * w), (-.1, .12, .15)], texture, 14, u_repeat=u_repeat, v_repeat=.7),
                 loft([(.132, .136 * w, .172 * w), (.125, .146 * w, .181 * w), (.083, .149 * w, .184 * w), (.076, .140 * w, .176 * w)], belt, 14, False),
                 box((.140 * w, -.030, .074), (.160 * w, .030, .134), buckle, 6), box((.146 * w, -.012, .088), (.166 * w, .012, .120), "dark", 6)])


def skirt(rings, texture, u_repeat=3, fold=.020, columns=20):
    """Tunic or coat below the belt. rings: (z, radius x, radius y) from top to bottom."""
    points, uvs, rows = [], [], len(rings) - 1
    for i, (z, rx, ry) in enumerate(rings):
        a = [j / columns * 2 * math.pi for j in range(columns + 1)]
        f = [fold * i / rows if j % 2 else 0 for j in range(columns + 1)]
        points.append([(-math.cos(a[j]) * (rx + f[j]), -math.sin(a[j]) * (ry + f[j]), z) for j in range(columns + 1)])
        uvs.append([(j / columns * u_repeat, (rings[0][0] - z) / (rings[0][0] - rings[-1][0]) * .96) for j in range(columns + 1)])
    return smooth_grid(points, uvs, texture)


EXPRESSIONS = ("", "blink", "shout", "pain")


def draw_face(textures, name, skin, eye, hair, expression="", age=.5, scar=False, beard=True, seed=0):
    """Puts the texture of a face in the set, seen from the front, in the same measures as the skull.

    skin, eye, hair: colors (r, g, b).
    Faces are the only textures with more than 16 colors, with a share kept for the eyes. With 16 the eyes disappear."""
    zoom = 4
    size = 128 * zoom
    rng, skin, hair = np.random.default_rng(seed), np.array(skin, float), np.array(hair, float)
    X, Y = lambda y: (64 + 340 * y) * zoom, lambda z: (.30 - z) / .33 * size
    shade = np.ones((size, size))
    yy, xx = np.mgrid[:size, :size]

    def stain(y, z, ry, rz, amount):                                            # soft shadow (or light, if negative) on both sides
        for g in ({1, -1} if y else {1}):
            shade[:] *= 1 - amount * np.exp(-(((xx - X(g * y)) / (340 * ry * zoom)) ** 2 + ((yy - Y(z)) / (rz / .33 * size)) ** 2))
    for s in ((.037, .150, .030, .019, .34), (.014, .150, .008, .016, .25), (.064, .080, .020, .030, .40), (.0, .074, .026, .007, .40), (.0, .031, .022, .007, .30),
              (.034, .112, .016, .010, -.16), (.0, .205, .05, .03, -.08), (.0, .012, .02, .012, -.12), (.105, .10, .03, .09, .22), (0, .128, .007, .028, -.16)):
        stain(*s)
    a = skin[None, None] * shade[..., None]
    a[..., 0] += 10 * np.exp(-(((np.abs(xx - X(0)) - 340 * .045 * zoom) / (340 * .02 * zoom)) ** 2 + ((yy - Y(.10)) / 60) ** 2))      # warm cheeks
    img = to_image(a)
    d = ImageDraw.Draw(img)
    P = lambda *p: [(X(y), Y(z)) for y, z in p]
    tone = lambda color, k: tuple(int(v * k) for v in color)
    deep, mid, black, brow = tone(skin, .42), tone(skin, .66), (26, 16, 12), tone(hair, .40)
    tense, closed = expression in ("shout", "pain"), expression in ("blink", "pain")
    for g in (1, -1):
        m = lambda *p: P(*[(g * y, z) for y, z in p])
        if closed:
            d.polygon(m((.014, .146), (.030, .157), (.048, .157), (.062, .148), (.048, .138), (.028, .137)), fill=mid)
            d.line(m((.014, .142), (.030, .139), (.048, .141), (.062, .147)), fill=black, width=11)
        else:
            d.polygon(m((.012, .140), (.024, .1495), (.044, .1545), (.063, .149), (.050, .1355), (.028, .1335)), fill=(244, 238, 224))
            disc = lambda r, c: d.ellipse([X(g * .037) - r * zoom, Y(.1435) - r * zoom, X(g * .037) + r * zoom, Y(.1435) + r * zoom], fill=c)
            disc(5.4, black); disc(4.7, tuple(eye)); disc(1.8, (6, 6, 8))
            d.rectangle([X(g * .037) - 3 * zoom, Y(.1435) - 2.4 * zoom, X(g * .037) - 1.4 * zoom, Y(.1435) - .9 * zoom], fill=(255, 252, 244))
            d.polygon(m((.006, .150), (.022, .164), (.048, .167), (.068, .156), (.064, .149), (.045, .1515), (.025, .1465), (.012, .139)), fill=mid)     # heavy lid
            d.line(m((.010, .1385), (.025, .1465), (.045, .1520), (.066, .1495)), fill=black, width=13)
            d.line(m((.016, .1365), (.029, .1325), (.050, .1345), (.062, .145)), fill=deep, width=6)
        d.line(m((.016, .127), (.034, .121), (.054, .127)), fill=mid, width=6)
        b = -.004 if tense else 0
        d.polygon(m((.006, .150 + b), (.007, .166 + b), (.030, .175 + b / 2), (.056, .182), (.073, .171), (.070, .166), (.052, .169), (.028, .161 + b / 2)), fill=brow)
        d.line(m((.0065, .186), (.0045, .166)), fill=deep if tense else mid, width=8)
        d.line(m((.026, .096), (.040, .078), (.045, .060)), fill=mid, width=7)
        d.ellipse([X(g * .011) - 1.8 * zoom, Y(.081) - 1.1 * zoom, X(g * .011) + 1.8 * zoom, Y(.081) + 1.1 * zoom], fill=black)                   # nostril
    for z in ((.222, .206) if age > .4 else (.212,)):
        d.line(P((-.040, z + .002), (-.012, z - .002), (.012, z - .002), (.040, z + .002)), fill=tone(skin, .78), width=5)
    if tense:
        d.polygon(P((-.031, .056), (-.018, .071), (.018, .071), (.031, .056), (.024, .032), (-.024, .032)), fill=(36, 10, 10))
        d.polygon(P((-.022, .067), (.022, .067), (.020, .058), (-.020, .058)), fill=(226, 216, 188))
        d.polygon(P((-.017, .036), (.017, .036), (.015, .042), (-.015, .042)), fill=(206, 194, 164))
    else:
        d.polygon(P((-.029, .049), (-.012, .0555), (.012, .0555), (.029, .049), (.013, .0445), (-.013, .0445)), fill=(138, 80, 62))
        d.line(P((-.033, .0465), (-.016, .0515), (.016, .0515), (.033, .0465)), fill=(56, 24, 20), width=6)
    if scar:
        d.line(P((-.052, .190), (-.040, .158)), fill=(224, 168, 146), width=9)
        d.line(P((-.036, .132), (-.024, .100)), fill=(224, 168, 146), width=9)
    a = np.asarray(img.resize((128, 128), Image.LANCZOS)).astype(float) * (.95 + .10 * rng.random((128, 128)))[..., None]
    y, x = np.mgrid[:128, :128]
    side = np.abs(x - 63.5) / 38.4
    strands = (.80 + .35 * np.repeat(rng.random((1, 128)), 128, 0))[..., None]
    scalp = (y < 19 + 3 * np.sin(x * .9) + 10 * np.clip(side - .75, 0, 1) * 4) | (side > 1.10)
    a = np.where(scalp[..., None], hair * .8 * strands, a)
    if beard:
        k = (np.clip((y - (98 - 34 * np.clip(side - .42, 0, .6))) / 9, 0, 1) * (side <= 1.1) * .75)[..., None]
        a = a * (1 - k) + hair * .62 * k
    img = to_image(a)
    few = lambda box_, n, method: np.asarray(img.crop(box_).quantize(n, method=method).convert("RGB")).reshape(-1, 3)
    colors = np.unique(np.concatenate([few((26, 22, 102, 122), 40, Image.Quantize.MEDIANCUT), few((40, 55, 88, 67), 24, Image.Quantize.MAXCOVERAGE)]), axis=0)
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(v) for v in np.concatenate([colors, np.repeat(colors[:1], 256 - len(colors), 0)]).reshape(-1)])
    textures.put(name + ("_" + expression if expression else ""), img.quantize(palette=palette, dither=Image.Dither.NONE).convert("RGB"), colors=None)


def draw_faces(textures, name, **how):
    """The four expressions at once: name, name_blink, name_shout, name_pain."""
    for e in EXPRESSIONS:
        draw_face(textures, name, expression=e, **how)
