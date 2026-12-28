"""The textures of the duel."""
import numpy as np
from PIL import Image, ImageDraw

from ps1engine.body import draw_faces

RED_HAIR, BLOND_HAIR = (142, 66, 30), (168, 134, 82)


def paint(t):
    """t: the TextureSet of the scene."""
    noise, solid, rng = t.noise, t.solid, t.rng
    t.put("skin", solid(32, 32, (196, 140, 104), .18))
    t.put("iron", solid(32, 32, (135, 135, 132), .35))
    t.put("gold", solid(16, 16, (190, 140, 60), .3))
    t.put("leather", solid(32, 32, (88, 56, 34), .4))
    t.put("dark", solid(32, 32, (44, 34, 28), .4))
    hand = solid(32, 32, (190, 134, 100), .14)
    hand[-5:] *= .72
    hand[:4] *= 1.08
    t.put("hand", hand)
    t.put("mail", t.chainmail())

    # clothes: cloth with an embroidered band near the hem
    red, blue = t.cloth((122, 38, 28)), t.cloth((52, 72, 84))
    red[52:58] = 176, 134, 60
    red[54:56, ::4] = 70, 30, 20
    blue[52:58] = 150, 146, 120
    blue[54:56, ::6] = 40, 50, 60
    t.put("red_tunic", red)
    t.put("blue_tunic", blue)
    t.put("red_trousers", t.cloth((78, 64, 48)))
    t.put("blond_trousers", t.cloth((62, 54, 50)))
    wraps = solid(64, 64, (112, 96, 72), .3)
    for y in range(0, 64, 9):
        wraps[y:y + 2] *= .5
    t.put("wraps", wraps)
    x = np.arange(64)
    cape = solid(64, 64, (78, 60, 46), .16) * (.86 + .20 * np.sin(x * 2 * np.pi * 4 / 64) + .08 * np.sin(x * .9))[None, :, None]
    cape[56:61] = 140, 104, 56
    cape[58, ::3] = 70, 44, 28
    t.put("cape", cape)
    t.put("fur", t.fur((104, 84, 64)))
    t.put("fur_tips", t.fur((104, 84, 64)), t.fringe(cut=.72, seed=5, width=7))

    # people
    for name, color, seed in (("red", RED_HAIR, 65), ("blond", BLOND_HAIR, 66)):
        t.put(name + "_hair", t.hair(color))
        t.put(name + "_tips", t.hair(color), t.fringe(seed=seed))
    draw_faces(t, "red_face", skin=(190, 130, 98), eye=(104, 150, 184), hair=RED_HAIR, scar=True, seed=65)
    draw_faces(t, "blond_face", skin=(200, 146, 112), eye=(116, 140, 92), hair=BLOND_HAIR, age=.2, seed=66)
    t.put("red_shield", _shield(t, [(150, 36, 26), (196, 176, 132)], 4))
    t.put("blue_shield", _shield(t, [(44, 74, 92), (190, 150, 62)], 3))

    # wood, straw, stone
    t.put("wood", t.planks((112, 72, 42)))
    t.put("hull", t.planks((96, 62, 38), 6, vertical=False))
    t.put("bark", t.planks((62, 46, 34), 8, 32, 32))
    straw = np.repeat(rng.random((1, 64)), 64, 0) * .75 + noise(64, 64, 8) * .5
    t.put("thatch", np.array((112, 96, 62)) * (.45 + straw[..., None] * .9) * (.75 + .4 * noise(64, 64, 5))[..., None])
    t.put("stone", solid(64, 64, (112, 110, 100), .45))
    t.put("carved_stone", _carved_stone(t))
    sail = t.cloth((176, 160, 124))
    sail[:, ::16] *= .8
    for i in range(0, 64, 16):
        sail[:, i:i + 8] = t.cloth((130, 40, 30))[:, i:i + 8]
    t.put("sail", sail)
    t.put("pine", *_pine(rng))

    # four grounds, from trodden earth to snow: the same stains with more and more white
    earth, stains = solid(128, 128, (84, 72, 54), .5, 6, 5), noise(128, 128, 5, 5)
    white = np.array((186, 186, 184)) * (.85 + .25 * noise(128, 128, 16))[..., None]
    for i, level in enumerate((.50, .46, .42, .38)):
        k = np.clip((stains - level) * 9, 0, 1)[..., None]
        t.put("ground%d" % i, earth * (1 - k) + white * k)
    waves = noise(64, 64, 4, 4)
    r = np.sin(np.mgrid[:64, :64][0] * 2 * np.pi * 8 / 64 + waves * 9) * .5 + .5
    t.put("water", np.array((70, 76, 74)) * (.55 + r * .55)[..., None] + np.array((60, 42, 20)) * (r ** 6)[..., None])
    t.put("sky", _sky(t), colors=224)


def _shield(t, colors, pairs, n=128):
    img = Image.new("RGB", (n, n))
    d = ImageDraw.Draw(img)
    for k in range(pairs * 2):
        d.pieslice([-30, -30, n + 30, n + 30], k * 180 / pairs + 11, (k + 1) * 180 / pairs + 11, fill=colors[k % 2])
    a = np.asarray(img) * np.clip(t.planks((255, 255, 255), 8, n, n) / 255. * 1.15, 0, 1.1) * (.65 + .6 * t.noise(n, n, 8))[..., None]
    y, x = np.mgrid[:n, :n] - 63.5
    rim = np.hypot(x, y) > 56
    a[rim] = np.array((84, 64, 44)) * (.7 + .5 * t.noise(n, n, 16))[rim][:, None]
    for k in range(16):
        c = k * np.pi / 8
        a[np.hypot(x - 59 * np.cos(c), y - 59 * np.sin(c)) < 2.2] = 170, 165, 150
    return a


def _carved_stone(t):
    """Strokes that remind of runes, without writing anything."""
    img = Image.fromarray(t.solid(64, 128, (116, 112, 100), .4).astype("uint8"))
    d = ImageDraw.Draw(img)
    for y in range(16, 112, 14):
        for x in (18, 30, 42):
            k = int(t.rng.integers(0, 4))
            d.line([(x, y), (x, y + 10)], fill=(120, 44, 30))
            d.line([(x, y + k * 2), (x + 6, y + k * 2 + 4)], fill=(120, 44, 30))
    return img


def _pine(rng):
    a, alpha = np.zeros((128, 64, 3)), np.zeros((128, 64))
    for y in range(128):
        half = 2 + 30 * ((y % 26) / 26 * .45 + y / 128 * .6)
        for x in range(64):
            if abs(x - 31.5) + rng.random() * 5 < half:
                alpha[y, x] = 255
                green = y % 26 > 5 or rng.random() < .4
                a[y, x] = np.array((36, 46, 34)) * (.6 + rng.random() * .7) if green else np.array((150, 152, 148)) * (.7 + .4 * rng.random())
    return a, alpha


def _sky(t):
    """Panorama: the middle of the first half is +y, where the sun goes down."""
    w, h = 1024, 192
    yy, xx = np.mgrid[:h, :w]
    e, side = 1 - yy / h, np.abs(((xx / w - .21 + .5) % 1) - .5) * 2
    horizon, sun = np.exp(-((e - .2) / .22) ** 2), np.exp(-(side / .16) ** 2)
    top, mid, hot = np.array((58, 56, 50)), np.array((150, 118, 84)), np.array((255, 226, 176))
    clouds = np.asarray(Image.fromarray(t.noise(w, h, 5, 5).astype("float32")).resize((w, h * 4)).crop((0, 0, w, h)))
    a = top + (mid - top) * np.clip(horizon * 1.1 + .15 * clouds, 0, 1)[..., None]
    a = a + (hot * 1.1 - a) * np.clip(sun * np.exp(-((e - .27) / .3) ** 2) * 1.15, 0, 1)[..., None]
    a = a * (.72 + .55 * clouds)[..., None] + np.array((60, 38, 16)) * np.clip((clouds - .55) * 4, 0, 1)[..., None] * (sun * .8 + .2)[..., None]
    for base, height, rock, seed, snow in ((.2, .42, (104, 96, 84), 3, (150, 138, 120)), (.16, .24, (62, 60, 54), 9, (104, 98, 88))):       # two ridges
        r, x, line = np.random.default_rng(seed), np.arange(w) / w, np.zeros(w)
        for waves, amount in ((3, 1), (7, .6), (15, .4), (33, .2), (70, .1)):
            phase = r.random()
            line += amount * np.abs(((x * waves + phase) % 1) * 2 - 1) * (.6 + .8 * r.random())
        line = base + height * (line - line.min()) / np.ptp(line)
        c = np.array(rock) * (1 + .35 * (t.noise(w, h, 12, 4) - .5))[..., None]
        peak = ((line - e) / height < .35 + .5 * (t.noise(w, h, 24, 3) - .5)) & (t.noise(w, h, 48, 3) > .45)
        c = np.where(peak[..., None], np.array(snow) * 1., c)
        a = np.where((e < line)[..., None], c + (hot * .8 - c) * (sun * .35)[..., None], a)
    a[e < .165] = 96, 86, 70
    k = np.clip((e - .72) / .22, 0, 1)[..., None]                              # one plain color at the top, where the panorama closes
    k = k * k * (3 - 2 * k)
    return a * (1 - k) + np.array((58, 54, 48)) * k
