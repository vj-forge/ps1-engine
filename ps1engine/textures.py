"""Pictures made by code, in the sizes and with the few colors the console used."""
import numpy as np
from PIL import Image

from .mesh import texture_names


def to_image(a):
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


class TextureSet:
    """Holds the textures of a scene.

        t = TextureSet(seed=7)
        t.put('wood', t.planks((112, 72, 42)))
    Every texture goes to 16 colors, unless put() says otherwise. Same seed, same pictures.
    """

    def __init__(self, seed=0, basics=True):
        self.rng = np.random.default_rng(seed)
        self.pixels, self.colors, self._packed = {}, {}, None
        if basics:
            self.effects()

    # ---------------------------------------------------------------- patterns: arrays (h, w, 3), from 0 to 255
    def noise(self, w, h, cells, octaves=3):
        """Smooth noise from 0 to 1 that repeats without a visible joint."""
        out, amp, total = np.zeros((h, w)), 1, 0
        for k in range(octaves):
            c = cells * 2 ** k
            g = np.pad(self.rng.random((c, c)), 3, mode="wrap")            # the border comes from the other side, so the edges meet
            big = Image.fromarray(g.astype("float32")).resize((w, h), Image.BICUBIC, box=(3, 3, 3 + c, 3 + c))
            out += amp * np.clip(np.asarray(big), 0, 1)
            total += amp
            amp *= .55
        return out / total

    def solid(self, w, h, color, contrast=.25, cells=8, octaves=4):
        """One color with stains and grain."""
        g = 1 + (self.noise(w, h, cells, octaves) - .5) * 2 * contrast + (self.rng.random((h, w)) - .5) * contrast * .5
        return np.clip(np.array(color)[None, None] * g[..., None], 0, 255)

    def cloth(self, color, size=64):
        a = self.solid(size, size, color, .3)
        a[::4] *= .88
        a[:, ::4] *= .92
        return a

    def hair(self, color, n=64):
        """Thin strands in groups, darker at the root and at the tip."""
        x, rng = np.arange(n), self.rng
        f = rng.random(n) * .30 + .20 * np.sin(x * 2 * np.pi * 5 / n + rng.random() * 6) + .12 * np.sin(x * 2 * np.pi * 11 / n + rng.random() * 6)
        g = np.array([np.roll(f, int(round(1.6 * np.sin(y / n * 5)))) for y in range(n)])
        g = .80 + g * .62 + (self.noise(n, n, 8) - .5) * .35
        e = np.linspace(0, 1, n)[:, None]
        g *= .80 + .32 * np.sin(np.pi * np.clip(e * .9 + .1, 0, 1))
        return np.array(color)[None, None] * g[..., None]

    def fur(self, color, n=64):
        a, rng = np.zeros((n, n)) + .62, self.rng
        for y in range(-4, n, 5):
            for x in range(0, n, 3):
                X = x + (y // 5 % 2) * 2 + rng.integers(-1, 2)
                v = .68 + rng.random() * .34
                for q in range(11):
                    for d in range(-1, 2):
                        if abs(d) <= (8 - q) / 6:
                            a[(y + q) % n, (X + d) % n] = v * (1.10 - q * .035)
        return np.array(color)[None, None] * (a * (.8 + .4 * self.noise(n, n, 5)))[..., None]

    def planks(self, color, count=4, w=64, h=64, vertical=True):
        a, s = np.zeros((h, w, 3)), w // count
        for i in range(count):
            g = np.repeat(self.rng.random((1, s)), h, 0) * .35 + self.noise(s, h, 6) * .4 + .5 + self.rng.random() * .2
            a[:, i * s:(i + 1) * s] = np.array(color)[None, None] * g[..., None]
            a[:, i * s] *= .3
        return a if vertical else a.transpose(1, 0, 2)

    def chainmail(self, color=(150, 150, 145), n=64):
        y, x = np.mgrid[:n, :n]
        r = np.hypot((x + (y // 4 % 2) * 2) % 4 - 1.5, y % 4 - 1.5)
        a = np.array(color)[None, None] * np.where((r > .8) & (r < 2), .95, .35)[..., None]
        return a * (.8 + .5 * self.noise(n, n, 6))[..., None]

    @staticmethod
    def fringe(n=64, cut=.62, seed=1, width=9):
        """Transparency that cuts the bottom of a texture in points, for hair, beard and fur."""
        rng, alpha, x = np.random.default_rng(seed), np.full((n, n), 255, "uint8"), 0
        while x < n:
            k = int(rng.integers(width - 3, width + 3))
            tip = cut + (1 - cut) * rng.random()
            for i in range(k):
                if x + i < n:
                    alpha[int(n * (tip - (tip - cut * .8) * abs(i - (k - 1) / 2) / (k / 2))):, x + i] = 0
            x += k
        return alpha

    def effects(self):
        """Textures the engine itself uses in sprites: white, glow, puff, flake, fire0 to fire3."""
        state, self.rng = self.rng, np.random.default_rng(1)              # does not disturb the seed of the scene
        y, x = np.mgrid[:32, :32]
        round_ = np.clip(1 - np.hypot(x - 15.5, y - 15.5) / 15.5, 0, 1)
        self.put("white", np.full((4, 4, 3), 255.), colors=None)
        self.put("glow", np.repeat((round_ ** 1.7 * 255)[..., None], 3, 2), colors=None)
        self.put("puff", np.full((32, 32, 3), 235.), (round_ * 255 * (.6 + .6 * self.noise(32, 32, 5))).clip(0, 255), colors=None)
        self.put("flake", np.full((8, 8, 3), 255.), (np.hypot(*(np.mgrid[:8, :8] - 3.5)) < 3.6) * 255, colors=None)
        for q in range(4):
            n = self.noise(32, 64, 4, 3)
            yy, xx = np.mgrid[:64, :32]
            h = 1 - yy / 63.
            v = np.clip(1.25 - np.abs(xx - 15.5) / (15.5 * (1.05 - h * .8)) - h * .55 + (n - .5) * 1.6, 0, 1)
            v[:2] = 0
            v = np.where(v > .12, v, 0)
            self.put("fire%d" % q, np.stack([v * 1.6, v ** 1.6 * .95, v ** 3 * .4], -1) * 255, colors=None)
        self.rng = state

    # ---------------------------------------------------------------- the set
    def put(self, name, picture, alpha=None, colors=16):
        """picture: array (h, w, 3) from 0 to 255, or a PIL image. alpha: array (h, w). colors: 2 to 256, or None to keep all."""
        img = picture if isinstance(picture, Image.Image) else to_image(picture)
        a = np.asarray(img.convert("RGBA")).copy()
        if alpha is not None:
            a[..., 3] = np.asarray(alpha).astype("uint8")
        self.pixels[name], self.colors[name], self._packed = a, colors, None

    def rgb(self, name):
        return self.pixels[name][..., :3].astype(float)

    def _reduced(self, name):
        a, n = self.pixels[name].copy(), self.colors[name]
        if n:
            dither = Image.Dither.FLOYDSTEINBERG if n > 64 else Image.Dither.NONE
            a[..., :3] = np.asarray(Image.fromarray(a[..., :3]).quantize(n, method=Image.Quantize.MEDIANCUT, dither=dither).convert("RGB"))
        return a

    def packed(self):
        """(texels, info) in the order of the numbers used by the meshes. A name without a picture gets size zero."""
        names = texture_names()
        if self._packed is None or len(self._packed[1]) != len(names):
            info, parts, offset = [], [], 0
            for n in names:
                if n not in self.pixels:
                    info.append((0, 0, 0))
                    continue
                a = self._reduced(n)
                info.append((offset, a.shape[1], a.shape[0]))
                parts.append(a.reshape(-1))
                offset += a.size
            self._packed = np.concatenate(parts) if parts else np.zeros(4, np.uint8), np.array(info, np.int32).reshape(-1, 3)
        return self._packed

    def sheet(self, size=96, cols=10):
        """All the textures in one picture, to look at."""
        names = list(self.pixels)
        out = Image.new("RGB", (cols * size, -(-len(names) // cols) * size), (255, 0, 255))
        for i, n in enumerate(names):
            t = Image.fromarray(self._reduced(n)).resize((size, size), Image.NEAREST)
            out.paste(t, (i % cols * size, i // cols * size), t)
        return out
