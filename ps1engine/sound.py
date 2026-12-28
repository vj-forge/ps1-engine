"""Sound made by formula: no samples, nothing to license."""
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

RATE = 44100


class Mixer:
    """Instruments give an array; add() places it in time. master() mixes everything with one room echo.

        m = Mixer(10); m.add(m.drum(), 2.5, gain=.6); m.save('sound.wav')"""

    def __init__(self, duration, seed=5):
        self.duration, self.n, self.rng = duration, int(duration * RATE), np.random.default_rng(seed)
        self.dry, self.wet = np.zeros((self.n, 2)), np.zeros((self.n, 2))

    def add(self, sound, at, gain=1., pan=0., wet=.25):
        """at: second. pan: -1 left, 1 right. wet: how much goes to the echo."""
        i = int(at * RATE)
        if i < 0:
            sound, i = sound[-i:], 0
        if i >= self.n or not len(sound):
            return
        sound = sound[:self.n - i]
        s = sound[:, None] * gain * np.array([1 - max(pan, 0), 1 + min(pan, 0)])
        self.dry[i:i + len(s)] += s
        self.wet[i:i + len(s)] += s * wet

    # ------------------------------------------------------------ tools
    @staticmethod
    def time(d):
        return np.arange(int(d * RATE)) / RATE

    def noise(self, d):
        return self.rng.normal(size=int(d * RATE))

    @staticmethod
    def band(x, low, high):
        return sosfilt(butter(2, [low, high], "band", fs=RATE, output="sos"), x)

    @staticmethod
    def low(x, f):
        return sosfilt(butter(2, f, fs=RATE, output="sos"), x)

    def edges(self, x, start=1.2, end=1.3):
        """Fades the two ends of a long sound."""
        t = np.arange(len(x)) / RATE
        return x * np.clip(t / max(start, 1e-3), 0, 1) * np.clip((len(x) / RATE - t) / max(end, 1e-3), 0, 1)

    # ------------------------------------------------------------ impacts
    def thud(self, f=95, d=.35):
        t = self.time(d)
        return np.sin(2 * np.pi * (f * t + f * .5 * (1 - np.exp(-t * 30)) / 30 * 2)) * np.exp(-t * 13) + self.low(self.noise(d), 1800) * np.exp(-t * 45) * 1.3

    def clang(self, f=620, d=1.2):
        t = self.time(d)
        partials = [(1, .5, 5), (1.52, .5, 6), (2.31, .6, 7), (3.17, .5, 9), (4.43, .4, 12), (6.1, .3, 18), (8.3, .2, 25)]
        return sum(a * np.sin(2 * np.pi * f * m * t + k) * np.exp(-t * q) for k, (m, a, q) in enumerate(partials)) * .5 + self.band(self.noise(d), 2500, 9000) * np.exp(-t * 60)

    def whoosh(self, d=.3):
        t = self.time(d)
        return (self.band(self.noise(d), 350, 1100) * (1 - t / d) + self.band(self.noise(d), 900, 2600) * (t / d)) * np.sin(np.pi * (t / d) ** 1.6) ** 2 * 2

    def crack(self):
        return self.band(self.noise(.12), 500, 4200) * np.exp(-self.time(.12) * 50) * 3

    def step(self):
        t = self.time(.16)
        return self.band(self.noise(.16), 250, 2600) * np.exp(-t * 28) * (.6 + .4 * (self.rng.random(len(t)) > .5)) + np.sin(2 * np.pi * 70 * t) * np.exp(-t * 35) * .8

    def drum(self, f=62, d=.9):
        t = self.time(d)
        return np.sin(2 * np.pi * (f * t + f * .8 * (1 - np.exp(-t * 22)) / 22)) * np.exp(-t * 5) + self.low(self.noise(d), 700) * np.exp(-t * 35) * .9

    # ------------------------------------------------------------ music and air
    def horn(self, f, d):
        t = self.time(d)
        phase = 2 * np.pi * np.cumsum(f * (1 - .05 * np.exp(-t * 6)) * (1 + .003 * np.sin(2 * np.pi * 4.5 * t))) / RATE
        return self.low(sum(np.sin(phase * k) / k ** 1.1 for k in range(1, 12)), 1100) * np.clip(t / .35, 0, 1) * np.clip((d - t) / .6, 0, 1)

    def pluck(self, f, d=2.6):
        """A string: lyre, harp, lute."""
        n = int(RATE / f)
        out = np.zeros(int(d * RATE))
        out[:n] = self.low(self.rng.uniform(-1, 1, n), 5000)
        for i in range(n, len(out), n):
            p = out[i - n:i]
            q = .5 * (p + np.roll(p, 1)) * .994
            k = min(n, len(out) - i)
            out[i:i + k] = q[:k]
        return out

    def drone(self, notes=((36.7, 1), (36.9, .8), (73.4, .6), (73.9, .5), (110, .25), (87.3, .15))):
        """Low chord for the whole scene. notes: (hertz, volume)."""
        t = np.arange(self.n) / RATE
        return sum(np.sin(2 * np.pi * f * t + k) * a for k, (f, a) in enumerate(notes))

    def wind(self):
        t = np.arange(self.n) / RATE
        r = lambda: self.rng.normal(size=self.n)
        return self.low(r(), 420) * (.6 + .4 * np.sin(t * .7) + .25 * np.sin(t * 1.9)) * .9 + self.band(r(), 500, 900) * (.5 + .5 * np.sin(t * .53 + 1)) ** 2 * .35

    def fire(self, gain=1., pan=0.):
        """Crackle through the whole scene."""
        for t in np.cumsum(self.rng.exponential(.11, int(self.duration * 9))):
            if t < self.duration - 1:
                self.add(self.crack(), t, (.018 + .03 * self.rng.random()) * gain, pan, .1)

    def beat(self, start, end, bpm, pattern, gain=.5):
        """War drums. pattern: X strong, x weak, . silence, in half beats."""
        half = 60 / bpm / 2
        for i in range(int(np.ceil((end - .02 - start) / half))):
            p = pattern[i % len(pattern)]
            if p == "X":
                self.add(self.drum(55), start + i * half, gain, 0, .45)
            elif p == "x":
                self.add(self.drum(95, .4), start + i * half, gain * .5, .2, .35)

    # ------------------------------------------------------------ the end
    def master(self, fade_out=.8):
        n = int(1.8 * RATE)
        room = self.rng.normal(size=(n, 2)) * np.exp(-np.arange(n) / RATE * 3.6)[:, None]
        room = np.stack([self.low(room[:, k], 3800) for k in (0, 1)], 1)
        room /= np.sqrt((room ** 2).sum(0))
        x = self.dry + np.stack([fftconvolve(self.wet[:, k], room[:, k])[:self.n] for k in (0, 1)], 1) * .9
        x = np.tanh(np.stack([self.low(x[:, k], 10500) for k in (0, 1)], 1) * 1.5)
        x *= np.clip((self.duration - np.arange(self.n) / RATE) / max(fade_out, 1e-3), 0, 1)[:, None]
        peak = np.abs(x).max()
        return x / peak * .89 if peak > 1e-9 else x

    def save(self, path):
        with wave.open(str(path), "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(RATE)
            f.writeframes((self.master() * 32767).astype("<i2").tobytes())
