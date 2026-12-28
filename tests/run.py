"""Checks the engine. python tests/run.py          about one minute; needs no internet."""
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ps1engine import ADD, BLEND, Camera, Character, Frame, Look, Mesh, Mixer, TextureSet, Track, box, hit_stop, load, play, pose, quad, vec  # noqa: E402
from ps1engine.video import ffmpeg, render  # noqa: E402

PLAIN = dict(sky="", fog_density=0, vignette=0, exposure=1, dither=0)
TOP_VIEW = Camera((0, -4, 0), (0, 0, 0), 40)


def expect(error, action):
    try:
        action()
    except error as e:
        return str(e)
    raise AssertionError("it should have failed with " + error.__name__)


def test_transparent_shapes_have_no_seam():
    """The two halves of a square share an edge; its pixels must be painted once, not twice and not zero times."""
    for corners in ([(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)], [(-1, 0, .8), (.7, 0, 1), (1, 0, -.6), (-.9, 0, -1)]):
        for mode in (ADD, BLEND):
            f = Frame(TOP_VIEW, Look(**PLAIN, fog_color=(0, 0, 0)))
            f.add_raw(quad(corners, "white"), .3, .5, mode)
            colors = np.unique(f.render(TextureSet()).reshape(-1, 3), axis=0)
            assert len(colors) == 2, colors


def test_nearer_things_cover():
    f = Frame(TOP_VIEW, Look(**PLAIN))
    t = TextureSet()
    t.put("red", np.full((4, 4, 3), (255., 0, 0)))
    t.put("blue", np.full((4, 4, 3), (0, 0, 255.)))
    f.add(box((-.5, -.5, -.5), (.5, .5, .5), "red"))
    f.add(box((-2, 1, -2), (2, 1.2, 2), "blue"))
    p = f.render(t)
    assert p[108, 192, 0] > p[108, 192, 2] and p[108, 90, 2] > p[108, 90, 0]


def test_color_has_15_bits_and_vertices_snap():
    f = Frame(TOP_VIEW, Look(**{**PLAIN, "dither": 1}))
    f.add(box((-1, -1, -1), (1, 1, 1), "white"))
    p = f.render(TextureSet())
    assert set(np.unique(p)) <= {(v << 3) | (v >> 2) for v in range(32)}
    a, b = (Frame(Camera((x, -4, 0), (x, 0, 0), 40), Look(**PLAIN)) for x in (0, .0005))          # less than one pixel
    for f in (a, b):
        f.add_raw(quad([(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)], "white"), .5)
    assert (a.render(TextureSet()) == b.render(TextureSet())).all()


def test_things_behind_or_across_the_camera():
    f = Frame(Camera((0, 0, 1), (0, 5, 1)), Look(**PLAIN))
    f.add(box((-50, -50, -.1), (50, 50, 0), "white"))
    p = f.render(TextureSet())
    assert p[200].min() > 0
    empty = Frame(TOP_VIEW, Look(**PLAIN)).render(TextureSet())
    assert empty.shape == (216, 384, 3)


def test_mistakes_get_a_clear_message():
    f = Frame(TOP_VIEW, Look(**PLAIN))
    f.add(quad([(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)], "never_made"))
    assert "never_made" in expect(KeyError, lambda: f.render(TextureSet()))
    g = Frame(TOP_VIEW, Look(**PLAIN))
    g.add(quad([(np.nan, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)], "white"))
    expect(ValueError, lambda: g.render(TextureSet()))
    expect(ValueError, lambda: pose(hieght=1))
    expect(ValueError, lambda: Character({}, "face"))
    expect(ValueError, lambda: Mesh(np.zeros((2, 3, 3)), np.zeros((1, 3, 3)), np.zeros((2, 3, 2)), [0, 0]))
    expect(ValueError, lambda: Track({"a": pose()}, [(1, "smooth", "a", {}), (0, "smooth", "a", {})]))
    expect(FileNotFoundError, lambda: load(ROOT / "nowhere"))


def test_textures_repeat_without_a_joint():
    t = TextureSet(4)
    for w, h, cells in ((128, 128, 5), (64, 64, 8), (64, 128, 6)):
        n = t.noise(w, h, cells, 3)
        for a in (n, n.T):
            inside = np.abs(np.diff(a, axis=0)).mean(1).max()
            assert np.abs(a[0] - a[-1]).mean() <= inside * 1.2
    t.put("x", t.solid(32, 32, (120, 90, 60)))
    Mesh([[[0, 0, 0]] * 3], [[[0, 0, 1]] * 3], [[[0, 0]] * 3], quad([(0, 0, 0)] * 4, "x").tex[:1])
    texels, info = t.packed()
    assert len(np.unique(t._reduced("x")[..., :3].reshape(-1, 3), axis=0)) <= 16


def test_movement():
    k = Track({"a": pose(), "b": pose(height=.5, aim_at="x")}, [(0, "linear", "a", dict(position=(1, 0))), (2, "linear", "b", {})])
    assert abs(k.at(1)["height"] - .715) < 1e-9 and tuple(k.at(2)["position"]) == (1, 0) and k.at(9)["height"] == .5 and k.at(-1)["height"] == .93
    times = [hit_stop(x / 100, [(1, .05)]) for x in range(300)]
    assert all(b >= a - 1e-9 for a, b in zip(times, times[1:])) and times[110] < 1.01 and abs(times[250] - 2.5) < 1e-9


def test_sound():
    m = Mixer(2)
    for s in (m.thud(), m.clang(), m.whoosh(), m.crack(), m.step(), m.drum(), m.horn(110, 1), m.pluck(220), m.wind(), m.drone()):
        assert np.isfinite(s).all() and np.abs(s).max() > 0
        m.add(s, 1.5)
    m.add(m.drum(), 5)                       # after the end: ignored
    m.add(m.drum(), -.1)
    x = m.master()
    assert x.shape == (88200, 2) and .85 < np.abs(x).max() <= .9 and np.isfinite(x).all()
    assert not Mixer(1).master().any()


def test_same_scene_same_pictures():
    """Whatever the number of threads, and with or without skipping the drawing of other moments."""
    pick = [1.2, 5.6]
    a, b = ([p for _, p in play(load(ROOT / "examples/traveler"), only=pick, workers=w)] for w in (1, 6))
    assert len(a) == 2 and all((x == y).all() for x, y in zip(a, b))


def _duel(vertical):
    scene = load(ROOT / "examples/viking_duel", vertical)
    pictures = [p for _, p in play(scene, only=[2, 11.2, 16.2, 21.4, 25])]
    assert len(pictures) == 5 and all(p.shape == ((384, 216, 3) if vertical else (216, 384, 3)) and 25 < p.mean() < 200 and p.std() > 20 for p in pictures)


def test_duel_wide():
    _duel(False)


def test_duel_vertical():
    _duel(True)


def test_commands_and_video():
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(tmp) / "my scene"
        run = lambda *a: subprocess.run([sys.executable, "-m", "ps1engine", *map(str, a)], cwd=ROOT, capture_output=True, text=True)
        assert run("new", new).returncode == 0 and run("new", new).returncode != 0
        with ThreadPoolExecutor() as pool:
            jobs = [pool.submit(run, "cast", new), pool.submit(run, "sheet", new, 1, 5), pool.submit(run, "render", new, "--vertical", "-o", Path(tmp) / "v.mp4")]
        for j in jobs:
            assert j.result().returncode == 0, j.result().stderr
        assert (new / "cast.png").is_file() and (new / "sheet.png").is_file()
        _check_video(Path(tmp) / "v.mp4", "1080x1920", 8)
        s = load(new)
        s.duration, s.sound = .4, lambda mixer: None                      # a scene without sound is still a video
        render(s, Path(tmp) / "short.mp4")
        assert "Audio:" not in _info(Path(tmp) / "short.mp4")


def _info(path):
    return subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr


def _check_video(path, size, seconds):
    info = _info(path)
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info).groups()
    assert size in info and "30 fps" in info and abs(int(h) * 3600 + int(m) * 60 + float(s) - seconds) < .1, info
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"], capture_output=True, text=True, errors="replace").stderr
    level = json.loads(r[r.rindex("{"):r.rindex("}") + 1])
    assert -17 < float(level["input_i"]) < -12 and float(level["input_tp"]) < -.3, level


def main():
    wanted = sys.argv[1:]
    tests = [(k[5:], v) for k, v in globals().items() if k.startswith("test_") and (not wanted or any(w in k for w in wanted))]
    if len(tests) == 1:
        tests[0][1]()
        print("ok")
        return

    def one(name):                        # each in its own process, so that they can run together
        t = time.time()
        r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, errors="replace")
        return name, r.returncode, time.time() - t, r.stderr
    from ps1engine.native import build
    build()
    failed = 0
    with ThreadPoolExecutor(3) as pool:
        for name, code, seconds, err in pool.map(one, [n for n, _ in tests]):
            print("%s  %-45s %5.1f s" % ("FAIL" if code else "ok  ", name.replace("_", " "), seconds), flush=True)
            if code:
                failed += 1
                print(err)
    sys.exit("%d of %d failed" % (failed, len(tests)) if failed else None)


if __name__ == "__main__":
    main()
