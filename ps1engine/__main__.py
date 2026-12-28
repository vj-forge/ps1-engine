"""Commands:

  python -m ps1engine new    my_scene                        copy the starter scene to a new folder
  python -m ps1engine cast   my_scene                        the characters from every side
  python -m ps1engine sheet  my_scene 1 4.8 11.1             pictures at those seconds, to check before rendering
  python -m ps1engine render my_scene -o film.mp4            the video, with sound

Add --vertical for a 1080x1920 picture.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .scene import cast_pictures, load, play
from .video import render

STARTER = Path(__file__).resolve().parents[1] / "examples" / "traveler"


def make_sheet(scene, seconds, columns, zoom=2):
    pictures = [p for _, p in play(scene, only=seconds)]
    h, w = pictures[0].shape[:2]
    out = np.zeros((-(-len(pictures) // columns) * h, min(columns, len(pictures)) * w, 3), np.uint8)
    for i, p in enumerate(pictures):
        y, x = i // columns * h, i % columns * w
        out[y:y + h, x:x + w] = p
    return Image.fromarray(out).resize((out.shape[1] * zoom, out.shape[0] * zoom), Image.NEAREST)


def main():
    a = argparse.ArgumentParser(prog="python -m ps1engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["new", "cast", "sheet", "render"])
    a.add_argument("scene", type=Path, help="folder with scene.py, or the file itself")
    a.add_argument("seconds", nargs="*", type=float, help="for sheet; without them, 12 moments spread over the scene")
    a.add_argument("-o", "--output", type=Path)
    a.add_argument("--vertical", action="store_true")
    a.add_argument("--columns", type=int, default=3)
    a.add_argument("--sharp", action="store_true", help="render without the slight blur of the video cable")
    o = a.parse_intermixed_args()          # the seconds may come before or after the options
    if o.command == "new":
        if o.scene.exists():
            sys.exit("%s already exists" % o.scene)
        shutil.copytree(STARTER, o.scene, ignore=shutil.ignore_patterns("__pycache__", "*.mp4", "*.png"))
        print("Ready:", o.scene / "scene.py")
        return
    try:
        scene = load(o.scene, o.vertical)
        folder = o.scene if o.scene.is_dir() else o.scene.parent
        out = o.output or folder / {"cast": "cast.png", "sheet": "sheet.png", "render": "video.mp4"}[o.command]
        out.parent.mkdir(parents=True, exist_ok=True)
        if o.command == "cast":
            Image.fromarray(cast_pictures(scene)).save(out)
        elif o.command == "sheet":
            make_sheet(scene, o.seconds or list(np.linspace(0, scene.duration, 13)[:-1]), max(1, o.columns)).save(out)
        else:
            def progress(done, total):
                if done % 15 == 0 or done == total:
                    print("\r%3d%%" % (100 * done // total), end="", flush=True)
            render(scene, out, soften=not o.sharp, progress=progress)
            print()
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(str(e))
    print("Ready:", out)


if __name__ == "__main__":
    main()
