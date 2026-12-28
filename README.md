# PS1 Engine

Animated scenes with the look of the first PlayStation, made only with code. You write a scene in Python; it gives you a 1080p video with sound. No GPU, no game assets, no paid service.

![A duel of two vikings, the complete example](docs/duel.gif)

- **The look**: vertices that snap to whole pixels, textures that warp, 15-bit color with the console's ordered dither, 16-color textures, light per corner, fog.
- **People ready to use**: skull, face with four expressions, hair, beard, hands and boots. They look where you tell them, reach with their arms, and their feet step by themselves.
- **Movement**: poses along time, a freeze at the moment of the hit, camera shake, sparks, dust, snow, weapon trails, broken pieces.
- **Sound by formula**: impacts, steps, wind, fire, drums, horn, strings. No samples to license.
- **Wide or standing**: 1920x1080, or 1080x1920 with `--vertical`.

## Install

Python 3.10 or newer.

```
git clone https://github.com/zerobertoq26/ps1-engine.git
cd ps1-engine
pip install -r requirements.txt
```

That already brings ffmpeg and a small C compiler (`ziglang`). If you have gcc or clang, those are used instead. The renderer is compiled by itself on the first run.

## Make your first scene

```
python -m ps1engine new my_scene
python -m ps1engine sheet my_scene
python -m ps1engine render my_scene
```

`new` copies the starter: a traveler who stops by a fire, 8 seconds, all in one commented file. Change it, look at the `sheet`, and render when it is right.

![The starter scene](docs/traveler.png)

| Command | What it does |
|---|---|
| `new <folder>` | copies the starter scene |
| `cast <folder>` | shows each character from every side, with the expressions |
| `sheet <folder> 1 4.8 11.1` | pictures at those seconds; without seconds, 12 moments |
| `render <folder> -o film.mp4` | the video, with sound |

Options: `--vertical`, `--columns 4` for the sheet, `--sharp` to render without the slight cable blur.

## The two examples

| Example | What it teaches |
|---|---|
| [`examples/traveler`](examples/traveler/scene.py) | the minimum: one person, one place, three shots |
| [`examples/viking_duel`](examples/viking_duel) | everything: two fighters, 14 shots, hits, a shield that breaks, music. 30 seconds |

![The characters of the duel](docs/cast.png)

## How a scene is made

```python
from ps1engine import Camera, Frame, PointLight, Scene, box

class Hello(Scene):
    duration = 4

    def setup(self):
        self.textures.put("brick", self.textures.solid(32, 32, (150, 70, 50)))
        self.cube = box((-.5, -.5, 0), (.5, .5, 1), "brick")

    def draw(self, t):
        f = Frame(Camera(eye=(2 - t, -4, 1.6), target=(0, 0, .5)), self.look, [PointLight((1, -3, 3), strength=6)])
        f.add(self.cube)
        return f
```

More in [docs/guide.md](docs/guide.md). Why it looks the way it does: [docs/the-look.md](docs/the-look.md).

## What it is not

It is not an emulator and not a game engine: it makes video, not something you play. It uses a depth buffer and one shadow map, which the console did not have. Sounds are synthesized, so there are no voices.

## Tests

```
python tests/run.py
```

Tested on Windows with Python 3.12. It should run on Linux and macOS, but nobody has checked yet: reports are welcome.

## Authors

- [zerobertoq26](https://github.com/zerobertoq26)
- [Vinicius-4747](https://github.com/Vinicius-4747)

## License

[MIT](LICENSE). PlayStation is a trademark of Sony Interactive Entertainment; this project has no connection with Sony.
