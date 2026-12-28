# Guide

The world is in meters, z is up, and a character with yaw 0 looks to +x.

## The life of a scene

A scene is one class made from `Scene`.

| Method | When | For what |
|---|---|---|
| `setup()` | once | textures, characters, place |
| `step(t, dt)` | 30 times per second, always in order | move everything |
| `draw(t)` | 15 times per second, after the step | return a `Frame` |
| `sound(mixer)` | at the end | add sounds; `self.events` has what you noted with `self.log(t, "step")` |

Also there: `duration`, `seed`, `fade` (in and out), `self.look`, `self.textures`, `self.rng`, `self.vertical`. Use `self.rng` instead of `random`, and the same scene always gives the same video. Put characters in `self.characters` and fixed meshes in `self.scenery`, so that `cast` finds them.

Drawing runs in several threads. A `Frame` keeps references to your meshes, so make a new mesh instead of changing one that was already added.

## Textures

`self.textures.put(name, picture, alpha=None, colors=16)`. The picture is an array from 0 to 255 or a PIL image. Ready patterns: `solid`, `cloth`, `hair`, `fur`, `planks`, `chainmail`, `noise`. `fringe()` gives the transparency that cuts hair and fur in points.

Keep them at 128x128 or less. A texture called `sky` is wrapped around the horizon. These always exist: `white`, `glow`, `puff`, `flake`, `fire0` to `fire3`.

## Meshes

`box`, `loft` (a solid through ellipses, from top to bottom: arms, trunks, stones), `quad`, `triangle`, `grid`, `smooth_grid`. Move with `mesh.at(rotation, position, scale)`, put together with `join([...])`.

## People

```python
body.draw_faces(textures, "face", skin=(182, 126, 94), eye=(104, 78, 52), hair=(72, 50, 34))
head = join([body.bare_head("face"), body.short_hair("hair", "tips")])
someone = Character(simple_person("face", head), "face", item=staff)
```

`simple_person` dresses in tunic, belt, trousers and boots, and needs the textures `cloth`, `trousers`, `skin`, `hand`, `leather`, `dark` and `gold`. It returns a dictionary: change any part, or add `collar`. See `warriors.py` in the duel for armor, cape and weapons.

In every step:

```python
someone.look_at = (3, 0)
someone.expression = "shout"                 # "", blink, shout, pain
self.mesh = someone.place(TRACK.at(t), dt)
```

Then `someone.joints` says where hands, head and the tip of the weapon are, and `someone.steps` which feet touched the floor.

## Poses and time

`pose(height=.8, lean=.3, ...)` starts from standing still; the list of fields is at the top of `character.py`. A `Track` goes from one to the next:

```python
Track(POSES, [(0, "linear", "walk", dict(position=(-4, 0))), (4, "linear", "walk", dict(position=(0, 0)))])
```

| Ease | Use |
|---|---|
| `smooth` | ordinary moves |
| `in` | the blow: slow start, full speed at the end |
| `out` | the reaction: leaves at once and settles |
| `linear` | walking |

What makes a hit feel heavy: a long preparation, the blow in 2 to 4 drawings, the last pose held. Pass the time through `hit_stop`, shake with `camera_shake` and put a `Particles.burst` at the exact point of contact.

## Light and mood

`Look` has sun, ambient light, fog, exposure and the strength of each PS1 effect. `affine=0`, `snap=0` and `dither=0` turn them off one by one. The faces need a `PointLight` near the camera, with `softness=3, falloff=.75`; without it they get lost in the dark.

Shadows exist only inside `shadow_size` around `shadow_center`. Smaller area, sharper shadows.

## Before you render

1. `cast`: do the characters hold up from every side?
2. `sheet` at the second of each hit: can you see the contact?
3. Listen to the final video with headphones.
