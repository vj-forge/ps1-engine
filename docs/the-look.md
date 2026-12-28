# The look, and where it comes from

What the console did, and what this engine does about it.

| On the console | Here |
|---|---|
| The geometry unit gave whole pixels, so vertices tremble when things move | Corners are rounded to the pixel (`Look.snap`) |
| Textures were stretched without perspective, so they bend on large surfaces | 85% of that effect (`Look.affine`): the full one makes floors hard to read |
| Color of 15 bits, with a fixed 4x4 pattern to hide the steps | The same 4x4 pattern (`Look.dither`) |
| Little video memory: small textures with palettes of 16 or 256 colors | 16 colors by default; more only for faces and sky |
| Light calculated at the corners and spread over the triangle | The same |
| Distance hidden by fog or darkness | Fog (`Look.fog_density`) |
| Sounds in 4-bit ADPCM, up to 44.1 kHz and usually less | The mix goes through 4-bit ADPCM at 22 kHz |
| Television through a cable, which smears the picture sideways | A slight sideways blur in the video; `--sharp` removes it |

Liberties taken, because the target is a video and not a console: a depth buffer instead of sorting the triangles, one shadow map, and more triangles than the console could draw.

The picture is drawn at 384x216 (216x384 standing) and enlarged 5 times without smoothing. It moves at 15 drawings per second, inside a 30 fps file.

## To read more

- Pikuma, [How PlayStation graphics worked](https://pikuma.com/blog/how-to-make-ps1-graphics)
- psx-spx, [documentation of the graphics unit](https://psx-spx.consoledev.net/graphicsprocessingunitgpu/), with the dither pattern
