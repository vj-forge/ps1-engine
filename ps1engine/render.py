"""Light, camera and the list of things to draw in one frame."""
import math
from dataclasses import dataclass, field

import numpy as np

from .mesh import grid, normalize, quad, texture_names, vec
from .native import library

SOLID, ADD, BLEND, SKY = 0, 1, 2, 3          # how a triangle is painted
PORTRAIT_ZOOM = 1.7                          # a standing picture opens the lens, so the people at the sides still fit


@dataclass
class PointLight:
    position: tuple
    color: tuple = (1, .5, .18)
    strength: float = 1.
    softness: float = .35                    # bigger = no burnt spot near the lamp
    falloff: float = 1.                      # 1 = physical; .75 reaches further, good for the light on the faces


@dataclass
class Look:
    """Everything that decides the mood of the picture. The default is a cold late afternoon with low sun."""
    sun_direction: tuple = (.36, .86, .40)   # points to the sun
    sun_color: tuple = (1.55, 1.12, .70)
    ambient_low: tuple = (.30, .255, .225)   # light on faces turned down
    ambient_high: tuple = (.44, .40, .38)    # and turned up
    fog_color: tuple = (.47, .375, .27)
    fog_density: float = 1 / 46.
    exposure: float = 1.12
    vignette: float = .32
    affine: float = .85                      # 0 = correct perspective, 1 = the full PS1 texture warp
    dither: float = 1.
    snap: float = 1.                         # vertices to whole pixels; 0 turns the tremble off
    shadow_center: tuple = (0, 0, 0)
    shadow_size: tuple = (11, 9, 30)         # half width, half height and depth of the area with shadow, in meters
    sky: str = "sky"
    sky_brightness: float = 1.05


@dataclass
class Camera:
    eye: tuple
    target: tuple
    fov: float = 46.                         # vertical, in degrees
    roll: float = 0.
    right: np.ndarray = field(init=False, repr=False)
    up: np.ndarray = field(init=False, repr=False)
    forward: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.eye, self.target = np.asarray(self.eye, float), np.asarray(self.target, float)
        self.forward = normalize(self.target - self.eye)
        s = np.cross(self.forward, (0, 0, 1))
        s = normalize(s) if np.linalg.norm(s) > 1e-4 else vec(1, 0, 0)            # looking straight up or down
        u, c, q = np.cross(s, self.forward), math.cos(self.roll), math.sin(self.roll)
        self.right, self.up = s * c + u * q, u * c - s * q

    def matrix(self, width, height):
        fov = self.fov
        if height > width:
            fov = 2 * math.degrees(math.atan(math.tan(math.radians(fov) / 2) * PORTRAIT_ZOOM))
        v = np.eye(4)
        v[0, :3], v[1, :3], v[2, :3] = self.right, self.up, self.forward
        v[:3, 3] = -v[:3, :3] @ self.eye
        g = 1 / math.tan(math.radians(fov) / 2)
        return (np.array([[g * height / width, 0, 0, 0], [0, g, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]) @ v).astype(np.float32)


class Frame:
    """One picture. Add things in any order, then call render(). It holds copies, so another thread can draw it."""

    def __init__(self, camera, look=None, lights=(), exposure=1.):
        self.camera, self.look, self.lights, self.exposure = camera, look or Look(), list(lights), exposure
        self._parts, self._sprites = [], []

    # ------------------------------------------------------------ what to draw
    def add(self, mesh, grounded=False):
        """Solid mesh, lit and with shadow. grounded darkens it near the floor, which seats characters on the ground."""
        self._parts.append((mesh, None, None, SOLID, grounded))

    def add_raw(self, mesh, base, sun=0., mode=ADD):
        """Mesh with the light of each corner given by you: arrays (n, 3, 3) or a value for all.
        In BLEND, 'sun' is the opacity."""
        shape = mesh.pos.shape
        self._parts.append((mesh, np.broadcast_to(base, shape), np.broadcast_to(sun, shape), mode, False))

    def sprite(self, position, size, texture, mode=ADD, color=(1, 1, 1), alpha=1., height=None):
        """Flat picture that faces the camera. With height it stays upright, as trees and flames do."""
        self._sprites.append((np.asarray(position, float), size, texture, mode, np.asarray(color, float), alpha, height))

    def blob_shadow(self, x, y, radius=.62, z=.025, darkness=.55):
        """The soft round stain under a character."""
        r, s = radius, radius * .8
        self.add_raw(quad([(x - r, y - s, z), (x + r, y - s, z), (x + r, y + s, z), (x - r, y + s, z)], "puff"), .05, darkness, BLEND)

    # ------------------------------------------------------------ light per corner, as on the console
    def _light(self, mesh, grounded):
        k, n = self.look, mesh.nrm
        up = n[..., 2:3] * .5 + .5
        base = np.array(k.ambient_low) * (1 - up) + np.array(k.ambient_high) * up
        for p in self.lights:
            d = np.array(p.position, float) - mesh.pos
            r2 = (d * d).sum(-1, keepdims=True) + p.softness
            base = base + np.array(p.color) * p.strength * np.clip((n * d).sum(-1, keepdims=True) / np.sqrt(r2), 0, 1) / r2 ** p.falloff
        sun = np.array(k.sun_color) * np.clip(n @ normalize(np.array(k.sun_direction, float)), 0, 1)[..., None]
        if grounded:
            shade = np.clip(.55 + mesh.pos[..., 2:3] * .42, .5, 1.06)
            base, sun = base * shade, sun * shade
        return base, sun

    def _sky(self):
        e, n = self.camera.eye, 24
        a = np.linspace(0, 2 * math.pi, n + 1)
        x, y, z = e[0] + 60 * np.cos(a), e[1] + 60 * np.sin(a), e[2] * .6
        ring = lambda h: np.stack([x, y, np.full(n + 1, z + h)], 1)
        coord = lambda v: np.stack([np.arange(n + 1) / n, np.full(n + 1, v)], 1)
        top = np.tile((e[0], e[1], z + 75), (n + 1, 1))
        rows = lambda p, u: grid(np.array(p), np.zeros((2, n + 1, 3)), np.array(u), self.look.sky)
        return [rows([ring(34), ring(-6.2)], [coord(.005), coord(.99)]), rows([top, ring(34)], [coord(.03), coord(.005)])]

    def render(self, textures, width=384, height=216):
        """The finished picture: array (height, width, 3) of 8 bits."""
        k, cam, parts = self.look, self.camera, []
        if k.sky and k.sky in textures.pixels:
            parts += [(m, np.full(m.pos.shape, k.sky_brightness), np.zeros(m.pos.shape), SKY) for m in self._sky()]
        for mesh, base, sun, mode, grounded in self._parts:
            if len(mesh):
                parts.append((mesh, *(self._light(mesh, grounded) if base is None else (base, sun)), mode))
        for p, size, tex, mode, color, alpha, h in self._sprites:
            s, u = cam.right * size, (cam.up * size if h is None else vec(0, 0, h))
            parts.append((quad([p - s + u, p + s + u, p + s - u, p - s - u], tex), np.broadcast_to(color, (2, 3, 3)), np.full((2, 3, 3), alpha), mode))
        out = np.zeros((height, width, 3), np.uint8)
        if not parts:
            parts = [(quad([(0, 0, 0)] * 4, "white"), np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), SOLID)]

        floats = lambda x: np.ascontiguousarray(np.concatenate(x), np.float32)
        pos, base, sun = floats([p[0].pos for p in parts]), floats([p[1] for p in parts]), floats([p[2] for p in parts])
        uv, tex = floats([p[0].uv for p in parts]), np.ascontiguousarray(np.concatenate([p[0].tex for p in parts]), np.int32)
        mode = np.concatenate([np.full(len(p[0]), p[3], np.int32) for p in parts])
        texels, info = textures.packed()
        used = np.unique(tex)
        missing = [texture_names()[i] for i in used if i >= len(info) or info[i][1] == 0]
        if missing:
            raise KeyError("textures without a picture: " + ", ".join(missing))
        if not (np.isfinite(pos).all() and np.isfinite(uv).all()):
            raise ValueError("a mesh has a position or texture coordinate that is not a number")

        sun_dir = normalize(np.array(k.sun_direction, float))
        side = np.cross(sun_dir, (0, 0, 1))
        side = normalize(side) if np.linalg.norm(side) > 1e-4 else vec(1, 0, 0)
        shadow = np.eye(4)
        shadow[0, :3], shadow[1, :3], shadow[2, :3] = side / k.shadow_size[0], np.cross(side, -sun_dir) / k.shadow_size[1], -sun_dir / k.shadow_size[2]
        shadow[:3, 3] = -shadow[:3, :3] @ np.array(k.shadow_center, float)
        shadow = shadow.astype(np.float32)
        view = cam.matrix(width, height)
        cfg = np.array([*k.fog_color, k.fog_density, k.exposure * self.exposure, k.vignette, k.affine, k.dither], np.float32)
        ptr = lambda a: a.ctypes.data
        if library().ps1_render(width, height, len(tex), ptr(pos), ptr(uv), ptr(base), ptr(sun), ptr(tex), ptr(mode), ptr(view), ptr(shadow),
                                ptr(texels), ptr(info), ptr(cfg), k.snap, ptr(out)):
            raise MemoryError("the renderer could not get memory")
        return out
