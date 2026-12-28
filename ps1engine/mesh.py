"""Meshes made by code: triangles with position, normal, texture coordinate and texture name.

The world is in meters, with z up. Characters face +x when their yaw is zero.
"""
import math

import numpy as np

_IDS = {}          # texture name -> number. Meshes only keep the number; TextureSet says which picture it is


def texture_id(name):
    return _IDS.setdefault(name, len(_IDS))


def texture_names():
    return list(_IDS)


def vec(*a):
    return np.array(a, float)


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot_axis(axis, a):
    """Rotation of a radians around any unit axis."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def basis(up, forward):
    """Rotation that takes z to 'up' and x as close as possible to 'forward'."""
    z = normalize(np.asarray(up, float))
    x = np.asarray(forward, float) - z * np.dot(forward, z)
    if np.linalg.norm(x) < 1e-4:
        x = np.cross(z, vec(.3, 1, .2))
    x = normalize(x)
    return np.stack([x, np.cross(z, x), z], 1)


class Mesh:
    """pos and nrm: (n, 3, 3). uv: (n, 3, 2). tex: (n,)."""
    __slots__ = ("pos", "nrm", "uv", "tex")

    def __init__(self, pos, nrm, uv, tex):
        self.pos, self.nrm, self.uv = np.asarray(pos, float), np.asarray(nrm, float), np.asarray(uv, float)
        self.tex = np.asarray(tex, np.int32)
        n = len(self.tex)
        if self.pos.shape != (n, 3, 3) or self.nrm.shape != (n, 3, 3) or self.uv.shape != (n, 3, 2):
            raise ValueError("mesh arrays do not match: %s %s %s %s" % (self.pos.shape, self.nrm.shape, self.uv.shape, self.tex.shape))

    def __len__(self):
        return len(self.tex)

    def __add__(self, other):
        return join([self, other])

    def at(self, rotation=None, position=(0, 0, 0), scale=1.):
        """A copy: scaled, then rotated, then moved."""
        r = np.eye(3) if rotation is None else np.asarray(rotation, float)
        return Mesh(self.pos @ r.T * scale + np.asarray(position, float), self.nrm @ r.T, self.uv, self.tex)

    def retexture(self, changes):
        """A copy with some textures replaced: {'face': 'face_blink'}."""
        t = self.tex.copy()
        for old, new in changes.items():
            t[self.tex == texture_id(old)] = texture_id(new)
        return Mesh(self.pos, self.nrm, self.uv, t)

    def select(self, mask):
        return Mesh(self.pos[mask], self.nrm[mask], self.uv[mask], self.tex[mask])


def join(meshes):
    meshes = list(meshes)
    if not meshes:
        return Mesh(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), [])
    return Mesh(*[np.concatenate([getattr(m, k) for m in meshes]) for k in ("pos", "nrm", "uv", "tex")])


def triangle(points, texture, normal, uv):
    return Mesh([points], np.tile(normalize(np.asarray(normal, float)), (1, 3, 1)), [uv], [texture_id(texture)])


def quad(points, texture, uv=((0, 0), (1, 0), (1, 1), (0, 1)), normal=None):
    p, uv = np.array(points, float), np.array(uv, float)
    n = normalize(np.cross(p[1] - p[0], p[3] - p[0])) if normal is None else np.array(normal, float)
    i = [[0, 1, 2], [0, 2, 3]]
    return Mesh(p[i], np.tile(n, (2, 3, 1)), uv[i], np.full(2, texture_id(texture)))


def grid(points, normals, uvs, texture):
    """Surface from a table of points (rows, columns, 3)."""
    p, n, u = np.asarray(points, float), np.asarray(normals, float), np.asarray(uvs, float)
    rows, cols = p.shape[:2]
    i, j = (x.ravel() for x in np.mgrid[:rows - 1, :cols - 1])
    r = np.stack([i, i + 1, i + 1, i, i + 1, i], 1).reshape(-1, 3)
    c = np.stack([j, j, j + 1, j, j + 1, j + 1], 1).reshape(-1, 3)
    return Mesh(p[r, c], n[r, c], u[r, c], np.full(len(r), texture_id(texture)))


def smooth_grid(points, uvs, texture, center_x=0.):
    """Like grid, with the normals worked out from the shape and pointing outwards."""
    p = np.array(points, float)
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    out = p - np.array((center_x, 0, p[..., 2].mean()))
    n *= np.where((n * out).sum(-1, keepdims=True) < 0, -1, 1)
    return grid(p, n, uvs, texture)


def loft(rings, texture, sides=8, cap=True, u_repeat=1, v_repeat=1, v_start=0):
    """Solid that goes through elliptical rings, from top to bottom: (z, radius_x, radius_y[, center_x, center_y])."""
    rings = [tuple(r) + (0,) * (5 - len(r)) for r in rings]
    m = len(rings)
    length = np.cumsum([0] + [math.dist(rings[i][:2], rings[i + 1][:2]) + 1e-3 for i in range(m - 1)])
    pos, nrm, uv = [], [], []
    for i, (z, rx, ry, cx, cy) in enumerate(rings):
        a, b = rings[max(i - 1, 0)], rings[min(i + 1, m - 1)]
        slope = ((b[1] + b[2]) - (a[1] + a[2])) / 2 / ((a[0] - b[0]) + 1e-6)
        p, q, u = [], [], []
        for j in range(sides + 1):
            f = j / sides * 2 * math.pi
            c, s = -math.cos(f), -math.sin(f)
            p.append((cx + c * rx, cy + s * ry, z))
            q.append(normalize(vec(c, s, min(3, max(-3, slope)))))
            u.append((j / sides * u_repeat, (v_start + length[i] / length[-1] * (1 - v_start)) * v_repeat))
        pos.append(p); nrm.append(q); uv.append(u)
    parts = [grid(pos, nrm, uv, texture)]
    if cap:
        for i, s in ((0, 1), (m - 1, -1)):
            for j in range(sides):
                parts.append(triangle([pos[i][j], pos[i][j + 1], (rings[i][3], rings[i][4], rings[i][0])], texture, (0, 0, s),
                                      [uv[i][j], uv[i][j + 1], ((j + .5) / sides * u_repeat, uv[i][j][1])]))
    return join(parts)


def box(low, high, texture, uv_scale=1., taper=(1, 1)):
    """Box between two corners. taper narrows the top."""
    (x0, y0, z0), (x1, y1, z1) = low, high
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    def f(x, y, z):
        return (cx + (x - cx) * (taper[0] if z == z1 else 1), cy + (y - cy) * (taper[1] if z == z1 else 1), z)
    center, parts = vec(cx, cy, (z0 + z1) / 2), []
    for a, b in ([(x0, y0), (x1, y0)], [(x1, y0), (x1, y1)], [(x1, y1), (x0, y1)], [(x0, y1), (x0, y0)]):
        w = math.dist(a, b)
        parts.append(quad([f(*a, z1), f(*b, z1), f(*b, z0), f(*a, z0)], texture, np.array(((0, 0), (w, 0), (w, z1 - z0), (0, z1 - z0))) * uv_scale))
    for z in (z0, z1):
        parts.append(quad([f(x0, y0, z), f(x1, y0, z), f(x1, y1, z), f(x0, y1, z)], texture, np.array(((0, 0), (x1 - x0, 0), (x1 - x0, y1 - y0), (0, y1 - y0))) * uv_scale))
    for m in parts:
        if np.dot(m.nrm[0, 0], m.pos.mean((0, 1)) - center) < 0:
            m.nrm *= -1
    return join(parts)
