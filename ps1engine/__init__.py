"""PS1 Engine: animated scenes with the look of the first PlayStation, made only with code."""
from . import body
from .character import Character, pose, simple_person
from .mesh import Mesh, basis, box, grid, join, loft, normalize, quad, rot_axis, rot_x, rot_y, rot_z, smooth_grid, texture_id, triangle, vec
from .motion import Debris, Particles, Snow, Track, Trail, camera_shake, current_shot, hit_stop
from .render import ADD, BLEND, SKY, SOLID, Camera, Frame, Look, PointLight
from .scene import Scene, load, play
from .sound import Mixer
from .textures import TextureSet

__version__ = "1.0.0"
