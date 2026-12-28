"""A jointed person: poses, feet that step by themselves, arms and legs that reach a point."""
import math

import numpy as np

from . import body
from .mesh import Mesh, basis, grid, join, loft, normalize, rot_x, rot_y, rot_z, vec

# Every field a pose can have. Hands are measured from the shoulders, feet from the point on the floor below the hips.
STAND = dict(
    height=.93, lean=.03, twist=0., side=0.,                                  # hips from the floor; body forward, turned, to the side
    head_turn=0., head_pitch=0.,
    right_hand=(.08, -.33, -.50), item_direction=(.75, -.15, -.55), item_forward=(1, 0, -.4),
    left_hand=(.12, .33, -.44), left_direction=(.45, .9, 0),                  # left_direction: where the shield (or the back of the hand) looks
    left_foot=(.08, .14), right_foot=(-.08, -.14), foot_pitch=(0, 0), kick=0.,    # kick: height of the right foot off the floor
    aim=0.,                                                                   # 0 to 1: how much the item points to the target
    position=(0., 0.), yaw=0., aim_at="")

THIGH, SHIN, UPPER_ARM, FOREARM = .44, .43, .29, .27


def pose(**changes):
    unknown = set(changes) - set(STAND)
    if unknown:
        raise ValueError("a pose has no field: " + ", ".join(sorted(unknown)))
    return {**STAND, **changes}


def reach(a, b, l1, l2, pole):
    """Two bones from a to b. Gives (middle joint, end). pole: the side to which the joint bends."""
    d = b - a
    dist, longest = np.linalg.norm(d), (l1 + l2) * .995
    direction = normalize(d)
    dist = max(min(dist, longest), abs(l1 - l2) + .02)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(l1 * l1 - x * x, 0))
    p = pole - direction * np.dot(pole, direction)
    return a + direction * x + normalize(p) * h, a + direction * dist


def _bone(mesh, start, end, forward):
    return mesh.at(basis(start - end, forward), end)


class Character:
    """parts: meshes by name. Needed: head, neck, chest, hips, upper_arm, forearm, thigh, shin, hand, foot.
    Optional: skirt (follows the legs), collar (goes with the chest).

    item: what the right hand holds, along z. item_length: distance to its tip, for trails.
    left_item: a shield or lamp that looks to +x. cape: a texture name, or None. face: name used in draw_faces."""
    NEEDED = ("head", "neck", "chest", "hips", "upper_arm", "forearm", "thigh", "shin", "hand", "foot")

    def __init__(self, parts, face, item=None, item_length=.9, left_item=None, cape=None, width=1.):
        missing = [k for k in self.NEEDED if k not in parts]
        if missing:
            raise ValueError("the character is missing: " + ", ".join(missing))
        self.parts, self.face, self.item, self.item_length, self.left_item, self.cape, self.width = parts, face, item, item_length, left_item, cape, width
        self.reset()

    def reset(self):
        self.expression, self.look_at = "", None
        self.feet, self.foot_yaw, self._step = None, [0., 0.], [None, None]
        self._last, self.velocity, self._cape_swing = None, np.zeros(2), 0.
        self.steps = []                    # feet (0 left, 1 right) that touched the floor in the last pose
        self.joints = None

    def _move_feet(self, p, yaw, pose, dt):
        """Feet stay planted until the body leaves them behind; then they step, one at a time."""
        turn = rot_z(yaw)[:2, :2]
        home = [p + turn @ np.array(pose[k], float) for k in ("left_foot", "right_foot")]
        if self.feet is None:
            self.feet, self.foot_yaw, self._last = [h.copy() for h in home], [yaw, yaw], p.copy()
        self.velocity = .7 * self.velocity + .3 * (p - self._last) / dt
        self._last = p.copy()
        speed = np.linalg.norm(self.velocity)
        duration = np.clip(.30 - .035 * speed, .17, .30)
        for i in (0, 1):
            if self._step[i] is None and self._step[1 - i] is None:
                far = [np.linalg.norm(home[j] - self.feet[j]) for j in (0, 1)]
                if far[i] >= far[1 - i] and far[i] > .13 + .02 * speed:
                    self._step[i] = [0., self.feet[i].copy(), self.foot_yaw[i]]
        out = []
        for i in (0, 1):
            z, s = 0, self._step[i]
            if s:
                s[0] += dt / duration
                f = min(s[0], 1)
                g = f * f * (3 - 2 * f)
                self.feet[i] = s[1] + (home[i] + self.velocity * .13 - s[1]) * g
                self.foot_yaw[i] = s[2] + (yaw - s[2]) * g
                z = math.sin(math.pi * f) * (.09 + .03 * min(speed, 4))
                if f >= 1:
                    self._step[i] = None
                    self.steps.append(i)
            out.append((self.feet[i], z))
        if pose["kick"] > .02:                                              # the raised foot obeys the pose, not the floor
            self.feet[1] = home[1].copy()
            self._step[1] = [0., home[1].copy(), yaw]
            out[1] = (home[1], pose["kick"])
        return out

    def _bent_skirt(self, mesh, pelvis, hip, knee, turn, forward):
        """The cloth follows the thighs; otherwise the legs go through it."""
        thigh = [normalize(knee[i] - hip[i]) for i in (0, 1)]
        left = np.clip(mesh.pos[..., 1] / .26 + .5, 0, 1)[..., None]
        z, flat = mesh.pos[..., 2:3], mesh.pos @ turn.T
        flat[..., 2] = 0
        down = (thigh[0] * left + thigh[1] * (1 - left)) * .82 + vec(0, 0, -1) * .18
        lift = vec(0, 0, 1) * np.clip(-z / .3, 0, 1) * np.clip((flat @ forward)[..., None], 0, .3) * np.clip(down @ forward, 0, 1)[..., None] * 1.2
        return Mesh(flat + np.where(z < 0, down * -z, vec(0, 0, 1) * z) + lift + pelvis, mesh.nrm @ turn.T, mesh.uv, mesh.tex)

    def _hung_cape(self, top, turn, forward, t):
        speed = np.linalg.norm(self.velocity) * np.sign(np.dot(self.velocity, forward[:2]))
        self._cape_swing += (np.clip(speed * .28, -.15, 1.1) - self._cape_swing) * .12
        rows, cols, back, line = 6, 5, -forward, [top]
        for i in range(1, rows):
            a = (.12 + self._cape_swing) * (1 + .1 * i) + .10 * math.sin(t * 5 - i * .9)
            line.append(line[-1] + (back * math.sin(a) - vec(0, 0, math.cos(a))) * .19)
        pos, nrm, uv = np.zeros((rows, cols, 3)), np.zeros((rows, cols, 3)), np.zeros((rows, cols, 2))
        for i, c in enumerate(line):
            c[2] = max(c[2], .04)
            for j in range(cols):
                y = (j / (cols - 1) - .5) * 2
                pos[i, j] = c + turn @ vec(.05 * y * y, -y * (.22 + .045 * i), 0) + back * .03 * math.sin(j * 2.1 + i + t * 4)
                uv[i, j] = j / (cols - 1) * 1.5, i / (rows - 1) * .96
                nrm[i, j] = normalize(back + vec(0, 0, .2) - turn @ vec(0, y * .5, 0))
        return grid(pos, nrm, uv, self.cape)

    def place(self, pose, dt, target=None, item_at=None, show_left=True):
        """Puts the body in a pose and gives the mesh of the moment. Call it once per step, with time going forward.

        target: point the item aims at. item_at: (rotation, position) when the item is stuck somewhere, or "none" to hide it.
        Afterwards self.joints has where everything ended up: hand, item_rotation, item_middle, item_tip, left_center,
        left_rotation, left_normal, head, mouth, face_forward, chest, pelvis."""
        self.steps = []
        parts, w, t = self.parts, self.width, pose.get("time", 0.)
        p, yaw, lean = np.array(pose["position"], float), pose["yaw"], pose["lean"]
        turn = rot_z(yaw)
        forward = turn @ vec(1, 0, 0)
        feet = self._move_feet(p, yaw, pose, dt)
        bob = -.02 * abs(math.sin(t * 9)) * min(np.linalg.norm(self.velocity), 2)
        pelvis = vec(p[0], p[1], pose["height"] + bob + .012 * math.sin(t * 3 + yaw))
        r_hips = turn @ rot_y(lean * .35) @ rot_z(pose["twist"] * .35)
        r_chest = turn @ rot_y(lean) @ rot_x(pose["side"]) @ rot_z(pose["twist"])
        chest = pelvis + r_hips @ vec(0, 0, .15) + r_chest @ vec(0, 0, .12)
        out = [parts["hips"].at(r_hips, pelvis), parts["chest"].at(r_chest, chest), parts["neck"].at(r_chest, chest)]
        if "collar" in parts:
            out.append(parts["collar"].at(r_chest, chest))

        gaze = 0. if self.look_at is None else (math.atan2(self.look_at[1] - p[1], self.look_at[0] - p[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        r_head = turn @ rot_z(pose["head_turn"] + np.clip(gaze, -.9, .9) * .85) @ rot_y(pose["head_pitch"])
        head = chest + r_chest @ vec(.02, 0, .40)
        h = parts["head"].at(r_head, head, 1.02)
        out.append(h.retexture({self.face: self.face + "_" + self.expression}) if self.expression else h)

        hip, knee = [pelvis + r_hips @ vec(0, s * .095 * w, -.03) for s in (1, -1)], []
        for i, s in ((0, 1), (1, -1)):
            (x, y), z = feet[i]
            r_foot, pitch = rot_z(self.foot_yaw[i] + s * .22), pose["foot_pitch"][i]
            k, ankle = reach(hip[i], vec(x, y, .10 + z + (.07 if pitch > .5 else 0)), THIGH, SHIN, r_foot @ vec(1, s * .12, .05))
            knee.append(k)
            out += [_bone(parts["thigh"], hip[i], k, forward), _bone(parts["shin"], k, ankle, forward), parts["foot"].at(r_foot @ rot_y(pitch + min(z * 3, .6)), ankle)]
        if "skirt" in parts:
            out.append(self._bent_skirt(parts["skirt"], pelvis, hip, knee, turn, forward))

        shoulders = chest + r_chest @ vec(0, 0, .23)
        right, left = (shoulders + r_chest @ np.array(pose[k], float) for k in ("right_hand", "left_hand"))
        s_right, s_left = (shoulders + r_chest @ vec(0, s * .215 * w, 0) for s in (-1, 1))
        e_right, right = reach(s_right, right, UPPER_ARM, FOREARM, r_chest @ vec(-.5, -.8, -.7))
        e_left, left = reach(s_left, left, UPPER_ARM, FOREARM, r_chest @ vec(-.4, .9, -.7))
        direction = normalize(turn @ np.array(pose["item_direction"], float))
        if pose["aim"] > 0 and target is not None:
            direction = normalize(direction * (1 - pose["aim"]) + normalize(target - right) * pose["aim"])
        r_item = basis(direction, turn @ np.array(pose["item_forward"], float))
        normal = normalize(turn @ np.array(pose["left_direction"], float))
        out += [_bone(parts["upper_arm"], s_right, e_right, direction), _bone(parts["forearm"], e_right, right, direction), parts["hand"].at(r_item, right),
                _bone(parts["upper_arm"], s_left, e_left, forward), _bone(parts["forearm"], e_left, left, forward), parts["hand"].at(basis(normal, (0, 0, 1)), left)]
        if self.item is not None and item_at != "none":
            out.append(self.item.at(*(item_at or (r_item, right))))
        y = normalize(np.cross((0, 0, 1), normal))
        r_left, center = np.stack([normal, y, np.cross(normal, y)], 1), left + normal * .05
        if self.left_item is not None and show_left:
            out.append(self.left_item.at(r_left, center))
        if self.cape:
            out.append(self._hung_cape(chest + r_chest @ vec(-.15, 0, .22), turn, forward, t))
        self.joints = dict(hand=right, item_rotation=r_item, item_middle=right + direction * .5, item_tip=right + direction * self.item_length,
                           left_center=center, left_rotation=r_left, left_normal=normal, head=head + vec(0, 0, .12), mouth=head + r_head @ vec(.13, 0, .055),
                           face_forward=r_head @ vec(1, 0, 0), chest=chest, pelvis=pelvis)
        return join(out)


def simple_person(face, head, clothes="cloth", trousers="trousers", skin="skin", leather="leather", hand="hand", metal="gold", width=1.):
    """Parts of a person in tunic, belt, trousers and boots: a start to dress in your own way. The names are textures."""
    w = width
    forearm = join([body.limb(clothes, FOREARM - .01, .036, .050, 1.10), loft([(.075, .046, .044), (.045, .045, .043), (.005, .041, .039)], leather, 9, False)])
    shin = join([loft([(.445, .060, .060), (.415, .078, .076, .006), (.375, .084, .082, .004), (.335, .074, .073, -.004)], trousers, 9),
                 loft([(.350, .064, .064, -.004), (.285, .070, .067, -.014), (.20, .062, .058, -.012), (.10, .050, .048, -.002), (.0, .046, .046)], leather, 9)])
    return dict(head=head, neck=body.neck(skin), chest=body.chest(clothes, w), hips=body.hips(clothes, leather, metal, w),
                skirt=body.skirt([(.07, .140 * w, .172 * w), (-.06, .156 * w, .186 * w), (-.19, .178 * w, .204 * w), (-.33, .196 * w, .222 * w)], clothes),
                upper_arm=body.limb(clothes, UPPER_ARM, .058, .070), forearm=forearm, thigh=body.limb(trousers, THIGH, .074, .104, 1.03, 9, .008), shin=shin,
                hand=body.fist(hand), foot=body.boot(leather))
