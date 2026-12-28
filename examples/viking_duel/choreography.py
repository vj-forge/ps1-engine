"""Who does what, and when: poses, the two tracks, hits, shouts and camera shots."""
import math

from ps1engine import Track, pose, vec

DURATION = 30.
pi = math.pi

GUARD = pose(height=.86, lean=.15, twist=-.25, side=0, head_turn=0, head_pitch=0, right_hand=(.25, -.3, -.12), item_direction=(.35, -.1, .93), item_forward=(1, 0, -.4), left_hand=(.4, .14, -.12), left_direction=(.95, .3, 0), left_foot=(.28, .14), right_foot=(-.27, -.16), foot_pitch=(0, 0), aim=0)


def guard(**changes):
    return {**GUARD, **changes}


POSES = dict(
    idle=guard(height=.93, lean=.03, twist=0, right_hand=(.08, -.33, -.5), item_direction=(.75, -.15, -.55), left_hand=(.12, .33, -.44), left_direction=(.45, .9, 0), left_foot=(.08, .14), right_foot=(-.08, -.14)),
    guard=guard(),
    low=guard(height=.78, lean=.28, twist=-.3, right_hand=(.05, -.42, -.1), item_direction=(-.15, -.35, .9), left_hand=(.44, .1, -.02), left_foot=(.36, .15), right_foot=(-.32, -.17)),
    raise_up=guard(height=.9, lean=-.1, twist=-.55, head_pitch=.1, right_hand=(-.08, -.3, .42), item_direction=(-.65, -.1, .72), left_hand=(.36, .2, -.12)),
    overhead=guard(height=.76, lean=.42, twist=.35, right_hand=(.5, -.02, .02), item_direction=(.95, .05, -.15), left_hand=(.2, .3, -.2), left_direction=(.6, .8, 0), left_foot=(.42, .14), right_foot=(-.36, -.16)),
    wind_right=guard(height=.82, lean=.12, twist=-.85, right_hand=(.02, -.5, .02), item_direction=(-.55, -.75, .25), item_forward=(0, 1, 0), left_hand=(.38, .16, -.1)),
    cut_left=guard(height=.78, lean=.28, twist=.65, right_hand=(.46, .18, -.1), item_direction=(.75, .65, .05), item_forward=(0, 1, 0), left_hand=(.1, .36, -.25), left_direction=(.3, .95, 0), left_foot=(.36, .14), right_foot=(-.36, -.16)),
    wind_left=guard(height=.82, lean=.12, twist=.75, right_hand=(.2, .3, .02), item_direction=(-.35, .9, .25), item_forward=(0, -1, 0), left_hand=(.12, .36, -.25), left_direction=(.3, .95, 0)),
    cut_right=guard(height=.78, lean=.28, twist=-.6, right_hand=(.4, -.35, -.05), item_direction=(.75, -.6, .1), item_forward=(0, -1, 0), left_hand=(.36, .2, -.1), left_foot=(.36, .14), right_foot=(-.36, -.16)),
    block=guard(height=.78, lean=.02, twist=-.55, right_hand=(-.02, -.42, -.2), item_direction=(.1, -.5, .8), left_hand=(.46, .02, .16), left_direction=(.9, .1, .42), left_foot=(.26, .16), right_foot=(-.38, -.17)),
    block_mid=guard(height=.8, lean=.05, twist=-.45, right_hand=(-.05, -.4, -.2), item_direction=(.1, -.5, .8), left_hand=(.47, .06, 0), left_direction=(1, .05, .05), left_foot=(.26, .16), right_foot=(-.36, -.17)),
    parry=guard(height=.82, lean=0, twist=.1, right_hand=(.44, -.12, .14), item_direction=(.1, .55, .85), left_hand=(.2, .32, -.2), left_direction=(.6, .8, 0)),
    pushed=guard(height=.8, lean=-.38, twist=.1, head_pitch=.25, right_hand=(.1, -.48, -.15), item_direction=(.3, -.6, .6), left_hand=(.3, .38, -.05), left_direction=(.5, .8, .2), left_foot=(.36, .15), right_foot=(-.36, -.18)),
    shield_bash=guard(height=.74, lean=.42, twist=-.75, right_hand=(-.1, -.42, -.2), item_direction=(-.3, -.5, .75), left_hand=(.52, -.02, .02), left_direction=(1, 0, .05), left_foot=(.42, .14), right_foot=(-.42, -.16)),
    fall=guard(height=.44, lean=-.5, twist=.1, head_pitch=.5, right_hand=(-.1, -.5, -.2), item_direction=(.2, -.9, .2), left_hand=(-.05, .5, -.1), left_direction=(.4, .9, 0), left_foot=(.48, .17), right_foot=(.36, -.2)),
    kneel=guard(height=.5, lean=.12, twist=-.1, head_pitch=-.15, right_hand=(.15, -.4, -.32), item_direction=(.7, -.5, -.1), left_hand=(.38, .2, -.05), left_foot=(.34, .15), right_foot=(-.34, -.13), foot_pitch=(0, 1.1)),
    beaten=guard(height=.5, lean=.3, twist=0, head_pitch=-.35, right_hand=(.16, -.3, -.48), item_direction=(.4, -.2, -.6), left_hand=(.12, .3, -.5), left_direction=(.3, .9, 0), left_foot=(.34, .15), right_foot=(-.34, -.13), foot_pitch=(0, 1.1)),
    roll=guard(height=.42, lean=.85, twist=.3, head_pitch=.5, right_hand=(.25, -.3, -.2), item_direction=(.8, -.5, .1), left_hand=(.3, .25, -.2), left_foot=(.3, .2), right_foot=(-.3, -.2)),
    stuck=guard(height=.66, lean=.8, twist=.25, head_pitch=-.2, right_hand=(.46, -.02, -.18), item_direction=(.7, 0, -.7), left_hand=(.25, .3, -.15), left_direction=(.6, .8, 0), left_foot=(.42, .15), right_foot=(-.38, -.17)),
    kick=guard(height=.9, lean=-.28, twist=.2, right_hand=(-.05, -.48, 0), item_direction=(-.1, -.7, .6), left_hand=(.25, .38, .05), left_direction=(.3, .9, 0), left_foot=(-.1, .14), right_foot=(-.12, -.1)),
    sword_to_throat=guard(height=.91, lean=.06, twist=.45, head_pitch=-.12, right_hand=(.52, -.1, -.1), item_direction=(1, .05, -.25), left_hand=(.05, .36, -.45), left_direction=(.2, 1, 0), left_foot=(-.12, .16), right_foot=(.22, -.14)),
)

RED = Track(POSES, [
    (0, "smooth", "idle", dict(position=(-2.6, 0), yaw=0, aim_at="shield")),
    (2.6, "smooth", "idle", dict()),
    (3.5, "smooth", "guard", dict()),
    (4.5, "smooth", "guard", dict(right_hand=(.12, -.46, .02), item_direction=(.2, -.3, .95), left_hand=(.42, .16, -.06), left_direction=(.95, .45, 0))),
    (4.75, "in", "guard", dict(right_hand=(.44, -.13, -.02), item_direction=(.55, .62, .5), left_hand=(.36, .16, -.06), left_direction=(.9, .45, 0))),
    (5.05, "smooth", "guard", dict(right_hand=(.12, -.46, .02), item_direction=(.2, -.3, .95))),
    (5.3, "in", "guard", dict(right_hand=(.44, -.13, -.02), item_direction=(.55, .62, .5), left_hand=(.36, .16, -.06), left_direction=(.9, .45, 0))),
    (5.8, "smooth", "low", dict()),
    (8.5, "smooth", "low", dict(position=(-2.6, 0))),
    (8.9, "smooth", "low", dict(position=(-2.35, 0))),
    (10.5, "linear", "raise_up", dict(position=(-1.05, 0))),
    (10.85, "smooth", "raise_up", dict(position=(-.85, 0), height=.94, lean=-.2)),
    (11.05, "in", "overhead", dict(position=(-.66, 0), aim=.8)),
    (11.45, "out", "overhead", dict(aim=.8, height=.8)),
    (12.1, "smooth", "guard", dict(position=(-.85, 0))),
    (12.55, "smooth", "guard", dict()),
    (12.75, "out", "block_mid", dict()),
    (12.95, "out", "block_mid", dict(position=(-.98, 0), lean=-.05)),
    (13.35, "smooth", "guard", dict()),
    (13.65, "smooth", "guard", dict()),
    (13.85, "out", "parry", dict()),
    (14.1, "smooth", "parry", dict(position=(-1.02, 0))),
    (14.5, "smooth", "guard", dict(position=(-.95, 0))),
    (14.95, "smooth", "wind_right", dict()),
    (15.2, "in", "cut_left", dict(position=(-.8, 0))),
    (15.4, "out", "wind_left", dict(position=(-.75, 0), twist=1.0)),
    (15.75, "smooth", "wind_left", dict(position=(-.75, 0), twist=.95)),
    (15.98, "in", "cut_right", dict(position=(-.55, 0), aim=.7)),
    (16.3, "out", "cut_right", dict(position=(-.5, 0))),
    (16.9, "smooth", "guard", dict(position=(-.75, 0))),
    (17, "smooth", "guard", dict(position=(-.85, -.1), yaw=.05)),
    (18.5, "smooth", "low", dict(position=(-.8, -.75), yaw=.55)),
    (18.95, "smooth", "low", dict(position=(-.95, -.85), yaw=.55, lean=.35)),
    (19.25, "in", "shield_bash", dict(position=(-.28, -.45), yaw=.5)),
    (19.6, "out", "shield_bash", dict(position=(-.1, -.35), yaw=.5)),
    (20.2, "smooth", "guard", dict(position=(.1, -.2), yaw=.4)),
    (20.9, "smooth", "raise_up", dict(position=(.4, -.05), yaw=.35, twist=-.4)),
    (21.55, "smooth", "raise_up", dict(position=(.45, -.03), yaw=.35, lean=-.24, height=.95, right_hand=(-.02, -.22, .48))),
    (21.8, "in", "stuck", dict(position=(.62, .02), yaw=.35, aim_at="ground", aim=.9)),
    (22.75, "smooth", "stuck", dict(position=(.62, .02), yaw=.35, aim_at="ground", aim=.9, height=.7)),
    (23, "out", "pushed", dict(position=(.35, .05), yaw=0)),
    (23.35, "out", "fall", dict(position=(-.25, .1), yaw=-.1)),
    (24.1, "smooth", "kneel", dict(position=(-.35, .12), yaw=-.1)),
    (25, "smooth", "beaten", dict(position=(-.35, .12), yaw=-.1, head_pitch=-.05)),
    (26.4, "smooth", "beaten", dict(position=(-.35, .12), yaw=-.1, head_pitch=-.42)),
    (30.1, "smooth", "beaten", dict(position=(-.35, .12), yaw=-.1, head_pitch=.35, lean=.36)),
])

BLOND = Track(POSES, [
    (0, "smooth", "idle", dict(position=(2.6, 0), yaw=pi, aim_at="shield")),
    (2.8, "smooth", "idle", dict()),
    (3.7, "smooth", "guard", dict()),
    (6.6, "smooth", "guard", dict(right_hand=(.3, -.24, -.02), item_direction=(.1, .15, 1))),
    (7.3, "smooth", "guard", dict(right_hand=(.34, -.16, .02), item_direction=(.05, .1, 1), head_pitch=.05)),
    (8.1, "smooth", "low", dict()),
    (8.6, "smooth", "low", dict(position=(2.6, 0))),
    (9, "smooth", "low", dict(position=(2.3, 0))),
    (10.6, "linear", "guard", dict(position=(1.0, 0), height=.82)),
    (10.95, "out", "block", dict(position=(.72, 0))),
    (11.3, "out", "block", dict(position=(.88, 0), height=.64, lean=-.1)),
    (12, "smooth", "guard", dict(position=(.8, 0))),
    (12.45, "smooth", "wind_right", dict()),
    (12.7, "in", "cut_left", dict(position=(.58, 0), aim=.8)),
    (12.95, "out", "cut_left", dict(position=(.55, 0), twist=.8)),
    (13.45, "smooth", "wind_left", dict()),
    (13.75, "in", "cut_right", dict(position=(.5, 0), aim_at="weapon", aim=.75)),
    (14, "out", "cut_right", dict(position=(.5, 0))),
    (14.7, "smooth", "guard", dict(position=(.72, 0))),
    (14.95, "smooth", "guard", dict()),
    (15.18, "out", "pushed", dict(position=(1.05, 0))),
    (15.5, "smooth", "guard", dict(position=(1.0, 0))),
    (15.8, "smooth", "block_mid", dict(position=(.95, 0))),
    (15.98, "linear", "block_mid", dict()),
    (16.15, "out", "pushed", dict(position=(1.25, 0))),
    (16.9, "smooth", "guard", dict(position=(1.05, .1), left_hand=(.3, .3, -.05))),
    (17, "smooth", "guard", dict(position=(.95, .1), yaw=pi + .05, left_hand=(.3, .3, -.05))),
    (18.6, "smooth", "low", dict(position=(.8, .35), yaw=pi + .5, left_hand=(.3, .28, 0))),
    (19.15, "smooth", "guard", dict(position=(.72, .3), yaw=pi + .5)),
    (19.3, "out", "pushed", dict(position=(.95, .38), yaw=pi + .45)),
    (19.75, "out", "fall", dict(position=(1.65, .45), yaw=pi + .4)),
    (20.6, "smooth", "fall", dict(position=(1.68, .45), yaw=pi + .35, lean=-.35, head_pitch=.3)),
    (21.5, "smooth", "kneel", dict(position=(1.6, .42), yaw=pi + .35, head_pitch=-.3)),
    (21.8, "out", "roll", dict(position=(1.62, 1.0), yaw=pi + .3)),
    (22.1, "smooth", "kneel", dict(position=(1.55, 1.25), yaw=pi + .7)),
    (22.55, "smooth", "guard", dict(position=(1.45, 1.0), yaw=pi + .6)),
    (22.75, "smooth", "kick", dict(position=(1.28, .62), yaw=pi + .5)),
    (22.95, "in", "kick", dict(position=(1.12, .36), yaw=pi + .42, right_foot=(.72, -.05), kick=.85)),
    (23.2, "smooth", "kick", dict(position=(1.15, .36), yaw=pi + .35)),
    (23.7, "smooth", "guard", dict(position=(1.2, .25), yaw=pi + .15)),
    (24.4, "smooth", "sword_to_throat", dict(position=(1.12, .1), yaw=pi, aim_at="throat", aim=.85)),
    (30.1, "smooth", "sword_to_throat", dict(position=(1.12, .1), yaw=pi, aim_at="throat", aim=.85, lean=0)),
])

HITS = [(11.05, .05), (12.7, .03), (13.75, .03), (15.98, .07), (19.25, .06), (21.8, .07), (22.95, .05)]        # second, strength
SHIELD_BREAKS = 15.98
AXE_STUCK = 22.8                     # the red one lets go of the axe, which stays in the ground
AXE_FALLS_AT = vec(1.36, .32, -.05)
FALLS = [(19.77, (1.7, .45, .05)), (23.33, (-.3, .1, .05))]                                                   # a body hits the floor

SHOUTS = dict(red=[(4.6, 5.7), (10.2, 11.3), (14.95, 15.4), (15.8, 16.2), (18.9, 19.6), (21.5, 22.0)], blond=[(9.6, 10.7), (12.5, 12.95), (13.55, 14.0), (22.7, 23.25)])
PAIN = dict(red=[(22.95, 23.8)], blond=[(11.05, 11.5), (15.98, 16.5), (19.25, 20.1)])


def expression(who, t):
    if any(a <= t < b for a, b in PAIN[who]):
        return "pain"
    if any(a <= t < b for a, b in SHOUTS[who]):
        return "shout"
    return "blink" if (t + (.9 if who == "red" else 0)) % 2.7 < .12 else ""


# start, camera (s goes from 0 to 1 during the shot; r and b are where each one stands) -> eye, target, lens; position of the light on the faces
KEY_LIGHT = (1.5, -6, 2.6)
SHOTS = [
    (0, lambda s, r, b: (vec(-.8 + .9 * s, -9.6 + 1.9 * s, 1.25 + .25 * s), vec(0, 2, 1.75), 46), (0, -3.5, 5.)),
    (4.0, lambda s, r, b: (r + vec(1.75 - .1 * s, -.95, 1.50), r + vec(.05, .06, 1.42), 40), (.5, -4, 2.4)),
    (6.2, lambda s, r, b: (b + vec(-1.25 + .12 * s, -1.05, 1.62), b + vec(-.02, .05, 1.50), 36), (-.5, -4, 2.4)),
    (8.5, lambda s, r, b: (vec(-.3 + .3 * s, -5.6 + 1.2 * s, .75), vec(0, 0, 1.05), 46), KEY_LIGHT),
    (10.75, lambda s, r, b: (vec(-.25 + .25 * s, -2.75, .62), vec(0, 0, 1.30), 50), KEY_LIGHT),
    (12.25, lambda s, r, b: (vec(1.2 - .5 * s, -3.0, 1.75), vec(-.12, 0, 1.12), 44), KEY_LIGHT),
    (14.65, lambda s, r, b: (vec(2.35, -1.75 + .3 * s, 1.85), vec(.05, 0, 1.18), 48), (2.5, -5, 2.6)),
    (15.6, lambda s, r, b: (vec(-.1 + .5 * s, -3.1, 1.05), vec(.35, 0, 1.12), 44), KEY_LIGHT),
    (17.0, lambda s, r, b: (vec(3.9 * math.sin(-.75 + s), -3.9 * math.cos(-.75 + s), 1.35), vec(0, -.1, 1.05), 46), KEY_LIGHT),
    (19.0, lambda s, r, b: (vec(.3 + .6 * s, -3.5, .65), vec(.45 + .35 * s, 0, .95), 46), KEY_LIGHT),
    (20.55, lambda s, r, b: (vec(1.75, -.75, .38), r + vec(.05, 0, 1.52), 58), (2.2, -4, 1.6)),
    (21.65, lambda s, r, b: (vec(1.0 + .1 * s, -3.7, 1.45), vec(.75, -.1, .75), 46), KEY_LIGHT),
    (24.25, lambda s, r, b: (vec(.66 - .08 * s, -1.95 + .1 * s, 1.40), vec(.30, .08, 1.22), 50), (1.0, -4, 2.6)),
    (26.7, lambda s, r, b: (vec(-1.2 + .7 * s, -3.6 - 2.6 * s, 2.0 + 1.9 * s), vec(.3, 1.0 + .8 * s, .9), 46), KEY_LIGHT)]
