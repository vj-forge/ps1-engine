"""The sound of the duel, on the same seconds as choreography.py."""
import numpy as np


def score(m, events):
    r = m.rng
    m.add(m.edges(m.wind()), 0, .22, -.2, .1)
    m.fire(pan=.45)
    for t, what in events:
        m.add(m.step(), t, .20, -.25 if what == "step red" else .25, .12)
    for t in (4.75, 5.3):                                                      # axe on his own shield
        m.add(m.thud(130, .25), t, .55, -.15); m.add(m.crack(), t, .2); m.add(m.clang(840, .4), t, .05)
    for t, g in ((10.98, .5), (12.62, .45), (13.68, .4), (15.12, .55), (15.9, .5), (19.15, .35), (21.7, .6), (22.9, .4), (24.2, .25)):
        m.add(m.whoosh(.32), t - .18, g)
    m.add(m.thud(80, .5), 11.05, 1.); m.add(m.crack(), 11.05, .5); m.add(m.clang(430, .7), 11.05, .12)
    m.add(m.thud(120, .3), 12.7, .7); m.add(m.clang(700, .8), 12.7, .16)
    m.add(m.clang(760, 1.6), 13.75, .42, 0, .5); m.add(m.crack(), 13.75, .2)
    m.add(m.thud(70, .6), 15.98, 1.1)                                          # the shield breaks and the pieces land
    for _ in range(12):
        m.add(m.crack(), 15.98 + r.random() * .28, .45 * r.random() + .1, r.random() - .5)
    for k in range(4):
        m.add(m.thud(160, .18), 16.75 + .13 * k + r.random() * .05, .2, .3)
    m.add(m.thud(65, .5), 19.25, 1.1); m.add(m.thud(85, .3), 19.77, .6, .2); m.add(m.step(), 19.77, .6, .2)
    m.add(m.thud(50, .8), 21.8, 1.3); m.add(m.step(), 21.8, .9); m.add(m.crack(), 21.8, .35)
    m.add(m.thud(75, .4), 22.95, 1.); m.add(m.thud(80, .3), 23.33, .6, -.2); m.add(m.step(), 23.35, .6, -.2)
    t = m.time(1.6)                                                            # the point of the sword at the throat
    m.add(np.sin(2 * np.pi * 2300 * t + 2 * np.sin(2 * np.pi * 5 * t)) * np.exp(-t * 3.5) + .5 * np.sin(2 * np.pi * 3710 * t) * np.exp(-t * 5), 24.35, .035, .1, .8)

    m.add(m.horn(73.4, 1.5), .7, .17, 0, .9); m.add(m.horn(110, 2.2), 1.9, .16, 0, .9)
    seconds = np.arange(m.n) / 44100
    m.add(m.edges(m.drone()) * np.interp(seconds, [0, 2, 8.5, 11, 21.75, 21.9, 23, 30], [0, .5, .7, 1, 1.1, .15, .35, .5]), 0, .10, 0, .2)
    m.beat(4.0, 8.5, 80, "X...X.x.", .45); m.beat(8.5, 11.0, 112, "X.xxX.xx", .5); m.beat(11.05, 17, 112, "X.x.X.xx", .55)
    m.beat(17, 19.2, 80, "X...X...", .45); m.beat(19.25, 20.55, 112, "X.xxX.xx", .55); m.beat(20.55, 21.6, 150, "xxxxxxxx", .8)
    m.add(m.drum(45, 1.6), 21.8, .9, 0, .6)
    for t, f in ((24.6, 146.8), (25.1, 220), (25.6, 261.6), (26.2, 233.1), (26.7, 220), (27.3, 146.8), (27.3, 174.6), (28.0, 110), (28.0, 146.8)):
        m.add(m.pluck(f), t, .32, .1, .6)
