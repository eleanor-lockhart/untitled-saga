"""D9, D10, D11: inside the old ship (the room is inside.py). X toward the slit, the slit at X = 0."""
import math, functools
import numpy as np, burin, clock, stage, inside, who, cast, lantern
from ease import sm, mix, two, keys
from burin import Cam, light
from stage import lamp, stance, point, unit
from inside import paint, bend
def C(n): return clock.CUES[n][1]
def V3(*a): return np.array(a, float)
def lung(t): return .5 - .5 * math.cos(t * 1.9 + .6)
def glow(L, k=1., room=1., reach=1.5, mini=1.): return [lamp(L, 1.7 * k * room, reach, planes=1., ship=1., mini=mini, near=.10, hard=22.)]
SIDE = -4.95                                                                               # where along the room the slit is that the seat looks at
FACE = 52.                                                                                 # and how the seat is turned, degrees
SILL = 1.17                                                                                # outside one stands lower: the floor in here begins at one's chest
def D9(t, W, H, ss=2):
    """from inside, in the dark. The lamp comes up in the slit and dazzles; its light runs in over the floor and what lies on it, toward us; then the masked head beside it, one eye lit; they look round, and at us"""
    a, b = C('lamp_in'), C('looks_in'); q = two(t); cam = Cam(V3(-2.72 + .05 * t, .05, SILL + .42), V3(0, .0, SILL + .215), 44); e = sm(b - .95, b + .30, q); up = sm(a - .50, a + .42, q); turn = 26 * sm(b + .35, b + .75, q) - 40 * sm(b + 1.0, b + 1.5, q)
    J, Hd = who.joint(who.PEER, 'handr', yaw=90.), who.joint(who.PEER, 'head', yaw=90.); there = V3(.20, .0, .02); base = V3(mix(.95, there[0], e), mix(-.34, there[1], e), mix(-.62, there[2], e))
    L = there + J - V3(0, 0, .235) + V3(mix(.10, 0., up), .03, mix(-.60, .015 - .03 * e, up)); arm = L + V3(0, 0, .235) - base - J; k = sm(a - .62, a - .25, t) * (1 + .03 * math.sin(t * 9))
    P = cast.person(cam, W, H, pose=who.PEER, at=tuple(base), yaw=90., look=(turn, -2 + 5 * sm(b + 1., b + 1.5, q), 0), armr=(-float(arm[1]), float(arm[0]), float(arm[2])), open=.95, gaze=(.5 * sm(b + .3, b + .6, q) - .5 * sm(b + .95, b + 1.3, q), -.05), lights=[light(1, tuple(L), 2.5 * k, 15, .90), light(1, (-.30, -.46, SILL + .42), 1.05 * k * sm(b - .5, b + .3, t), 15, .55)], amb=.05, breath=lung(t), ss=ss) if e > .001 or up > .55 else None
    def after(img, Z, w, h):
        z = sm(a - .22, a + .12, t) * (1 - sm(a + .22, b - .1, t)); d = float((L - cam.eye) @ cam.f)
        if z > .02: point(img, Z, cam, L, .050 * 44 / 36 * 1280 / d, n=2 + 12 * z, step=11.5, fat=2.1 * (.4 + z), hide=.2)
    return paint(cam, W, H, lamps=glow(L, k * .80, reach=1.45), slit=(.55, .34, SILL + .25), wall=-.62, floor=SILL, dust=1., strength=0., amb=0., outside=.16, layers=[lantern.hung(cam, W, H, L, lit=k, cold=.05, ss=ss)] + ([P] if P is not None else []), ss=ss, after=after)
K_ = -.030                                                                                 # how the room bends where the seat is
CHAIR = V3(-4.35, bend(-4.35, K_) + .98, 0.)                                                # where the seat stands
TOP = -.115                                                                                # where along the seat the curve of its back is highest
def beside():
    """where they stand so that their left hand lies on the top of its back: their place, and which way the body is turned (cast's degrees)"""
    a, b = math.radians(FACE), math.radians(-52.); F, Lf = V3(-math.sin(b), math.cos(b), 0), V3(-math.cos(b), -math.sin(b), 0); return CHAIR + V3(math.cos(a), math.sin(a), 0) * TOP - F * .275 - Lf * .625, -52.
def stir(t, at, k=.035):
    """what hangs from the seat, after somebody has touched it"""
    q = t - at; e = k * math.exp(-q / 1.5) * min(q / .15, 1.) if q > 0 else 0.; return e * math.sin(q * 5.2), .7 * e * math.sin(q * 4.4 + .6)
def thrown(k): return lamp(CHAIR + V3(1.05, .10, 1.42), .62 * k, 1.05, planes=1., ship=1., mini=0., near=.10, hard=7.)                         # what the ribs in front of the seat throw back at it
LAY = 6.55                                                                                 # D10: the hand goes up (it lies there at 7.25)
def D10(t, W, H, ss=2):
    """they come toward us along the ribs, lamp first, and stop beside a seat: a pan worn hollow, a back that comes over like the ship herself, belts, one more than we would need. The hand goes up beside it, waits, lies down on it, and stays"""
    a, b = C('steps_in'), C('seat'); q = two(t); O, yaw = beside(); T0, T1 = a - 1.0, b - .45; X0 = -10.8; far = O[0] - X0; ST = .62; n = round(far / ST)
    v = keys(q, (T0, 0.), (T0 + .5, .055), (T1 - .7, .93), (T1, 1.)); d = n * v; X = X0 + far * v; y = bend(X, K_) + mix(.10, O[1] - bend(O[0], K_), v); turn = sm(T1 - .45, T1 + .35, q); hd = -90. - math.degrees(math.atan(2 * K_ * X)) * (1 - turn) + (yaw + 90.) * turn
    cam = Cam(V3(1.55 - .10 * t, .22, 1.18 + .20 * sm(3.2, 6.8, t)), V3(-5.0, -1.02 + .02 * t, 1.02 - .02 * sm(3.2, 6.8, t)), 28); lay = 3 * sm(LAY - .24, LAY + .42, q) + sm(LAY + .42, LAY + .70, q); near = sm(T1 - .30, T1 + .35, q); at = V3(X, y, .0)
    if near <= 0: pose = who.between(who.GAIT + who.GAIT[:1], (d / 2 % 1.) * 8)
    elif near < 1: pose = who.between([who.GAIT[n % 2 * 4], who.MID, who.BY], near * 2)
    else: pose = who.between(who.UP, lay)
    k = sm(T0 - 1.0, T0 + .1, t); L = who.joint(pose, 'handr', at, hd) - V3(0, 0, .235)
    P = cast.person(cam, W, H, pose=pose, at=at, yaw=hd, look=(0, 0, 0), open=.8, gaze=(.35 * near, -.1), lights=[light(1, tuple(L), 1.75 * k, 15, .95), light(0, (.9, .1, .35), .10, 10)], amb=.02, breath=lung(t), ss=ss) if k > 0 else None
    fig = stance(at=at, yaw=hd, footr=(.10, .05), footl=(-.10, -.05), hr=(.04, .42, 1.25), hl=(-.30, .1, .9), lamp=-1)
    def after(img, Z, w, h): d_ = float((L - cam.eye) @ cam.f); point(img, Z, cam, L, 0., n=2, step=4.6 + .060 * 28 / 36 * 1280 / d_ * .55, fat=1.4, hide=.25, k=k * (1 - .75 * sm(3.4, 5.2, t)))
    return paint(cam, W, H, lamps=glow(L, k, reach=1.75) + [thrown(k * near)], figure=fig if k > 0 else None, shadow_only=True, seat=(CHAIR[0], CHAIR[1], FACE), front=False, side=SIDE, curve=K_, mark=.8, sway=stir(t, LAY + .68), dim=mix(1., .62, sm(4.2, 6.4, t)), strength=0., amb=.0, outside=.36, layers=([lantern.hung(cam, W, H, L, lit=k, cold=.05, ss=ss)] if k > 0 else []) + ([P] if P is not None else []), ss=ss, after=after)
def D11(t, W, H, ss=2):
    """where D10 ended, close. The hello has its gesture, the one every worker made: the lamp goes up and out over the empty seat, burning, until the arm is stretched; dark; then, held up there quite still, short, short, long, each time the light on mask, seat and ribs; dark, a thin violet edge on the arm; nobody answers; and they begin to lower it"""
    a = C('hello_ship'); q = two(t); T = a - .32; g = clock.greet(t - a) if t >= a - .1 else 0.; first = 1 - sm(T, T + .13, t); last = .42 * sm(5.0, 5.45, t); lit = max(first, g, last); hood = 1. - max(first, g, .40 * sm(4.95, 5.4, t)); dark = 1 - min(lit * 1.5, 1.)
    rise = lambda u: sm(.26, T, u) * (1 - .55 * sm(4.35, 6.7, u)); up = rise(q); O, yaw = beside(); pose = who.between(who.RAISE, up * (len(who.RAISE) - 1)); w = q - T
    b = math.radians(5. * (rise(q + .04) - rise(q - .04)) / .08 - (5. * math.exp(-w / .16) * math.sin(w * 12.) if w > 0 else 0.)); hd = O + V3(.04, .03, 1.70); cam = Cam(hd + V3(2.76 - .05 * sm(0, 6., t), -.48, -.18), hd + V3(0., .53, -.25), 36)
    L = who.joint(pose, 'handr', O, yaw) + V3(0, .06, .015) * up - .235 * V3(0, math.sin(b), math.cos(b))
    P = cast.person(cam, W, H, pose=pose, at=O, yaw=yaw, look=(0, 0, 0), open=.85, gaze=(.25, .10 * up), lights=[light(1, tuple(L), (1.7 + 1.1 * up) * lit, 15, .85 + .35 * up), light(0, (.10, .96, .22), .20 + .20 * dark, 10), light(0, (-.60, .10, .79), .12 + 1.25 * dark, 3)], amb=.02, breath=lung(t), ss=ss)
    return paint(cam, W, H, lamps=glow(L, lit * .95, reach=1.45) + [thrown(lit), lamp(CHAIR + V3(1.15, -.95, 1.05), .85 * lit * up, 1.15, planes=0., ship=0., mini=1., near=.10, hard=7.)], seat=(CHAIR[0], CHAIR[1], FACE), front=False, side=SIDE, curve=K_, mark=.8, sway=stir(t + .9, 0., .012), dim=.62 - .23 * up, strength=.05, cold=(.15, .95, .25), amb=.0, outside=.36, figure=stance(at=O, yaw=yaw, footr=(.10, .05), footl=(-.10, -.05), twist=14 + 58 * up, lean=6 + 8 * up, hr=(mix(.04, -.378, up), mix(.50, .55, up), mix(1.33, 1.994, up)), hl=(-.62, .22, 1.58), look=(-20., 0.), lamp=-1), shadow_only=True, layers=[lantern.hung(cam, W, H, L, hood=hood, lit=max(lit, .02), swing=(0, math.degrees(b)), cold=.16 + .44 * dark, ss=ss), P], ss=ss)
