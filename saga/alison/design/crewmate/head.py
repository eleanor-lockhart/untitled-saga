"""What the two crewmates share: one face that can act, one magnetic boot, one way of printing. Metres; x right, y away, z up; people face -y."""
import sys, math, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np, cv2, burin, hand as HN
from numba import njit
from burin import Cam, light, ln, clamp, smin, smax, ell, cap, box, cyl, vn
OUT = ROOT / 'out/alison/design'
SKIN, LID, WHITE, IRIS, PUPIL, BROW, LIP, LINE, HAIR, GLINT = range(10)
# the face's numbers: whatever acts
WIDE, NOSEW, CHEEK, LIDL, LIDR, GX, GZ, LIFT, TILT, SMILE, FULL, OPEN, AGE = range(13)
def face_pose(wide=.56, nose=.11, cheek=.2, lidl=.8, lidr=.8, gx=0, gz=0, lift=0, tilt=0, smile=.5, full=1, open=0, age=0): return np.array([wide, nose, cheek, lidl, lidr, math.radians(gx), math.radians(gz), lift, tilt, smile, full, open, age], float)
@njit(fastmath=True)
def turn(x, y, z, yaw, pitch, roll):
    c, s = math.cos(yaw), math.sin(yaw); x, y = x * c + y * s, -x * s + y * c
    c, s = math.cos(roll), math.sin(roll); x, z = x * c + z * s, -x * s + z * c
    c, s = math.cos(pitch), math.sin(pitch); y, z = y * c + z * s, -y * s + z * c
    return x, y, z
@njit(fastmath=True)
def face(x, y, z, Q):
    """skull units: 1 is half a head. here y is FORWARD, x the picture's right when it looks at us"""
    ax = abs(x); w = Q[WIDE]; sm = Q[SMILE]
    d = ell(x, y + .10, z - .26, .74, .82, .72)
    d = smin(d, ell(x, y - .20, z + .30, w, .54, .68), .30)
    d = smin(d, ell(x, y - .52, z + .80, .24, .20, .17), .24)
    d = smin(d, ell(ax - .37, y - .50, z + .24 - .06 * sm, Q[CHEEK], .21, Q[CHEEK] * .85), .14)
    d = smax(d, -ell(ax - .29, y - .88, z - .05, .22, .20, .15), .13)
    d = smin(d, cap(ax, y, z, .12, .72, .24, .48, .54, .25, .07, .06), .10)
    n = cap(x, y, z, 0., .70, .10, 0., .84, -.22, .055, .085); n = smin(n, ell(ax - Q[NOSEW], y - .77, z + .25, .08, .10, .065), .06); d = smin(d, n, .07)
    d = smin(d, ell(x, y - .66, z + .51, .20, .13, .10 * Q[FULL]), .07)
    d = smin(d, cap(x, y, z, 0., -.08, -.5, 0., -.24, -1.5, .33, .36), .15)
    e = ell(ax - .73, y + .04, z + .02, .07, .17, .23); d = smin(d, max(e, -(ln(ax - .82, y - .02, z - .0) - .08)), .05)
    mw = .25 + .06 * sm; zl = -.50 + .13 * sm * (ax / mw) ** 2 - .02 * sm
    if Q[OPEN] > 0: d = smax(d, -ell(x, y - .82, z - zl + .02, mw * .8, .16, .07 * Q[OPEN]), .03)
    m = SKIN
    if y > .3:
        zb = .30 + Q[LIFT] * .10 + .09 * math.sin(clamp((ax - .08) / .5, 0., 1.) * 2.6) + Q[TILT] * (.3 - ax)
        if .10 < ax < .57 and abs(z - zb) < .050 * (1.15 - ax): m = BROW
        if ax < mw * 1.05 and y > .4:
            h = 1 - (ax / mw) ** 2; g = z - zl
            if -.115 * h * Q[FULL] < g < .075 * h * Q[FULL]: m = LIP
            if abs(g) < .017 + .025 * Q[OPEN] * h: m = LINE
        if abs(math.hypot(ax - mw - .075, z - zl + .03) - .06) < .013 and ax > mw + .085: m = LINE                         # a dimple beside the smile
        if Q[AGE] > 0:
            for k in range(3):
                q = cap(ax, 0., z, .53, 0., .03 - .045 * k, .66, 0., .10 - .10 * k, .013, .005)
                if q < 0: m = LINE
            if abs(ax - .17 - .30 * clamp(-.20 - z, 0., .4)) < .013 and -.42 < z < -.24: m = LINE
    # the eye, and a lid that is a shell with a slot in it
    ex, ey, ez = ax - .29, y - .56, z - .045; r = .185; e = ln(ex, ey, ez) - r; op = Q[LIDL] if x < 0 else Q[LIDR]
    lid = ln(ex, ey, ez) - r - .018; up = ez + .06 * ex - op * .098; dn = -(ez - .10 * ex) - (.085 - .035 * sm)             # a smile pushes the lower lid up
    lid = max(lid, min(min(-up, -dn), ey + .02))
    if lid < d:
        d = lid; m = LID
        if ey > 0 and 0 <= up < .034: m = LINE                                                                               # lashes
    if e < d:
        d = e; m = WHITE; g = 1. if x > 0 else -1.; qx = ex - math.sin(Q[GX]) * r * g; qz = ez - math.sin(Q[GZ]) * r; rr = math.hypot(qx, qz)
        if rr < .098: m = IRIS
        if rr < .052: m = PUPIL
        if math.hypot(qx * g + .036, qz - .036) < .026: m = GLINT
    return d, m
LEA, SOLE, MAG, TRIM, HOLE = range(5)
@njit(fastmath=True)
def boot(x, y, z, hollow, tall):
    """toe toward -y, sole at z = 0, the ankle over the origin. hollow: nobody in it"""
    f = smin(ell(x, y + .13, z - .085, .060, .105, .055), cap(x, y, z, 0., .0, .10, 0., -.10, .085, .062, .052), .05)
    f = smax(f, .035 - z, .01); a = math.atan2(x, y)
    rr = .056 + .022 * clamp((z - .12) / .3, 0., 1.) + .006 * math.sin(a * 2 + 1) * clamp(z * 3, 0., 1.)
    s = math.hypot(x, y - .012 - .02 * clamp((z - .1) / .3, 0., 1.)) - rr; f2 = max(s, max(z - tall, .05 - z))
    f = smin(f, f2, .035); m = LEA
    if hollow > 0:
        inn = max(s + .013, .10 - z)
        if -inn > f: f = -inn; m = HOLE
    q = max(abs(s - .004) - .011, abs(z - tall + .012) - .013) - .003
    if q < f: f = q; m = TRIM
    for k in range(3):
        if k == 1 and hollow > 1: continue                                                                  # a strap that came off and was not replaced
        q = max(abs(s - .003) - .008, abs(z - .15 - .085 * k - .10 * y) - .011)
        if q < f: f = q; m = TRIM
        q = box(x - .066 - .006 * k, y - .0, z - .15 - .085 * k, .012, .017, .017, .004)
        if q < f: f = q; m = TRIM
    sx = x; o = min(box(sx, y + .125, z - .022, .062, .110, .022, .02), box(sx, y - .015, z - .028, .056, .056, .028, .012))
    if o < f: f = o; m = SOLE
    q = min(math.hypot(math.hypot(x, y + .13) - .068, z - .012) - .010, math.hypot(math.hypot(x, y - .015) - .058, z - .012) - .010)
    if q < f: f = q; m = MAG
    return f, m
@njit(fastmath=True)
def hnd(x, y, z, H):
    """hand.py, with a bubble round it"""
    b = ln(x - H[-3], y - H[-2], z - H[-1]) - .17
    if b > .05: return b, 0
    return HN.hand(x, y, z, H)
def hold(at, f, n, shape, right, **k):
    p = HN.pose(at=at, f=f, n=n, shape=shape, right=right, **k); f = np.array(f, float); return np.concatenate([p, np.array(at) + .08 * f / np.linalg.norm(f)])
def tables(R, own=()):
    n = max(R) + 1; RAMP = np.zeros((n, 9), np.int64); NR = np.full(n, 2, np.int64); OWN = np.zeros(n, np.int64)
    for m, r in R.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
    for m in own: OWN[m] = 1
    return RAMP, NR, OWN
def project(cam, p, w, h):
    v = np.asarray(p, float) - cam.eye; q = np.stack([v @ cam.r, v @ cam.u, v @ cam.f], -1); s = w * cam.mm / 36 / q[..., 2:3]; return np.concatenate([w / 2 + q[..., :1] * s, h / 2 - q[..., 1:2] * s], -1), q[..., 2]
def over(img, a, reg): img[:] = img * (1 - a[..., None]) + burin.LIN[reg] * a[..., None]
def tube(img, Z, cam, pts, rad, reg, ss):
    """a cord or a line in the air, hidden by what is before it"""
    h, w = Z.shape; q, d = project(cam, np.asarray(pts), w, h); a = np.zeros((h, w), np.uint8)
    for i in range(len(q) - 1):
        c = ((q[i] + q[i + 1]) / 2).astype(int)
        if 0 <= c[0] < w and 0 <= c[1] < h and Z[c[1], c[0]] < np.linalg.norm(np.asarray(pts[i]) - cam.eye) - .012: continue
        cv2.line(a, tuple(int(v * 16) for v in q[i]), tuple(int(v * 16) for v in q[i + 1]), 255, max(1, round(rad * 2 * w * cam.mm / 36 / d[i])), cv2.LINE_AA, 4)
    over(img, a.astype(np.float32) / 255, reg)
def spline(p, n=60):
    from scipy.interpolate import CubicSpline
    p = np.asarray(p, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return CubicSpline(t, p)(np.linspace(0, t[-1], n))
def save(img, ss, name, small):
    o = burin.down(img, ss); p = OUT / (('wip_' if small else '') + name); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), o[..., ::-1])
    hh = 112; t = cv2.resize(o, (200, hh), interpolation=cv2.INTER_AREA); print(p, 'black %.0f%%' % (100 * np.isin(np.argmin(((o[::4, ::4, None].astype(float) / 255 - burin.SRGB) ** 2).sum(-1), -1), (0, 1)).mean()))
    return t
