"""The Pastor, for everybody's shots: the man of saga/plate_pastor.py (the plate Ellie kept), out of his boat. He, his sun, and his small flat shape are three separate things.

    import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'host')); import pastor

HIM, AS A LAYER (the same kind of layer as cast.person gives: .img linear, .M, .Z, .ss; compose with cast.over or pastor.over, burin.down last)
    P = pastor.pose(at=(0, 0, 0), yaw=180)                      yaw 0 faces +y, turning to his left with + (the house rule); 180 looks at a camera that looks along +y
    L = pastor.layer(cam, W, H, P, lights=[burin.light(...)])   cam: burin.Cam, or its row(), or a row with shifted film. No lights: a cold one from the upper left and a thin edge from behind
    ramps=pastor.MEMORY (0 1 8 9 A D: no violet) | pastor.NIGHT (violet: Kaledathela)
HIM, IN YOUR OWN SCENE (inside numba; do not put cache=True on what calls it)
    d, m = pastor.man(x, y, z, P)      m: COAT HAT COLLAR SLIT STAFF GLOVE FACE BAND = 0..7, add your own offset       f = pastor.man_phase(x, y, z, nx, ny, nz, m, P)
pose(...)
    open=1.              the two red slits: 0 there is nothing under the hat .. 1. They open from a line. look=(turn, nod, tilt) degrees: to his left +, up +
    right=, left=        what each arm does: None hangs at his side | a point of the world: his glove lies on it from behind, palm down, fingers over the front (a shoulder) |
                         dict(at=, f=, n=, shape=...) as for hand.pose, with elbow=(x, y, z) the way the elbow points | False: no arm at all (draw your own)
                         onto=dict(out=(0, -.5, 1), along=(0, -1, -.4)): which way the surface he lays his glove on looks, and where the fingers point
    staff=dict(at=(.52, -.22), lift=0., top=3.24, grip=1.40, hand='left')      the red cross; at: beside him, in his own axes (x his left, y behind him). lift: the foot is off the ground
    bust=True            leaves out everything below his waist (cheaper, for close shots)
He is 2.03 m to the brim, .86 across it; eyes at 1.945, middle of the collar at 1.765, shoulders at 1.58 and .64 wide.  pastor.EYES, .COLLARAT, .BRIM are those points for a man at the origin.

HIS SUN, drawn flat on the page (before burin.down; every size in widths of the frame, so W * ss does not matter)
    pastor.sun(img, Z, c=(.50, .36), r=.17)                     disc, thin ring, ruled rays long and short. c: centre, fractions of W and H. r: the disc. Only where Z > far (default: where nothing stands)
    n=96 rays all round, long=1.52, short=.79 (in radii, from 1.29 r out), grow=1. how far the rays have come out, disc=1., cross=0. (his cross inside the disc, for when the sun is small in a sky), reg=10
    defaults: those of the plate, a little longer. clock.SUN is (cx, cy, r) for M4 and P2.
HIS SMALL FLAT SHAPE, for a reflection (hat, head, shoulders; the disc is yours)
    a = pastor.small(u, v, px)                                   numpy or numba, any shape: 1 inside .. 0 outside. The disc is u * u + v * v < 1, v up; px: one sample in the same units (soft edge)
    s = pastor.slits(u, v, px)                                   the same for the two red slits (they are 2 px high at least). At a disc of 12 px and more they can be seen; leave them out below
    pastor.disc(img, x, y, r)                                    all of it, in samples, into a linear image: white disc, black hat, red slits"""
import sys, math, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hkit import *
import hand as HD
COAT, HAT, COLLAR, SLIT, STAFF, GLOVE, FACE, BAND = range(8)
EYES, COLLARAT, BRIM = (0, -.11, 1.945), (0, -.08, 1.765), (.43, 2.03)
HR, HL, NP = 60, 60 + HD.N, 60 + 2 * HD.N
MEMORY = {COAT: [0, 0, 1, 1, 8, 9], HAT: [0, 0, 1, 8, 9], COLLAR: [8, 10, 10], SLIT: [13, 13], STAFF: [13, 13, 13], GLOVE: [0, 0, 1, 8, 9], FACE: [0, 0, 1, 1, 8], BAND: [0, 0, 1]}
NIGHT = {COAT: [0, 1, 2, 8, 9], HAT: [0, 1, 2, 8, 9], COLLAR: [8, 10, 10], SLIT: [13, 13], STAFF: [13, 13, 13], GLOVE: [0, 0, 1, 2, 8, 9], FACE: [0, 1, 2, 2, 8], BAND: [0, 0, 1]}
def _v(a): return np.asarray(a, float)
def _unit(v): v = _v(v); return v / (np.linalg.norm(v) + 1e-12)
def _bend(a, b, l1, l2, pole):
    d = b - a; L = np.linalg.norm(d); u = d / (L + 1e-9); L = min(L, (l1 + l2) * .998); b = a + u * L; x = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = math.sqrt(max(l1 * l1 - x * x, 0)); p = _v(pole); p = p - u * (p @ u); return a + u * x + _unit(p) * h, b
def pose(at=(0, 0, 0), yaw=180., look=(0, 0, 0), open=1., right=None, left=None, staff=None, scale=1., bust=False, onto=None, elbowr=None, elbowl=None, shrug=0., px=0.):
    P = np.zeros(NP); a = math.radians(yaw - 180); c, s = math.cos(a), math.sin(a); at = _v(at); P[0:3] = at; P[3:6] = c, s, scale; R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]])                 # world -> his axes: he faces -y, x is his left
    toin = lambda p: R @ (_v(p) - at) / scale; turn = lambda v: R @ _v(v)
    ya, ni, ti = (math.radians(q) for q in look); F = np.array([math.sin(ya) * math.cos(ni), -math.cos(ya) * math.cos(ni), math.sin(ni)]); X = np.array([math.cos(ya), math.sin(ya), 0.]); U = np.cross(F, X); U = U if U[2] > 0 else -U
    X, U = X * math.cos(ti) + U * math.sin(ti), U * math.cos(ti) - X * math.sin(ti); piv = np.array([0., .02, 1.80]); P[6:9] = piv + X * 0 - F * .03 * 0 + U * .13 + F * .03; P[9:12] = X; P[12:15] = F; P[15:18] = U; P[18] = open; P[19] = px; P[45] = 1. if bust else 0.
    st = None
    if staff is not None:
        st = dict(at=(.52, -.22), lift=0., top=3.24, grip=1.40, hand='left'); st.update(staff); P[38] = 1; P[39:41] = st['at']; P[41] = st['lift']; P[42] = st['top'] + st['lift']
    for k, (what, sg, el) in enumerate(((right, -1., elbowr), (left, 1., elbowl))):
        o = 20 + 9 * k; sh = np.array([sg * .262, .0, 1.575 + shrug]); R_ = sg < 0; h = HR if R_ else HL; P[43 + k] = 1
        if what is False: P[43 + k] = 0; continue
        if st is not None and (st['hand'] == 'right') == R_ and what is None:
            g = np.array([*st['at'], st['grip'] + st['lift']]); kw = HD.on_bar(g, (0, 0, 1.), (-sg * .80, -.60, 0), r=.017, right=R_); pole = _v(el) if el is not None else np.array([sg * 1.0, .3, -.55])
        elif what is None: kw = dict(at=np.array([sg * .395, -.035, 1.005]), f=np.array([sg * .04, -.12, -1.]), n=np.array([-sg * 1., .15, 0.]), shape=HD.RELAXED, right=R_); pole = _v(el) if el is not None else np.array([sg * .8, .7, 0.])
        elif isinstance(what, dict):
            kw = dict(what); pole = turn(kw.pop('elbow', (sg, .4, -.6))) if el is None else _v(el); kw['at'] = toin(kw['at']); kw['f'] = turn(kw['f']); kw['n'] = turn(kw['n']); kw.setdefault('right', R_)
        else:                                                                                              # a glove laid on something from behind
            q = toin(what); on = dict(out=(0, -.35, 1.), along=(-sg * .22, -1., -.42)); on.update(onto or {}); out = _unit(on['out']); f = _v(on['along']); f = _unit(f - out * (f @ out))
            kw = dict(at=q - f * .062 + out * .020, f=f, n=-out, shape=on.get('shape') or HD.shape((7, 1, -5, -12), ((26, 24, 14), (30, 26, 14), (30, 26, 15), (28, 26, 16)), (44, 24, 30, 10, 12)), right=R_); pole = _v(el) if el is not None else np.array([sg * .75, .45, -1.])
        kw.setdefault('thick', 1.22); kw.setdefault('scale', 1.14); e, w = _bend(sh, _v(kw['at']), .345, .315, pole); kw['at'] = w; kw['fore'] = e - w; P[o:o + 3] = sh; P[o + 3:o + 6] = e; P[o + 6:o + 9] = w; P[h:h + HD.N] = HD.pose(**kw)
    return P
def joint(P, name):
    """shoulderr elbowr wristr shoulderl elbowl wristl head staff (its top) -> a point of the world"""
    i = dict(shoulderr=20, elbowr=23, wristr=26, shoulderl=29, elbowl=32, wristl=35, head=6).get(name); p = P[i:i + 3] if i else np.array([P[39], P[40], P[42]]); c, s = P[3], P[4]; return P[:3] + P[5] * np.array([p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]])

@njit(fastmath=True)
def _head(x, y, z, P):
    """hat, face, slits: in the head's own axes, metres; the middle of the head is the origin, y forward"""
    r = math.hypot(x, y); d = 1e9; m = FACE
    if r < .30:
        t = ell(x, y - .002, z - .012, .097, .116, .150); t = smin(t, ell(x, y - .012, z + .085, .066, .082, .090), .05); d = t
        if y > 0 and P[18] > .02:
            a = abs(x); h = max(.0050 * P[18], (.80 * P[19] if P[18] > .5 else 0.)); u = (a - .041) / .027
            if abs(u) < 1 and abs(z - .016) < h * (1 - .45 * clamp(u, 0., 1.) ** 2) and a - .6 * (z - .016) > .013: m = SLIT
    zb = .098 + .055 * (x / .43) ** 2 - .012 * (y / .43) ** 2; q = (r - .43); t = math.hypot(max(q + .006, 0.), max(abs(z - zb) - .0035 - .010 * clamp(-q / .30, 0., 1.), 0.)) - .0050
    t = max(t, q - .003) * .85 if q < .05 else math.hypot(q, max(abs(z - zb) - .01, 0.)) * .85
    if t < d: d = t; m = HAT
    rc = .140 - .10 * (z - .10) * .35; t = smax(max(r - rc, abs(z - .165) - .082), -(ln(x, y * .62, z - .305) - .072), .03) * .95
    if t < d: d = t; m = BAND if .106 < z < .138 else HAT
    return d, m
@njit(fastmath=True)
def man(x, y, z, P):
    x -= P[0]; y -= P[1]; z = (z - P[2]) / P[5]; x, y = (x * P[3] + y * P[4]) / P[5], (-x * P[4] + y * P[3]) / P[5]; sc = P[5]; m = COAT
    far = cap(x, y, z, 0., -.06, .4, 0., -.06, 2.0, .58, .48)
    if P[38] > 0:
        sx, sy = x - P[39], y - P[40]; q = max(math.hypot(sx, sy) - .24, max(z - P[42] - .05, P[41] - z));
        if min(q, far) > .35: return min(q, far) * sc, COAT
    elif far > .35: return far * sc, COAT
    d = 1e9
    # ---- the coat: a column that widens, smooth in the shoulders, a few deep folds below the waist
    if P[45] < .5 or z > .85:
        a = math.atan2(x, -y); k = clamp((1.42 - z) / .9, 0., 1.); f = (.020 * math.sin(a * 7 + .7 * math.sin(z * 1.7)) + .010 * math.sin(a * 13 + 1.3)) * k
        t = cap(x, y, z, 0., .02, 1.50, 0., .05, .24, .155, .355) + f; t = smin(t, cap(x, y, z, 0., .06, .3, 0., .06, -.2, .36, .40), .05) + 0.; t = max(t, .035 - z)
        t = smin(t, ell(x, y - .015, z - 1.585, .305, .150, .135), .11)
    else: t = 1.0
    if P[45] > .5: t = max(t, .95 - z)
    for k in range(2):
        if P[43 + k] > 0:                                                                                  # a sleeve: full above, straight below, cut square at the wrist
            o = 20 + 9 * k; q = cap(x, y, z, P[o], P[o + 1], P[o + 2], P[o + 3], P[o + 4], P[o + 5], .098, .092); wx, wy, wz = P[o + 6], P[o + 7], P[o + 8]; ex, ey, ez = P[o + 3], P[o + 4], P[o + 5]; L = ln(wx - ex, wy - ey, wz - ez) + 1e-6
            u0, u1, u2 = (wx - ex) / L, (wy - ey) / L, (wz - ez) / L; s = (x - wx) * u0 + (y - wy) * u1 + (z - wz) * u2; e = cap(x, y, z, ex, ey, ez, wx + u0 * .03, wy + u1 * .03, wz + u2 * .03, .090, .064); e = smax(e, s - .004, .012); e = max(e, -max(ln(x - wx + u0 * clamp(-s, 0., .06), y - wy + u1 * clamp(-s, 0., .06), z - wz + u2 * clamp(-s, 0., .06)) - .052, -s - .05))
            q = smin(q, e, .035); t = smin(t, q, .045)
    t *= .86
    if t < d: d = t; m = COAT
    # ---- the collar: a white band, and the black one that stands round it, open in front
    if z > 1.55 and z < 2.0 and math.hypot(x, y) < .3:
        r = math.hypot(x, y - .004); t = max(abs(r - .080) - .008, abs(z - 1.734) - .021) * .9
        if t < d: d = t; m = COLLAR
        t = cap(x, y, z, 0., .01, 1.62, 0., .0, 1.84, .074, .068)
        if t < d: d = t; m = FACE
        a = abs(x); top = 1.835 - .060 * clamp((-y + .02) / .11, 0., 1.); rc = .099 - .06 * (z - 1.76) + .30 * max(1.725 - z, 0.); t = max(abs(r - rc) - .0080, max(z - top, 1.60 - z)); t = max(t, -max(y + .02, a - .047 - .42 * (z - 1.735))) * .8
        if t < d: d = t; m = COAT
    # ---- hat and head
    hx, hy, hz = x - P[6], y - P[7], z - P[8]; q = ln(hx, hy, hz - .06) - .47
    if q < d:
        if q > .06: d = q
        else:
            t, mm = _head(hx * P[9] + hy * P[10] + hz * P[11], hx * P[12] + hy * P[13] + hz * P[14], hx * P[15] + hy * P[16] + hz * P[17], P)
            if t < d: d = t; m = mm
    # ---- gloves
    for k in range(2):
        if P[43 + k] > 0:
            o = 26 + 9 * k; q = ln(x - P[o], y - P[o + 1], z - P[o + 2]) - .27
            if q < d:
                if q > .05: d = q
                else:
                    t = HD.hand(x, y, z, P[HR + k * HD.N:HR + (k + 1) * HD.N])[0] - .0012
                    if t < d: d = t; m = GLOVE
    if P[38] > 0:
        sx, sy = x - P[39], y - P[40]; top = P[42]; t = min(cyl(sx, sy, z - (P[41] + top) * .5, .0165, (top - P[41]) * .5, .004), min(box(sx, sy, z - top + .34, .027, .018, .34, .004), box(sx, sy, z - top + .25, .19, .018, .027, .004)))
        if t < d: d = t; m = STAFF
    return d * sc, m
@njit(fastmath=True)
def man_phase(x, y, z, nx, ny, nz, m, P):
    x -= P[0]; y -= P[1]; z = (z - P[2]) / P[5]; x, y = (x * P[3] + y * P[4]) / P[5], (-x * P[4] + y * P[3]) / P[5]
    if m == GLOVE:
        k = 0 if ln(x - P[26], y - P[27], z - P[28]) < ln(x - P[35], y - P[36], z - P[37]) or P[44] <= 0 else 1; k = 1 if P[43] <= 0 else k; q = P[HR + k * HD.N:HR + (k + 1) * HD.N]; return HD.hand_phase(x, y, z, nx, ny, nz, 0, q)
    if m in (HAT, FACE, SLIT, BAND):
        hx, hy, hz = x - P[6], y - P[7], z - P[8]; a, b, c = hx * P[9] + hy * P[10] + hz * P[11], hx * P[12] + hy * P[13] + hz * P[14], hx * P[15] + hy * P[16] + hz * P[17]
        if m == HAT: r = math.hypot(a, b); return r * 130 if r > .15 else c * 150 + r * 40
        return (c + .25 * b * 0 + .35 * abs(a)) * 150
    if m == COLLAR: return x * 160
    if m == STAFF: return z * 40
    best = 1e9; arm = 0.                                                                                   # on a sleeve the line goes round the sleeve
    for k in range(2):
        if P[43 + k] > 0:
            o = 20 + 9 * k
            for j in (0, 3):
                ax, ay, az, bx, by, bz = P[o + j], P[o + j + 1], P[o + j + 2], P[o + j + 3], P[o + j + 4], P[o + j + 5]; ux, uy, uz = bx - ax, by - ay, bz - az; L2 = ux * ux + uy * uy + uz * uz + 1e-9; t = ((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / L2; c = clamp(t, 0., 1.); q = ln(x - ax - ux * c, y - ay - uy * c, z - az - uz * c)
                if q < best: best = q; arm = (t * math.sqrt(L2) + (.345 if j else 0.)) * -1.
    body = z + .022 * math.sin(math.atan2(x, -y) * 7)
    if best < .125 and (abs(x) > .27 or y < -.20): return (1.575 + arm) * 62 + .8
    return body * 62
def layer(cam, W, H, P, lights=None, ramps=MEMORY, ss=2, amb=.10, pitch=6.5, levels=None, far=80., **kw):
    C = np.asarray(cam.row() if hasattr(cam, 'row') else cam, float); P = P.copy(); P[19] = np.linalg.norm(joint(P, 'head') - C[:3]) / C[12] / W / P[5] if P[19] == 0 else P[19]
    if lights is None: lights = [light(0, (-.55, -.75, .45), .62, 10), light(0, (.55, .84, .20), .9, 10), light(0, (-.60, .80, .20), .9, 10)]
    S = see(man, man_phase, W, H, C, P, lights, ss=ss, far=far, **kw); T = S.tone(levels, amb); T[S.M == COLLAR] = np.maximum(T[S.M == COLLAR], .5) if 'dim' not in kw else T[S.M == COLLAR]; L = S.cut(ramps, T, pitch); L.S = S; L.P = P; return L

# ------------------------------------------------------------------ his sun
RINGAT, RAYFROM = 1.155, 1.29
@njit(parallel=True, fastmath=True, cache=True)
def _sun(img, Z, x, y, r, n, long, short, duty, grow, disc, cross, far, c0, c1, c2, d0, d1, d2):
    h, w = Z.shape; R0 = RAYFROM * r
    for j in prange(h):
        for i in range(w):
            if Z[j, i] < far: continue
            X, Y = i + .5 - x, j + .5 - y; R = math.hypot(X, Y); a = 0.
            if R < r * 1.3: a = max(clamp(r - R + .5, 0., 1.) * disc, clamp(.0100 * r + .5 - abs(R - RINGAT * r), 0., 1.) * min(1., grow * 4))
            if R > R0 - 1:
                v = (math.atan2(Y, X) / 6.283185307 + .25) * n + .5; k = math.floor(v); L = (long if int(k) % 2 == 0 else short) * grow
                if L > 0:
                    wd = duty * clamp(1 - (R / r - RAYFROM) / L, 0., 1.); q = (wd - abs(v - k - .5)) * 6.283185307 * R / n
                    if wd > 0: a = max(a, clamp(q + .5, 0., 1.) * clamp(R - R0 + .5, 0., 1.))
            if a > 0: img[j, i, 0] = img[j, i, 0] * (1 - a) + c0 * a; img[j, i, 1] = img[j, i, 1] * (1 - a) + c1 * a; img[j, i, 2] = img[j, i, 2] * (1 - a) + c2 * a
            if cross > 0 and R < r:
                X /= r; Y /= -r; q = min(max(abs(X) - .095, abs(Y) - .74), max(abs(Y - .27) - .095, abs(X) - .45)); a = clamp(.5 - q * r, 0., 1.) * cross; img[j, i, 0] = img[j, i, 0] * (1 - a) + d0 * a; img[j, i, 1] = img[j, i, 1] * (1 - a) + d1 * a; img[j, i, 2] = img[j, i, 2] * (1 - a) + d2 * a
def sun(img, Z=None, c=(.50, .36), r=.17, n=96, long=1.52, short=.79, duty=.30, grow=1., disc=1., cross=0., far=1e8, reg=10):
    h, w = img.shape[:2]; Z = np.full((h, w), 1e9, np.float32) if Z is None else Z; _sun(img, Z, c[0] * w, c[1] * h, r * w, n, long, short, duty, grow, disc, cross, far, *[float(q) for q in LIN[reg]], *[float(q) for q in LIN[13]]); return img
def sun_field(u, v, n=96, long=1.52, short=.79, duty=.30):
    """the same sun as numbers, for a light of your own: u, v in radii from its middle -> 1 white, 0 not (hard edges)"""
    R = np.hypot(u, v); q = (np.arctan2(-v, u) / 6.283185307 + .25) * n + .5; k = np.floor(q); L = np.where(k.astype(int) % 2 == 0, long, short); wd = duty * np.clip(1 - (R - RAYFROM) / L, 0, 1); return ((R < 1) | (abs(R - RINGAT) < .012) | ((R > RAYFROM) & (abs(q - k - .5) < wd))) * 1.

# ------------------------------------------------------------------ his small flat shape. Units: radii of the disc; v up; the eyes are at v = .02
def _el(x, y, a, b): k = np.sqrt((x / a) ** 2 + (y / b) ** 2); return k * (k - 1) / (np.sqrt((x / (a * a)) ** 2 + (y / (b * b)) ** 2) + 1e-9)
def small(u, v, px=.02):
    """hat, head, collar gap left out, shoulders -> 1 inside .. 0 outside"""
    u, v = np.asarray(u, float), np.asarray(v, float); a = np.abs(u); d = _el(u, v - .205 - .06 * (u / .62) ** 2, .62, .062)                                    # the brim
    d = np.minimum(d, np.maximum(a - .205 + .04 * (v - .2), np.abs(v - .33) - .125)); d = np.minimum(d, _el(u, v - .02, .150, .235)); d = np.minimum(d, np.maximum(a - .105, np.abs(v + .22) - .15))      # crown, face, neck
    s = np.clip((-.24 - v) / .40, 0, 1); d = np.minimum(d, np.maximum((a - (.12 + .50 * np.sqrt(s) + .16 * np.maximum(-.6 - v, 0))) * .75, v + .24)); return np.clip(.5 - d / px, 0, 1)
def slits(u, v, px=.02):
    a = np.abs(np.asarray(u, float)); h = max(.014, px); return np.clip(.5 - np.maximum(np.abs(a - .062) - max(.040, px), np.abs(np.asarray(v, float) - .035) - h) / px, 0, 1)
def disc(img, x, y, r, hat=1., red=True):
    h, w = img.shape[:2]; j0, j1, i0, i1 = max(int(y - r - 2), 0), min(int(y + r + 3), h), max(int(x - r - 2), 0), min(int(x + r + 3), w)
    if j1 <= j0 or i1 <= i0: return img
    j, i = np.mgrid[j0:j1, i0:i1]; u, v = (i + .5 - x) / r, -(j + .5 - y) / r; e = np.clip((1 - np.hypot(u, v)) * r + .5, 0, 1); q = img[j0:j1, i0:i1]
    for k, reg in ((e, 10), (e * small(u, v, 1 / r) * hat, 0)) + (((e * slits(u, v, 1 / r) * hat, 13),) if red else ()): q[...] = q * (1 - k[..., None]) + LIN[reg] * k[..., None]
    return img
if __name__ == '__main__':
    import time; W = int(sys.argv[1]) if len(sys.argv) > 1 else 640; H = W * 9 // 16; out = ROOT / 'out/shift/wip/host'; t = time.time()
    P = pose(right=(-.20, -.36, 1.45), staff={}); ims = []
    for eye, at, mm in (((-.6, -7, 1.0), (0, 0, 1.55), 45), ((-.25, -3.4, 1.55), (.0, 0, 1.72), 62), ((0, -2.2, 1.70), (0, 0, 1.93), 90)):
        L = layer(Cam(eye, at, mm), W, H, P); im = L.img.copy(); im[L.M < 0] = LIN[1]; sun(im, L.Z, (.5, .42), .19); ims.append(burin.down(im, L.ss)); print('%.1f s' % (time.time() - t))
    save(out / 'pastor.png', np.vstack(ims))
