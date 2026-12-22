"""Patterns. Everything in metres, laid out in the easy pose."""
from cloth import *
from figure import *
TROUSER, JACKET, SLEEVER, SLEEVEL, SCARF, HOOD, BLANKET, KNOT, VEST = range(9)
def sm(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def ring(cols): return np.linspace(0, 1, cols)
def trousers(g, P, waist=1.105, rise=.285, inseam=.86, thigh=.68, knee=.60, hem=.54, hipw=1.02, waistw=.84, h=.0145, bend=1.):
    """two legs, each one piece: above the crotch the pieces are sewn to each other, below it each to itself"""
    ru, rd = int(round(rise / h)), int(round(inseam / h)); R = ru + rd + 1; C = int(round(thigh / h)) + 1; v = np.arange(R) * h; c = ring(C); out = []
    vr = np.clip(v / rise, 0, 1); lo = np.clip((v - rise) / inseam, 0, 1); w = np.where(v <= rise, (waistw + (hipw - waistw) * sm(0, .55, vr)) / 2 + (thigh - hipw / 2) * sm(.6, 1., vr), np.interp(lo, [0, .45, 1], [thigh, knee, hem]))
    u = (c[None] - .5) * w[:, None]; vv = np.repeat(v[:, None], C, 1); vv = vv + .035 * (1 - vr[:, None]) * np.cos(np.pi * c)[None] * .5                                          # the back is cut higher than the front
    for s, hip, kn, an in ((-1, HIPR, KNR, ANR), (1, HIPL, KNL, ANL)):
        a, k, f = P[hip:hip + 3], P[kn:kn + 3], P[an:an + 3]; pc = P[PEL:PEL + 3]; X = np.zeros((R, C, 3))
        for r in range(R):
            z = waist - v[r]; ph = math.pi * c; wa = w[r] / math.pi; E = np.column_stack([s * wa * 1.10 * np.sin(ph), pc[1] - wa * .86 * np.cos(ph), np.full(C, z)])
            q = a + (k - a) * (a[2] - z) / (a[2] - k[2]) if z > k[2] else k + (f - k) * min((k[2] - z) / (k[2] - f[2]), 1.2); rad = w[r] / (2 * math.pi) * .98; th = 2 * math.pi * c; dx = -np.cos(th) * rad; dx = np.maximum(dx, -(abs(q[0]) - .005))
            L = np.column_stack([q[0] + s * dx, q[1] - np.sin(th) * rad, np.full(C, z)]); t = sm(rise - .11, rise + .02, v[r]); X[r] = E * (1 - t) + L * t
        out.append(g.sheet(u, vv, X, TROUSER, 0, bend=bend, fric=.55, flip=s < 0))
    A, B = out
    for I in out: g.weld(I[ru:, 0], I[ru:, -1])
    g.weld(A[:ru + 1, 0], B[:ru + 1, 0]); g.weld(A[:ru + 1, -1], B[:ru + 1, -1]); g.pin(np.r_[A[0], B[0]], 'pelvis'); return out
def jacket(g, P, length=.66, half=.285, sh=.245, hemh=.28, arm=.25, neck=.088, sleeve=.56, bicep=.47, cuff=.27, h=.0145, bend=1., gap=None, turn=0., sleeves=(1, 1), scoop=.075, lapel=.0, drop=.0, short=(1., 1.), part=JACKET, fric=.6, hang=False):
    """a front, a back, and two sleeves set in low. gap: how far short of meeting the front is cut (None: closed). turn: so much of the cuff is folded back. short: how much of each sleeve is there"""
    A = int(round(arm / h)); R = int(round(length / h)) + 1; C = 2 * int(round(half / h)) + 1; v = np.arange(R) * h; c = np.linspace(-1, 1, C); w = np.interp(v, [0, arm, length], [sh, half, hemh]); w[:A + 1] = sh + (half - sh) * sm(0, 1, v[:A + 1] / arm) 
    u = c[None] * w[:, None]; vv = np.repeat(v[:, None], C, 1) + np.abs(u) * .34 * (1 - sm(0, .30, v))[:, None]; o = P[W0:W0 + 3]; top = P[C7 + 2] + .075 - drop; I = []
    for s in (-1, 1):                                                                                                                                              # front, back
        def place(u, vv):
            X = np.zeros((*u.shape, 3)); cc = u / w[:, None]
            for r in range(R):
                a = 2 * w[r] / math.pi * 1.12; k = sm(-.02, .16, v[r]); ph = cc[r] * math.pi / 2; x = (a * np.sin(ph)) * k + u[r] * (1 - k); y = s * a * .74 * np.cos(ph) * k + s * .004; X[r] = np.column_stack([o[0] + x, o[1] + .01 + y, top - vv[r]])
            return X
        if s < 0 and gap is not None:                                                                                                                              # a front in two halves that do not meet
            m = C // 2 + 1; k = 1 - gap * sm(0, .12, v)[:, None] ; ul = -w[:, None] + (u[:, :m] + w[:, None]) * k; ur = w[:, None] - (w[:, None] - u[:, m - 1:]) * k; sl = np.repeat(v[:, None], C, 1) + np.abs(u) * .34 * (1 - sm(0, .30, v))[:, None]; parts = []
            for uu, vq in ((ul, sl[:, :m]), (ur, sl[:, m - 1:])): X = place(uu, vq); X[:, :, 1] -= .02; parts.append(g.sheet(uu, vq, X, part, 1, keep=(uu / neck) ** 2 + (vq / scoop) ** 2 > 1, bend=bend, fric=fric))
            I.append(np.concatenate([parts[0], parts[1][:, 1:]], 1)); continue
        keep = (u / neck) ** 2 + (vv / (scoop if s < 0 else .022)) ** 2 > 1; I.append(g.sheet(u, vv, place(u, vv), part, 1, keep=keep, bend=bend, fric=fric, flip=s > 0))
    F, B = I
    if hang: g.pin(B[:2][(np.abs(u[:2]) > neck * .8) & (np.abs(u[:2]) < neck + .05)], 'chest')                                                                        # heavy: it sits where it was put on
    F, B = I; ok = np.abs(u[0]) > neck; g.weld(F[0][ok], B[0][ok]); g.weld(F[A:, 0], B[A:, 0]); g.weld(F[A:, -1], B[A:, -1]); S = []
    for s, col, shj, el, wr, slv, on, fr_ in ((-1, 0, SHR, ELR, WRR, SLEEVER, sleeves[0], short[0]), (1, -1, SHL, ELL, WRL, SLEEVEL, sleeves[1], short[1])):
        if not on: S.append(None); continue
        N = 2 * A; Rs = int(round(sleeve * fr_ / h)) + 1; vs = np.arange(Rs) * h; cu = np.interp(fr_, [0, 1], [bicep, cuff]); ws = np.interp(vs / vs[-1], [0, .12, .55, 1.], [arm * 2, bicep, (bicep + cu) / 2 * .97, cu]); us = (np.arange(N)[None] / N - .5) * ws[:, None]
        a, e, q = P[shj:shj + 3], P[el:el + 3], P[wr:wr + 3]; d = unit(q - a); up = unit(np.cross(np.cross(d, V(0, 0, 1)), d)); fr = V(0, -1, 0); st = V(o[0] + s * sh, a[1], a[2]) ; X = np.zeros((Rs, N, 3)); th = 2 * math.pi * np.arange(N) / N
        for r in range(Rs): cen = a + d * (.07 + vs[r]); rad = ws[r] / 2 / math.pi; X[r] = cen + np.cos(th)[:, None] * rad * up + np.sin(th)[:, None] * rad * fr
        J_ = g.sheet(us, np.repeat(vs[:, None], N, 1), X, slv, 1, cyc=True, bend=bend, fric=.5, flip=s > 0); g.weld(J_[0], np.r_[F[:A + 1, col], B[A - 1:0:-1, col]]); S.append(J_)
        if turn > 0:                                                                                                                                               # the cuff turned back: the same cloth, going up again outside
            Rt = int(round(turn / h)) + 1; vt = vs[-1] + np.arange(Rt) * h; Xt = np.array([X[-1 - r] + (X[-1 - r] - X[-1 - r].mean(0)) * (.10 + .10 * min(r, 2)) for r in range(Rt)]); wt = ws[-1] * (1 + .06 * np.minimum(np.arange(Rt), 2)); ut = (np.arange(N)[None] / N - .5) * wt[:, None]
            T_ = g.sheet(ut, np.repeat(vt[:, None], N, 1), Xt, slv, 1, cyc=True, bend=bend, fric=.5, flip=s < 0); g.weld(T_[0], J_[-1]); g.link(T_[-1], J_[-Rt], .014, 1e-6)
    return F, B, S
def cowl(g, P, circ=.74, tall=.34, folds=3, h=.0135, bend=.5, fric=.7, part=SCARF, drop=.15, up=.085, fwd=-.035, tilt=.035, long=False, shear=.3, pinned=False, lean=0., yaw=0.):
    """a long tube of soft cloth, already pushed down over the head: it can only stand in folds"""
    C = int(round(circ / h)); R = int(round(tall / h)) + 1; v = np.arange(R) * h; th = 2 * math.pi * np.arange(C) / C; o = P[C7:C7 + 3]; X = np.zeros((R, C, 3)); u = np.repeat((np.arange(C) / C * circ)[None], R, 0)
    for r in range(R):
        t = r / (R - 1); rad = circ / 2 / math.pi * (1 + .16 * math.sin(2 * math.pi * folds * t)) ; X[r] = np.column_stack([o[0] + rad * np.sin(th), o[1] + fwd - rad * np.cos(th), o[2] + up - drop * t - tilt * np.cos(th)])
    X = (X - o) @ rot(yaw, lean, 0).T + o
    I = g.sheet(u, np.repeat(v[:, None], C, 1), X, part, 2 + (lean != 0), cyc=True, bend=bend, fric=fric, long=long, shear=shear)
    if pinned: g.pin(I[-1], 'chest')
    return I

def tail(g, P, wide=.17, long_=.62, at=(.075, -.150, .30), h=.0135, bend=.3, part=SCARF, lean=0.):
    """the end of the scarf, hanging down in front. at: in the chest's axes"""
    C = int(round(wide / h)) + 1; R = int(round(long_ / h)) + 1; o = P[W0:W0 + 3]; u, v = np.meshgrid((np.arange(C) - (C - 1) / 2) * h, np.arange(R) * h); X = np.zeros((R, C, 3)); sq = .45 + .55 * sm(0, .15, v)
    X[..., 0] = o[0] + at[0] + u * sq + lean * v; X[..., 1] = o[1] + at[1] - .012 * np.cos(u / wide * 9) * (1 - sm(0, .3, v)); X[..., 2] = o[2] + at[2] - v; I = g.sheet(u, v, X, part, 2, bend=bend, fric=.5); g.pin(I[0], 'chest'); return I
def tied(g, P, waist=1.075, wide=1.02, long_=.56, h=.014, bend=.9, wrap=.66, knot=(.03, -.150), strips=((-.035, .40), (.05, .46))):
    """a jacket tied round the waist by its own sleeves: a skirt of cloth behind, open in front, and two sleeve ends hanging from the knot"""
    C = int(round(wide / h)) + 1; R = int(round(long_ / h)) + 1; c = np.linspace(-1, 1, C); v = np.arange(R) * h; X = np.zeros((R, C, 3)); w = np.interp(v, [0, .3, long_], [wide * .80, wide, wide]); u = c[None] * w[:, None] / 2; pc = P[PEL:PEL + 3]
    for r in range(R): k = .150 + .045 * sm(0, .15, v[r]); ph = c * math.pi * wrap; rip = 1 + .05 * np.cos(c * 22) ; X[r] = np.column_stack([k * 1.10 * np.sin(ph) * rip, pc[1] + k * .90 * np.cos(ph) * rip, np.full(C, waist - v[r] + .05 * (1 - np.cos(ph)) * .3)])
    I = g.sheet(u, np.repeat(v[:, None], C, 1), X, BLANKET, 1, bend=bend, fric=.5, flip=True); g.pin(I[0], 'pelvis')
    for k, (dx, L) in enumerate(strips):                                                                                                                          # an empty sleeve is flat, and gathered where it is knotted
        Cs = 9; Rs = int(round(L / h)) + 1; vs = np.arange(Rs) * h; us = np.repeat(((np.arange(Cs) - 4) * h)[None], Rs, 0); X = np.zeros((Rs, Cs, 3))
        for r in range(Rs): q = .30 + .55 * sm(0, .12, vs[r]); X[r] = np.column_stack([knot[0] + dx * (.3 + sm(0, .08, vs[r])) + us[r] * q, knot[1] - .012 - .022 * k + .020 * np.cos(us[r] * 95 + k * 2) * (1.15 - q), np.full(Cs, waist - .015 - vs[r])])
        J_ = g.sheet(us, np.repeat(vs[:, None], Cs, 1), X, KNOT, 1, bend=.5, fric=.5); g.pin(J_[0], 'pelvis')
    return I
