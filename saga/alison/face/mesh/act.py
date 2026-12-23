"""act: persons and expressions as numbers on the net of facenet.py, and the picture of one of them.   from act import Face, YOUNG, OLDER, pose"""
import numpy as np, math, cv2
from facenet import *
import facenet as N
PIV = A_([0, -22., -95.])                                            # the head turns about this point in the neck
REST = dict(gaze=None, lid=1., lidlow=0., wide=0., browin=0., browout=0., knit=0., cheek=0., corner=0., stretch=0., part=0., jaw=0., press=0., pout=0., yaw=0., pitch=0., roll=0., drift=0., pupil=1., spark=1., body=0., lift=0., lag=0.)
def pose(**k):
    """every number that moves. One number, or (picture left, picture right). mm unless said: gaze a point in the world; lid 0 shut 1 rest; wide mm the upper lid goes above rest; lidlow mm up; browin, browout mm up;
    knit mm together; cheek 0-1; corner -1..1 (1 a full smile); stretch mm outward; part lips apart mm; jaw degrees; press 0-1; yaw, pitch, roll degrees; drift degrees the eyes stand apart; pupil x; spark 0-1"""
    d = dict(REST); assert not set(k) - set(d), set(k) - set(d); d.update(k); return d
def g(x, z, cx, cz, sx, sz): return np.exp(-((x - cx) / sx) ** 2 - ((z - cz) / sz) ** 2)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Face:
    def __init__(s, who):
        s.w = who; s.top = [0, 0]; s.X0, s.Z0 = P0[:, 0], P0[:, 2]; s.sg = np.sign(s.X0); s.ax = np.abs(s.X0)
        s.P = s.warp(P0.copy()) + s.lm(); s.LB = s.warp(LB.copy()); s.B = s.warp(GB.copy()); s.eye = [s.warp(A_([[e * EYE[0], EYE[1], 0.]]))[0] for e in (-1, 1)]
        s.P0z = s.P[IX['uw0']][2]; s.folds(); s.smear = smear()
    def warp(s, p):
        """proportions: length of the lower face, width of the jaw, fullness of the cheek, width of all"""
        w = s.w; z = p[..., 2].copy(); lo = np.clip(-(z + 44), 0, 66); p[..., 2] = z - w['lower'] * lo; k = ss(-30, -75, z) * ss(-150, -100, z); fr = ss(-10, 40, p[..., 1])
        p[..., 0] *= 1 + w['jaw'] * k + w['cheekw'] * np.exp(-((z + 38) / 22) ** 2); p[..., 1] += w['forehead'] * ss(15, 60, z) * fr; return p
    def lm(s):
        """what this person's landmarks do besides"""
        d = np.zeros_like(P0); w = s.w; x, z, q = s.ax, s.Z0, s.sg
        for (cx, cz, sx, sz), (dx, dy, dz) in w['move']: k = g(x, z, cx, cz, sx, sz) * (P0[:, 1] > 20); d[:, 0] += q * k * dx; d[:, 1] += k * dy; d[:, 2] += k * dz
        for n, (dx, dy, dz) in w['points'].items():
            for e in ('L', 'R', ''):
                if n + e in IX: d[IX[n + e]] += (dx * (1 if e == 'L' else -1 if e else 0), dy, dz)
        return d
    def folds(s):
        """folds and lines: polylines in front view, with how deep each is at rest, in a smile, with the brows up; where in the net they run is found once"""
        s.F = []; gu, gv = GPHI * U, GVV
        for pts, w, rest, act, amt in s.w['folds']:
            for e in (-1, 1):
                p = A_(pts, float); ph, v = inv(p[:, 0] * e, p[:, 1]); q = np.stack([ph * U, v], -1); t = np.linspace(0, len(q) - 1, 40); q = np.stack([CubicSpline(np.arange(len(q)), q[:, i])(t) for i in (0, 1)], -1) if len(q) > 2 else np.stack([np.interp(t, np.arange(len(q)), q[:, i]) for i in (0, 1)], -1)
                D = np.full(gu.shape, 1e9); I = np.zeros(gu.shape)
                for k in range(40): d = np.hypot(gu - q[k, 0], gv - q[k, 1]); m = d < D; D[m] = d[m]; I[m] = k / 39
                s.F.append((np.exp(-(D / w) ** 2) * np.sin(np.pi * np.clip(I * .84 + .12, 0, 1)) ** .7, rest, act, amt, 0 if e < 0 else 1))
    def build(s, p):
        """landmarks of this pose -> skin, eyes, teeth, in head space"""
        two = lambda k: (p[k][::-1] if isinstance(p[k], (tuple, list)) else (p[k], p[k])); side = s.X0 > 0; mid = s.X0 == 0
        v = {k: np.where(mid, sum(two(k)) / 2, np.where(side, two(k)[1], two(k)[0])) for k in REST if k not in ('gaze', 'spark', 'pupil', 'lift', 'lag')}
        P = s.P.copy(); x, z, q = s.ax, s.Z0, s.sg; fr = P0[:, 1] > 5; d = np.zeros_like(P)
        bi = g(x, z, 11, 22, 15, 15) * fr; bo = g(x, z, 45, 23, 17, 15) * fr
        d[:, 2] += v['browin'] * bi + v['browout'] * bo; d[:, 0] -= q * v['knit'] * g(x, z, 14, 20, 12, 12) * fr; d[:, 1] += .35 * v['knit'] * g(x, z, 9, 18, 7, 9) - .10 * v['browin'] * bi
        ck = np.clip(v['cheek'], 0, 1.5); w = g(x, z, 37, -27, 16, 14) * fr; d[:, 2] += 5.0 * ck * w; d[:, 1] += 3.2 * ck * w; d[:, 0] += q * 1.2 * ck * w
        c = v['corner']; up = np.maximum(c, 0); w = g(x, z, 25, -67, 14, 13) * fr; lipw = np.clip(x / 24.4, 0, 1) ** 1.5 * g(x, z, 14, -67, 40, 9) * fr; w = np.maximum(w * (x > 24), np.where(x <= 24.4, lipw, w))
        d[:, 0] += q * w * (5.4 * up + v['stretch']); d[:, 2] += w * (8.6 * up + 4.5 * np.minimum(c, 0)); d[:, 1] -= w * (3.6 * up + .35 * v['stretch'])
        m = g(x, z, 0, -66, 22, 11) * fr; d[:, 1] -= 1.6 * up * m; d[:, 2] -= 1.8 * up * m; vz = z + 67; d[:, 2] -= vz * np.where(np.abs(vz) < 12, .20, 0) * (up + .9 * v['press'] + .05 * v['stretch']) * m
        d[:, 1] -= 1.2 * v['press'] * m; d[:, 1] += 1.5 * v['pout'] * m
        # the jaw turns about its joint; the lower lip goes with it
        low = A_([n.rstrip('LR') in LOWER for n in NAMES]); a = np.radians(v['jaw']); jw = np.where(low, 1 - .9 * (x / 24.4) ** 2 * (z > -80), 0); body = ss(-62, -90, z) * ss(-160, -112, z) * ss(-5, 30, P0[:, 1]); jw = np.where(low & (z > -80), np.clip(jw, 0, 1), np.maximum(body, low * 1.)); jw = np.where(s.ax == 24.4, .42, jw)
        ry, rz = P[:, 1] - 8, P[:, 2] + 12; d[:, 1] += jw * (ry * np.cos(a) + rz * np.sin(a) - ry); d[:, 2] += jw * (-ry * np.sin(a) + rz * np.cos(a) - rz)
        o = np.clip(1 - (x / 24.4) ** 2, 0, 1) ** .7 * g(x, z, 0, -67, 60, 8) * fr; d[:, 2] += v['part'] * o * np.where(low, -.62, .38)
        P += d
        # the lids slide over the ball
        gz = s.gaze(p); 
        for e in (0, 1):
            L = 'RL'[e]; sg = 1 if e else -1; E = s.eye[e]; pit = math.degrees(math.asin(np.clip(gz[e][2], -1, 1))); op = two('lid')[e]; lo = two('lidlow')[e] + 2.9 * np.clip(two('cheek')[e], 0, 1.5) + .035 * max(pit, 0) + .03 * min(pit, 0); wd = two('wide')[e]
            s.top[e] = 0; u, l = lids(op * s.w['open'], lo, min(op, 1) * (wd + .10 * pit)); tl = s.w['tilt'] * LX / 15
            s.top[e] = u[5, 2] - lids()[0][5, 2]
            for k in range(11):
                P[IX[f'U{k}{L}']] = E + A_([sg * u[k, 0], u[k, 1], u[k, 2] + tl[k]])
                if 0 < k < 10: P[IX[f'D{k}{L}']] = E + A_([sg * l[k, 0], l[k, 1], l[k, 2] + tl[k]])
            for c_ in (-9, -2, 6, 13): i = IX[f'K{c_}{L}']; P[i, 2] += .28 * two('browout' if c_ > 0 else 'browin')[e] - s.w['hood'] * (.6 + .4 * (c_ > 0)) - 2.2 * (1 - min(op, 1)) + .35 * wd; P[i, 1] += .25 * s.w['hood']
        S = s.B + (GW @ (P - s.LB).astype(np.float32)).reshape(GB.shape)
        for e in (0, 1):                                             # nothing of the skin goes into the ball
            r = S - s.eye[e]; n = np.linalg.norm(r, axis=-1); m = (n < RL + .6) & (GVV < 22) & (GVV > -20) & (r[..., 1] > 0) & (np.abs(r[..., 0]) < 14 * ES); t = np.maximum(n, RL - .15 + .3 * np.clip((n - RB + 1.1) / 3, 0, 1)); S[m] = (s.eye[e] + r * (t / n)[..., None])[m]
        nr = normals(S); line = np.zeros(GB.shape[:2])
        for f, rest, act, amt, e in s.F:
            q = dict(smile=max(0, two('corner')[e]) * .55 + .45 * two('cheek')[e], brow=max(0, two('browin')[e] + two('browout')[e]) / 9, knit=two('knit')[e] / 3, none=0)[act]; line += f * (rest + amt * q)
        S = S - nr * line[..., None]; nr = normals(S); cv_ = cavity(S, nr); sm = normals(np.stack([cv2.GaussianBlur(S[..., i], (0, 0), 11) for i in range(3)], -1)); k = s.w['smooth']; nr = nr * (1 - k) + sm * k; return S, nr, cv_, line, gz
    def gaze(s, p):
        R = rot(p['yaw'], p['pitch'], p['roll']); o = []
        for e in (0, 1):
            if p['gaze'] is None: d = A_([0, 1., 0])
            else: d = R.T @ (A_(p['gaze'], float) - (R @ (s.eye[e] - PIV) + PIV)); d /= np.linalg.norm(d)
            a = math.atan2(d[0], d[1]) + math.radians(p['drift']) * (1 if e else -1); b = math.asin(d[2]); a, b = np.clip(a, -.75, .75), np.clip(b, -.5, .45); o.append(A_([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)]))
        return o
    # -------------------------------------------------------------- the picture
    def shot(s, W, H, p, ss_=3, eye=(0, 1250, 0), look=None, mm=None, key=None, kp=1.0, fill=(-.75, .75, -.05), fp=.34, amb=.14, pitch=None, raw=False):
        w, h = W * ss_, H * ss_; w_ = s.w; key = key or w_['key']; mm = mm or w_['mm']; look = look or (0, 0, w_['look']); Z = np.full((h, w), 1e9, np.float32); M = np.full((h, w), -1, np.int16); V = np.zeros((h, w, 9), np.float32); O = np.full((h, w), -1, np.int8)
        S, nr, cav, line, gz = s.build(p); R = rot(p['yaw'], p['pitch'], p['roll']); RB_ = rot(p['body'], 0, 0); wt = ss(-235, -112, GVV)[..., None]
        turn = lambda X: (X - PIV) @ R.T + PIV
        Sw = turn(S) * wt + (S @ RB_.T) * (1 - wt); nw = (nr @ R.T) * wt + (nr @ RB_.T) * (1 - wt)
        cm = burin.Cam(eye, look, mm); fpx = mm / 36 * w; pr = lambda X: np.stack([w / 2 + fpx * ((X - cm.eye) @ cm.r) / ((X - cm.eye) @ cm.f), h / 2 - fpx * ((X - cm.eye) @ cm.u) / ((X - cm.eye) @ cm.f), (X - cm.eye) @ cm.f], -1).astype(np.float32)
        k = A_(key, float); k /= np.linalg.norm(k); f_ = A_(fill, float); f_ /= np.linalg.norm(f_)
        q = np.zeros(32); q[0], q[1] = CU[1]; q[2] = w_['lash']; q[3] = w_['lashlow']; q[4] = w_['wing']; q[5] = MU + .2; q[6] = .42; q[7], q[8] = BU; q[9] = w_['brow']; q[10] = w_['collar']
        for e in (0, 1): q[12 + 3 * e:15 + 3 * e] = gz[e]
        for e in (0, 1): q[27 + e] = lids()[0][5, 2] + s.top[e] - 2.6
        hv = R.T @ (k + (cm.eye - PIV) / np.linalg.norm(cm.eye - PIV)); q[18] = -1.7; q[19] = 2.0; q[20] = .95 * p['spark']; q[21] = w_['pupil'] * p['pupil']; q[22] = w_['iris']; q[11] = w_['run']; q[24], q[25] = 54, 56; q[29] = RB
        cv = np.clip(1 - w_['cav'] * np.clip(cav, -.12, 1.4), .12, 1.12) * np.clip(1 - .16 * line, .2, 1)
        for (cx, cz, sx, sz, a_) in w_['tone']: cv = cv * (1 - a_ * g(np.abs(GPHI) * U, GVV, cx, cz, sx, sz))
        if w_['smear'] > 0: cv = cv * (1 - w_['smear'] * s.smear)
        sheets = [(Sw, nw, cv, GPHI * U, GVV, 0)]
        for e in (0, 1):
            a, b = np.meshgrid(np.radians(np.linspace(-80, 80, 40)), np.radians(np.linspace(65, -65, 34))); L = RB * np.stack([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)], -1); X = turn(L + s.eye[e])
            nn = L * .055 + A_([0, .35, 0]); sh = np.ones(a.shape); sheets.append((X, nn @ R.T, sh, L[..., 0] + 1000 * e, L[..., 2], 1))
        # inside the mouth: dark, teeth, a hint of tongue
        z0 = float(S[np.argmin(np.abs(GV + 66)), len(GP) // 2, 2]); a, b = np.meshgrid(np.linspace(-1.35, 1.35, 60), np.linspace(0, 1, 6)); ty = s.P[IX['uw0']][1]
        tz = 9 * (1 - float(ss(.2, .7, np.mean(p['corner']))) * float(ss(.3, 2., p['part'] + p['jaw'])))
        for kind, zt, zb, rx, y in ((3, -48, -92, 31, ty - 17), (2, -46, -69.6 + tz, 29, ty - 6.5)):
            sc = 1 + w_['lower'] * .6; X = np.stack([rx * np.sin(a), y - 34 * (1 - np.cos(a)) , (zt + (zb + (5 * (1 - np.cos(a)) if kind == 2 else 0) - zt) * b) * sc + float(s.P[IX['uw0']][2] - s.P0z) * .9], -1); X = turn(X); nn = np.stack([np.sin(a) * .8, np.cos(a), 0 * a + .1], -1) @ R.T; sheets.append((X, nn, np.ones(a.shape) * np.clip(1.2 - .45 * np.abs(a), .3, 1), a * 20, b * 10, kind))
        sheets += [(turn(X), n_ @ R.T, c_, u_, v_, kd, sk) for X, n_, c_, u_, v_, sk, kd in s.hair(p)]
        for t in sheets:
            X, n_, c_, u_, v_, kd = t[:6]; sk = t[6] if len(t) > 6 else np.zeros(X.shape[:2], np.bool_); A = np.concatenate([X, n_, c_[..., None], u_[..., None], v_[..., None]], -1).astype(np.float32); raster(pr(X), A, kd, TAB, q, Z, M, V, O, sk)
        # the key's view of it
        r = np.cross(k, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, k); n = 1100; sc = n / 460.; LV = np.zeros((5, 3)); LV[0], LV[1], LV[2] = r, u, k; c0 = A_([0, 0, -40.]); LV[3] = c0 @ r - 230, c0 @ u - 230, sc; LV[4, 0] = w_.get('soft', 2.2)
        SM = np.full((n, n), 1e9, np.float32); dm = np.zeros((1, 1), np.int16); do = np.zeros((1, 1), np.int8); dv = np.zeros((1, 1, 1), np.float32)
        for t in sheets:
            if t[5] in (0, 4, 6, 7): X = t[0]; sk = t[6] if len(t) > 6 else np.zeros(X.shape[:2], np.bool_); LS = np.stack([(X @ r - LV[3, 0]) * sc, (X @ u - LV[3, 1]) * sc, -(X @ k)], -1).astype(np.float32); raster(LS, np.stack([t[3], t[4]], -1).astype(np.float32), t[5], TAB, q, SM, dm, dv, do, sk)
        T = np.zeros((h, w), np.float32); K = np.full((h, w), -1, np.int8); F = np.zeros((h, w), np.float32); pitch = (pitch or 4.2 * H / 640) * ss_
        shade(M, V, O, SM, LV, A_([*k, kp, *f_, fp, amb, w_['light']], float), cm.eye, w_['G'], w_['NR'], A_([.62, w_['strand'], w_['wavy'], 0, .42]), T, K, F)
        yy, xx = np.mgrid[:h, :w].astype(np.float32); bg = M < 0; M[bg] = WALL; rr = np.hypot((xx / w - w_['glow'][0]) * W / H, yy / h - w_['glow'][1]); T[bg] = np.clip(w_['glow'][2] * (1 - rr[bg] * 1.15), .02, .98); F[bg] = yy[bg] / pitch
        if raw: return M, V, T, Z
        return burin.down(burin.engrave(M, T, F, K, w_['RAMP'], w_['NR'], w_['OWN'], pitch, .10, burin.LIN), ss_)
    def hair(s, p):
        o = s.w['hair'](s, p)
        if p['lag'] and o[0][-1] == 7: X, n_ = o[0][:2]; a = np.radians(p['lag']) * ss(45, -85, o[0][4]); c, q = np.cos(a), np.sin(a); f = lambda V: np.stack([V[..., 0] * c + V[..., 1] * q, -V[..., 0] * q + V[..., 1] * c, V[..., 2]], -1); o[0] = (f(X), f(n_)) + o[0][2:]
        return o
def smear():
    """how black the make-up lies: round the lids, thickest at the outer corner, dragged down and out"""
    u, v = GPHI * U, GVV; o = np.zeros(u.shape); w0, w1 = CU[1]
    for s in (0, 1):
        ui = u if s else -u; q = np.clip((ui - w0) / (w1 - w0), 0, 1); up = np.interp(u, TU, np.where(TAB[2 * s] < 900, TAB[2 * s], 0)); lo = np.interp(u, TU, np.where(TAB[2 * s + 1] < 900, TAB[2 * s + 1], 0)); up = np.where((ui > w0) & (ui < w1), up, 0 + 1.6 * (q > .5)); lo = np.where((ui > w0) & (ui < w1), lo, 0 + 1.6 * (q > .5))
        dv = np.where(v > up, (v - up) / (3.5 + 5.0 * q), np.where(v < lo, (lo - v) / (2.6 + 4.2 * q), 0)); du = np.maximum(ui - w1, 0) / 9 + np.maximum(w0 - ui, 0) / 3.5; r = np.hypot(dv, du) + .13 * np.sin(ui * 1.9 + s) * np.sin(v * .7 + ui * .6)
        o = np.maximum(o, np.clip(1.25 - r, 0, 1) * (.45 + .55 * q) * (ui > 5))
    return np.clip(o, 0, 1)
def tube(C, r, n=10):
    """a wire of radius r along the closed curve C"""
    t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); a = np.cross(t, [.3, .2, .93]); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(t, a); q = np.linspace(0, 2 * np.pi, n)
    N_ = a[:, None] * np.cos(q)[None, :, None] + b[:, None] * np.sin(q)[None, :, None]; return C[:, None] + r * N_, N_
def ear(side=1):
    """one ear, and what hangs in it: sheets like those of the hair"""
    r, a = np.meshgrid(np.linspace(0, 1, 34), np.linspace(0, 2 * np.pi, 90)); c, n = np.cos(a), np.sin(a)      # a = 0 to the back, 90 up
    ry = 16.5 * (1 + .10 * n) * (1 - .22 * np.maximum(-n, 0) ** 2); Y = -ry * c * r * 1.0; Z_ = 30 * n * r; g1 = lambda x, w: np.exp(-(x / w) ** 2); bk = ss(-.55, .1, c + .55 * np.maximum(n, 0)); lobe = ss(.55, .95, -n)
    h = 5.0 * g1(r - .90, .10) * np.maximum(bk, .25) * (1 - lobe) + 3.6 * g1(r - .56, .13) * bk * (1 - lobe) - 5.5 * g1(r, .36) + 2.5 * lobe * g1(r - .75, .3) + 3 * g1(r - .5, .16) * ss(.5, 1, -c) * g1(n, .4) - 7 * np.maximum(r - .93, 0) / .07
    P = np.stack([h + 5 - Y * .42, Y, Z_], -1); T0 = A_([67.5, 1., -8.]); R_ = rot(0, -6, 0); w = lambda X: (X @ R_.T + T0) * A_([side, 1, 1]); X = w(P); N_ = normals(X); N_ *= np.sign((N_ * A_([side * .8, .5, 0])).sum(-1, keepdims=True)); o = [(X, N_, np.clip(1 - .16 * np.maximum(-(h - 1.5), 0) - .5 * g1(r - .73, .07) * bk, .12, 1), a * 6, P[..., 2], np.zeros((89, 33), np.bool_), 6)]
    q = np.linspace(0, 2 * np.pi, 40)
    for an, rr, rad, k in ((38, .92, 5.2, 0), (2, .92, 5.2, 0), (-68, .93, 6.5, 1), (-92, .90, 9., 1)):
        an = math.radians(an); p0 = A_([9., -16.5 * math.cos(an) * rr, 30 * math.sin(an) * rr]); rad_ = A_([0, -math.cos(an), math.sin(an)])
        if k: C = p0 + A_([2.5, 0, -rad + 1]) + rad * (np.cos(q)[:, None] * A_([.35, .94, 0]) + np.sin(q)[:, None] * A_([0, 0, 1.]))
        else: C = p0 + A_([-1.5, 0, 0]) + rad * (np.cos(q)[:, None] * A_([1., 0, 0]) + np.sin(q)[:, None] * rad_)
        T_, n_ = tube(C, .95 if k else 1.7); o.append((w(T_), n_ * A_([side, 1, 1]), np.ones(T_.shape[:2]), np.tile(np.arange(10) * 1., (40, 1)), T_[..., 2], np.zeros((39, 9), np.bool_), 5))
    return o
def ramps(d, own=()):
    R = np.zeros((32, 8), np.int64); n = np.full(32, 2, np.int64); o = np.zeros(32, np.int64)
    for m, r in d.items(): R[m, :len(r)] = r; n[m] = len(r)
    for m in own: o[m] = 1
    return dict(RAMP=R, NR=n, OWN=o)
def grade(**k):
    G = np.tile(A_([1., 1., .12]), (12, 1))
    for a, b in k.items(): G[globals()[a]] = b
    return G
# ------------------------------------------------------------------ hair: one shell each
def shell(rings, opening, close, wave, s, kind=4, lift=0.):
    """rings z, front y, half width, back y, centre y. opening(phi, z): degrees behind the hair's edge (< 0: no hair). close: how far back it takes to stand off the head"""
    r = PchipInterpolator(rings[::-1, 0], rings[::-1, 1:]); zz = np.r_[np.linspace(rings[0, 0], rings[0, 0] - 14, 14), np.linspace(rings[0, 0] - 15, rings[-1, 0], 130)]; ph = np.radians(np.linspace(-180, 180, 541)); a, z = np.meshgrid(ph, zz)
    yf, xs, yb, yc = np.moveaxis(r(z), -1, 0); c, n = np.cos(a), np.sin(a); X = np.stack([xs * n, np.where(c > 0, yc + (yf - yc) * c, yc + (yc - yb) * c), z], -1); o = opening(np.degrees(a), z, X); d, sh, u = wave(a, z, o)
    hd = s.warp(base(a, np.clip(z, -120, 113))); k = np.clip(o / close(z), 0, 1); k = np.sqrt(1 - (1 - k) ** 2); lim = np.where(z > 108, 1, k); C = np.stack([0 * z, yc, z], -1); e = X - C; X = X + e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-6) * d[..., None]
    lf = lift * ss(40, -75, z)[..., None]; X = X + lf * (X * A_([.45, .35, 0]) + A_([0, 0, 34.]) + 7 * np.sin(a * 9 + z * .03)[..., None] * A_([.6, .4, 1.]))
    X = hd * (1 - lim[..., None]) + X * lim[..., None]; q = normals(X); return X, q, sh, u, z, (o[:-1, :-1] < 0) & (kind == 4), kind
def bob(s, p):
    rings = A_([[127, -10, 1, -12, -10], [123, 22, 34, -48, -11], [110, 55, 58, -82, -12], [90, 79, 74, -103, -12], [65, 93, 81, -112, -10], [35, 97, 83, -114, -8], [5, 92, 84, -112, -6], [-25, 84, 85, -106, -4], [-50, 77, 85, -97, -4], [-68, 72, 82, -88, -4], [-80, 68, 78, -80, -4], [-120, 66, 74, -76, -4]], float)
    def op(a, z, X):
        b = a - 9 * ss(40, 90, z); lim = np.interp(z, [-80, -60, -20, 10, 35, 52, 64, 72, 77], [60, 55, 54, 53, 47, 37, 25, 13, 0]); return np.where(z > 10, 14 + 0 * a, np.abs(np.degrees(a)) - 30)
    def wave(a, z, o):
        w = np.sin(a * 11 + 1.2 * np.sin(a * 5) + .010 * z) + .6 * np.sin(a * 27 + z * .02 + 2) + .35 * np.sin(a * 53 - z * .015); return 1.5 * w * ss(120, 60, z), np.clip(.93 + .16 * w, .45, 1.2) * 1, np.degrees(a)
    return [shell(rings, op, lambda z: 14 + 0 * z, wave, s, 7, p['lift'])] + ear()
PUFF = None
def cloud(s, p):
    t = np.radians(np.linspace(.05, 158, 44)); rings = np.stack([50 + 112 * np.cos(t), -26 + 108 * np.sin(t) ** .9, 1 + 112 * np.sin(t) ** .85, -26 - 112 * np.sin(t) ** .9, -26 + 0 * t], -1)
    def op(a, z, X): lim = np.interp(z, [-60, -30, 0, 22, 42, 55, 63, 68], [84, 76, 68, 58, 44, 29, 14, 0]); return np.abs(a) + 1.2 * np.sin(a * .5 + z * .2) - lim + np.maximum(z - 68, 0) * 1.6
    def wave(a, z, o):
        global PUFF
        if PUFF is None:                                             # a cloud is balls: the height of the nearest of some 150, and of 600 small ones on them
            rr = np.sqrt(np.clip(1 - ((z - 50) / 113) ** 2, 0, 1)); X = np.stack([112 * np.sin(a) * rr, 108 * np.cos(a) * rr, (z - 50)], -1).astype(np.float32); G_ = np.random.default_rng(5); h = 0
            for n, R0, am in ((150, 27., 1.), (620, 14., .42)):
                k = np.arange(n) + .5; f = np.arccos(1 - 2 * k / n); q = np.pi * (1 + 5 ** .5) * k; C = np.stack([112 * np.sin(q) * np.sin(f), 108 * np.cos(q) * np.sin(f), 112 * np.cos(f)], -1) + G_.normal(0, R0 * .22, (n, 3)); d = np.full(a.shape, 1e9)
                for c in C: d = np.minimum(d, ((X - c) ** 2).sum(-1))
                h = h + am * R0 * np.sqrt(np.clip(1 - d / (R0 * 1.15) ** 2, .02, 1))
            PUFF = h
        w = PUFF; return .62 * w - 10, np.clip(.36 + .029 * w, .3, 1.06) * np.clip(.5 + o / 18, .5, 1), z + 1.1 * w
    return [shell(rings, op, lambda z: 22 + 0 * z, wave, s)]
# ------------------------------------------------------------------ the two of them
YOUNG = dict(mm=152, key=(.58, .68, .45), smooth=.68, run=15., smear=.93, wavy=1.5, lower=-.035, jaw=.012, cheekw=.02, forehead=1.0, move=[((40, -42, 18, 18), (.5, 3.2, 0)), ((33, 24, 26, 9), (0, -1.6, .5)), ((0, -37, 13, 11), (-.8, -3.2, 2.4)), ((14, -38, 8, 9), (-2.6, -.4, 1.2)), ((24, -67, 12, 10), (-1.8, .6, 0)), ((0, -56, 16, 8), (0, 0, 1.2))],
 points=dict(b0=(0, 0, -2.4), b1=(0, 0, -4.0), b2=(0, 0, -5.2), b3=(0, 0, -4.4), b4=(0, 0, -1.2)), folds=[([(18, 8), (26, 10.4), (36, 10.2), (45, 6)], 1.0, .30, 'none', 0), ([(21, -40), (27, -48), (31, -57)], 3.2, 0, 'smile', .4), ([(22, -12.5), (30, -15), (40, -12)], 2.2, .0, 'smile', .5)],
 open=.98, tilt=.4, hood=0., cav=.36, look=-10, lash=2.3, lashlow=.8, wing=1.6, brow=3.6, pupil=3.0, iris=7.9, collar=-205, light=-1, soft=2.2, strand=.8, tone=[(17, -1, 6, 12, .16), (32, 13, 13, 5, .10)], glow=(.72, .45, .62), hair=bob,
 G=grade(SKIN=(1.0, .80, .33), LIP=(.9, .9, .4), BROW=(.6, 1., .1), HAIR=(1.15, 1., .1), TOOTH=(1.5, .7, .2), CLOTH=(.6, 1., .1)),
 **ramps({SKIN: [1, 2, 3, 9, 10], LIP: [0, 1, 2, 3], BROW: [0, 1, 2], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 4, 5, 5, 14], HOLE: [0, 0], TOOTH: [3, 9, 10], HAIR: [0, 0, 13], METAL: [0, 8, 10], CLOTH: [0, 1, 2, 3], WALL: [0, 1, 2, 3]}, (WALL, CLOTH, WHITE, IRIS)))
OLDER = dict(key=(.44, .82, .34), mm=140, smooth=.72, run=0., smear=0., wavy=0., lower=-.01, jaw=.02, cheekw=.045, forehead=0., move=[((40, -40, 16, 14), (0, 2.0, -1)), ((0, -36, 13, 10), (1.0, -.4, -1.2)), ((15, -38, 9, 8), (2.2, .4, -.4)), ((38, -86, 13, 12), (1.0, 1.8, -1.)), ((0, -67, 24, 11), (1.0, 2.0, 0)), ((40, 23, 16, 10), (0, .3, 1.8))],
 points=dict(b0=(0, 0, 3.6), b1=(0, 0, 2.2), cup=(0, 0, .6), cup0=(0, 0, .6), ub1=(0, 0, .8), li0=(0, .4, -.8), li1=(0, .4, -.8), sl0=(0, 1., 0), sl1=(0, 1., 0)),
 folds=[([(18, 7), (26, 8.8), (36, 8.4), (46, 3)], 1.1, .45, 'none', 0), ([(22, -41), (27, -48), (31, -56), (32, -63)], 4.2, .42, 'smile', .56), ([(20, -12), (29, -16), (39, -14)], 2.6, .45, 'smile', .3), ([(27, -72), (30, -79), (31, -86)], 2.6, .14, 'smile', .25),
        ([(50, 1), (56, 4), (61, 8)], .9, .12, 'smile', .8), ([(50, -2), (57, -3), (62, -4)], .9, .10, 'smile', .8), ([(49, -5), (55, -9), (59, -14)], .9, .05, 'smile', .7), ([(5, 14), (5.5, 20), (6, 26)], 1.1, .15, 'knit', .6),
        ([(0, 36), (14, 38), (30, 37)], 1.1, .10, 'brow', .5), ([(0, 45), (14, 47), (30, 45)], 1.1, .10, 'brow', .5)],
 open=.88, tilt=-.3, hood=.8, cav=.30, look=9, lash=2.1, lashlow=.4, wing=0., brow=1.9, pupil=2.8, iris=7.7, collar=-205, light=-1, soft=2.2, strand=.42, tone=[(17, -1, 6, 12, .05), (32, 13, 13, 5, .10)], glow=(.70, .45, .62), hair=cloud,
 G=grade(SKIN=(.77, .92, .33), LIP=(.82, .9, .42), BROW=(1.2, .8, .1), HAIR=(.88, 1., .2), TOOTH=(1.5, .7, .2), CLOTH=(.6, 1., .1)),
 **ramps({SKIN: [0, 1, 2, 14, 15], LIP: [0, 1, 2, 3, 13], BROW: [1, 8, 9], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 0, 1, 2, 14], HOLE: [0, 0], TOOTH: [3, 9, 10], HAIR: [2, 3, 9, 10], CLOTH: [0, 1, 4, 5], WALL: [0, 1, 2, 3]}, (WALL, CLOTH, WHITE, IRIS)))
