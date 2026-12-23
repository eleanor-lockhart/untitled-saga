"""act5: act.py of the last film, open to new people. How to make one: FACES5.md.   import act5;  act5.person(DICT)  once;  then act5.put(..., 'name', ...) and act5.tables(...) as before, for everybody"""
import numpy as np, math, cv2
from facenet5 import *
from facenet5 import _edge
import crimson
PIV = A_([0, -22., -95.])                                            # the head turns about this point in the neck
REST = dict(gaze=None, lid=1., lidlow=0., wide=0., browin=0., browout=0., knit=0., cheek=0., corner=0., stretch=0., part=0., jaw=0., press=0., pout=0., yaw=0., pitch=0., roll=0., drift=0., pupil=1., spark=1., body=0., lag=0., time=0., loose=1., fall=0., fallt=None, down=(0, 0, -1), burnt=1., push=0., open=0., broken=0., shards=None, teeth=0.)
ONE = ('gaze', 'spark', 'pupil', 'lag', 'time', 'loose', 'fall', 'fallt', 'down', 'burnt', 'push', 'open', 'broken', 'shards', 'teeth')
def pose(**k):
    """every number that moves. One number, or (picture left, picture right). mm unless said: gaze a point in the world; lid 0 shut 1 rest; wide mm the upper lid goes above rest; lidlow mm up; browin, browout mm up;
    knit mm together; cheek 0-1; corner -1..1 (1 a full smile); stretch mm outward; part lips apart mm; jaw degrees; press 0-1; yaw, pitch, roll degrees; drift degrees the eyes stand apart; pupil x; spark 0-1;
    teeth 0 as before (a smile uncovers them) .. 1 the upper row below the lip whatever the corners do .. 2 both rows, clenched"""
    d = dict(REST); assert not set(k) - set(d), set(k) - set(d); d.update(k); return d
def g(x, z, cx, cz, sx, sz): return np.exp(-((x - cx) / sx) ** 2 - ((z - cz) / sz) ** 2)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Face:
    def __init__(s, who):
        s.w = who; s.cache = {}; s.top = [0, 0]; s.X0, s.Z0 = P0[:, 0], P0[:, 2]; s.sg = np.sign(s.X0); s.ax = np.abs(s.X0)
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
        v = {k: np.where(mid, sum(two(k)) / 2, np.where(side, two(k)[1], two(k)[0])) for k in REST if k not in ONE}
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
    def draw(s, w, h, p, cm, key=None, kp=1.0, fill=(-.75, .75, -.05), fp=.34, amb=.14, light=-1, rim=None, box=None, lod=1, coat=True, soft=2.2, plane=0., steps=0, fade=0., only=None, stub=None):
        """only: a list of sheets, drawn instead of the person. The head in its own space (mm, she faces +y), seen by cm (a burin.Cam in that space). Gives M, T, F, K, Z of the box (x0, y0, x1, y1), M by this module's own numbers"""
        w_ = s.w; key = key or w_['key']; x0, y0, x1, y1 = box or (0, 0, w, h); ww, hh = x1 - x0, y1 - y0; Z = np.full((hh, ww), 1e9, np.float32); M = np.full((hh, ww), -1, np.int16); V = np.zeros((hh, ww, 9), np.float32); O = np.full((hh, ww), -1, np.int8)
        S, nr, cav, line, gz = s.build(p); s.S, s.N = S, nr; R = rot(p['yaw'], p['pitch'], p['roll']); RB_ = rot(p['body'], 0, 0); wt = ss(-235, -112, GVV)[..., None]
        turn = lambda X: (X - PIV) @ R.T + PIV
        if stub: S = np.where((GVV < stub[0])[..., None], A_([0., -30., stub[1]]), S)      # no shoulders of its own: the neck runs to a point inside the neck of the body it stands on
        Sw = turn(S) * wt + (S @ RB_.T) * (1 - wt); nw = (nr @ R.T) * wt + (nr @ RB_.T) * (1 - wt); fpx = cm.mm / 36 * w
        def pr(X): e = X - cm.eye; d = np.maximum(e @ cm.f, 1.); return np.stack([w / 2 + fpx * (e @ cm.r) / d - x0, h / 2 - fpx * (e @ cm.u) / d - y0, d], -1).astype(np.float32)
        k = A_(key, float); k /= np.linalg.norm(k); f_ = A_(fill, float); f_ /= np.linalg.norm(f_)
        q = np.zeros(32); q[0], q[1] = CU[1]; q[2] = w_['lash']; q[3] = w_['lashlow']; q[4] = w_['wing']; q[5] = MU + .2; q[6] = .42; q[7], q[8] = BU; q[9] = w_['brow']; q[10] = w_['collar'] - 42 * p['open'] * (w_['name'] == 'alison'); q[11] = w_['run']; q[24], q[25] = 54, 56; q[29] = RB; q[31] = w_['epaulettes']; q[26] = BROWEND
        for e in (0, 1): q[12 + 3 * e:15 + 3 * e] = gz[e]; q[27 + e] = lids()[0][5, 2] + s.top[e] - 2.6
        q[18] = -1.7; q[19] = 2.0; q[20] = .95 * p['spark']; q[21] = w_['pupil'] * p['pupil']; q[22] = w_['iris']
        cv = np.clip(1 - w_['cav'] * np.clip(cav, -.12, 1.4), .12, 1.12) * np.clip(1 - .16 * line, .2, 1)
        for (cx, cz, sx, sz, a_) in w_['tone']: cv = cv * (1 - a_ * g(np.abs(GPHI) * U, GVV, cx, cz, sx, sz))
        if w_['smear'] > 0: cv = cv * (1 - w_['smear'] * s.smear)
        if getattr(s, 'veil', None) is not None: cv = cv * s.veil                    # what must stay black
        c = lambda a: a[::lod, ::lod]; none = lambda X: np.zeros((X.shape[0] - 1, X.shape[1] - 1), np.bool_); sheets = [(c(Sw), c(nw), c(cv), c(GPHI) * U, c(GVV), none(c(Sw)), 0)]
        for e in (0, 1):
            if e in w_.get('blind', ()): continue
            a, b = np.meshgrid(np.radians(np.linspace(-80, 80, 40 // lod)), np.radians(np.linspace(65, -65, 34 // lod))); L = RB * np.stack([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)], -1); X = turn(L + s.eye[e])
            sheets.append((X, (L * .055 + A_([0, .35, 0])) @ R.T, np.ones(a.shape), L[..., 0] + 1000 * e, L[..., 2], none(X), 1))
        a, b = np.meshgrid(np.linspace(-1.35, 1.35, 60), np.linspace(0, 1, 6)); ty = s.P[IX['uw0']][1]; tz = 9 * (1 - max(float(ss(.2, .7, np.mean(p['corner']))) * float(ss(.3, 2., p['part'] + p['jaw'])), min(p['teeth'], 1.))) - 6.5 * max(p['teeth'] - 1, 0.)
        for kind, zt, zb, rx, y in ((3, -48, -92, 31, ty - 17), (2, -46, -69.6 + tz, 29, ty - 6.5)):
            sc = 1 + w_['lower'] * .6; X = np.stack([rx * np.sin(a), y - 34 * (1 - np.cos(a)), (zt + (zb + (5 * (1 - np.cos(a)) if kind == 2 else 0) - zt) * b) * sc + float(s.P[IX['uw0']][2] - s.P0z) * .9], -1); X = turn(X); sheets.append((X, np.stack([np.sin(a) * .8, np.cos(a), 0 * a + .1], -1) @ R.T, np.clip(1.2 - .45 * np.abs(a), .3, 1), a * 20, b * 10, none(X), kind))
        sheets += [(turn(t[0]), t[1] @ R.T) + tuple(t[2:]) for t in s.hair(p)]
        if coat and w_['coat']:
            ck = 'coat%d' % (p['open'] > .5)
            if ck not in s.cache: s.cache[ck] = collar(s, p['open'] > .5)
            sheets += [(t[0] @ RB_.T, t[1] @ RB_.T) + tuple(t[2:]) for t in s.cache[ck]]
        if only is not None: sheets = [(turn(t[0]), t[1] @ R.T) + tuple(t[2:]) for t in only]
        for X, n_, c_, u_, v_, sk, kd in sheets: raster(pr(X), np.concatenate([X, n_, c_[..., None], u_[..., None], v_[..., None]], -1).astype(np.float32), kd, TAB, q, Z, M, V, O, sk)
        r = np.cross(k, [0, 0, 1.] if abs(k[2]) < .95 else [0, 1., 0]); r /= np.linalg.norm(r); u = np.cross(r, k); n = 1100 // lod; sc = n / 520.; LV = np.zeros((6, 3)); LV[5, 0], LV[5, 1] = steps, fade; LV[0], LV[1], LV[2] = r, u, k; c0 = A_([0, 0, -40.]); LV[3] = c0 @ r - 260, c0 @ u - 260, sc; LV[4, 0] = soft / lod; LV[4, 1] = plane; kh = R.T @ k; LV[4, 2] = math.atan2(kh[0], kh[1])
        SM = np.full((n, n), 1e9, np.float32); dm = np.zeros((1, 1), np.int16); do = np.zeros((1, 1), np.int8); dv = np.zeros((1, 1, 1), np.float32)
        for t in sheets:
            if (t[6] in (0, 4, 6, 7, 8, 9, 15, 20) or t[6] >= 100) if plane <= 0 else t[6] == 0: X = t[0]; raster(np.stack([(X @ r - LV[3, 0]) * sc, (X @ u - LV[3, 1]) * sc, -(X @ k)], -1).astype(np.float32), np.stack([t[3], t[4]], -1).astype(np.float32), t[6], TAB, q, SM, dm, dv, do, t[5])
        T = np.zeros((hh, ww), np.float32); K = np.full((hh, ww), -1, np.int8); F = np.zeros((hh, ww), np.float32); rm = np.zeros(5)
        if rim: d = A_(rim[0], float); rm[:3] = d / np.linalg.norm(d); rm[3:] = rim[1:]
        shade(M, V, O, SM, LV, A_([*k, kp, *f_, fp, amb, light], float), cm.eye, w_['G'], w_['NR'], A_([.62, w_['strand'], 0., 0, .42 * max(kp, .45)]), T, K, F, rm); return M, T, F, K, Z
    def shot(s, W, H, p, ss_=3, eye=(0, 1250, 0), look=None, mm=None, pitch=None, back=None, roll=0., **k):
        """a finished picture of the head alone. back(w, h, pitch) -> M, T, F of what is behind (materials of BACK), or None: a dark wall. The rest as draw()"""
        w, h = W * ss_, H * ss_; w_ = s.w; cm = burin.Cam(eye, look or (0, 0, w_['look']), mm or w_['mm'], roll); pitch = (pitch or 4.2 * H / 640) * ss_; M, T, F, K, Z = s.draw(w, h, p, cm, **k); bg = M < 0; M = M + SLOT[w_['name']]
        if back: m, t, f = back(w, h, pitch)[:3]
        else: y, x = np.mgrid[:h, :w].astype(np.float32); m, t, f = np.full((h, w), WALL), np.clip(.62 * (1 - 1.15 * np.hypot((x / w - .7) * W / H, y / h - .45)), .02, .98), y / pitch
        M[bg] = (m + SLOT[w_['name']] if not back else m)[bg]; T[bg] = t[bg]; F[bg] = f[bg]; return burin.down(burin.engrave(M.astype(np.int16), T, F, K, *tables(), pitch, .10, burin.LIN), ss_)
    def hair(s, p): return s.w['hair'](s, p)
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
    R = np.zeros((NM, 8), np.int64); n = np.full(NM, 2, np.int64); o = np.zeros(NM, np.int64)
    for m, r in d.items(): R[m, :len(r)] = r; n[m] = len(r)
    for m in own: o[m] = 1
    return dict(RAMP=R, NR=n, OWN=o)
def grade(**k):
    G = np.tile(A_([1., 1., .12]), (NM, 1))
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
@njit(fastmath=True, cache=True)
def _out(p, m):
    """keeps a point outside the head, m mm off it"""
    x, y, z = p; yc = -8.
    if z > 20: e = math.sqrt((x / 77) ** 2 + ((y - yc) / 102) ** 2 + ((z - 20) / 98) ** 2); lim = 1 + m / 90
    else:
        q = min(max((20 - z) / 90, 0.), 1.); e = math.sqrt((x / (77 - 15 * q)) ** 2 + ((y - yc) / (102 - (4 if y > yc else 38) * q)) ** 2); lim = 1 + m / 80
        if z < -112: return x, y, z
    if e < lim:
        k = lim / max(e, .05); x *= k; y = yc + (y - yc) * k
        if z > 20: z = 20 + (z - 20) * k
    return x, y, z
@njit(fastmath=True, cache=True)
def _locks(R0, N0, D0, L, W, S, HH, g, U, LF, WF, P, Nn, tf=.80, soft=0.):
    """each lock is walked from its root in ns steps; its direction goes from floating (U[lock, step]) to hanging by HH[lock, step], and its length and width from LF, WF to L, W. A floating lock turns its flat side to whoever faces her"""
    n, ns, nc = P.shape[:3]
    for i in range(n):
        p = (R0[i, 0], R0[i, 1], R0[i, 2]); nx, ny, nz = N0[i]; dx, dy, dz = D0[i]; a = S[i] * 6.28; ax, ay, az = ny * dz - nz * dy, nz * dx - nx * dz, nx * dy - ny * dx; hm = min(max(HH[i].mean(), 0.), 1.); st = (LF[i] + (L[i] - LF[i]) * hm) / (ns - 1); wi = WF[i] + (W[i] - WF[i]) * hm; tp = tf + (.35 - tf) * hm
        for k in range(ns):
            s = k / (ns - 1); h = HH[i, k]; ux, uy, uz = U[i, k]
            b = .16 * math.sin(a * 2) * (1 - s); gx, gy, gz = g[0] + ax * b + nx * .10 * (1 - 1.6 * s), g[1] + ay * b + ny * .10 * (1 - 1.6 * s), g[2] + az * b; vx, vy, vz = ux + (gx - ux) * h, uy + (gy - uy) * h, uz + (gz - uz) * h; q = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-6; vx /= q; vy /= q; vz /= q
            if k > 0:
                r = _out((p[0] + vx * st, p[1] + vy * st, p[2] + vz * st), 11 + 7 * (1 - R0[i, 2] / 110 if R0[i, 2] < 0 else 1.) * (.4 + S[i])); mx, my, mz = r[0] - p[0], r[1] - p[1], r[2] - p[2]; q = math.sqrt(mx * mx + my * my + mz * mz) + 1e-6; vx, vy, vz = mx / q, my / q, mz / q
                q = min(q, st * 1.15); p = (p[0] + vx * q, p[1] + vy * q, p[2] + vz * q)
            e = .30 * (1 - min(max(h, 0.), 1.)); tx, ty_, tz = .35 * math.sin(a * 3), 1., .35 * math.cos(a * 2); fx, fy, fz = vy * tz - vz * ty_, vz * tx - vx * tz, vx * ty_ - vy * tx; q = math.sqrt(fx * fx + fy * fy + fz * fz) + 1e-6
            if soft > 0: e *= min(1., abs(fx * ax + fy * ay + fz * az) / q * soft)
            q = (1. if fx * ax + fy * ay + fz * az >= 0 else -1.) * q; ax += (fx / q - ax) * e; ay += (fy / q - ay) * e; az += (fz / q - az) * e
            q = ax * vx + ay * vy + az * vz; ax -= q * vx; ay -= q * vy; az -= q * vz; q = math.sqrt(ax * ax + ay * ay + az * az) + 1e-6; ax /= q; ay /= q; az /= q; ox, oy, oz = ay * vz - az * vy, az * vx - ax * vz, ax * vy - ay * vx
            if ox * nx + oy * ny + oz * nz < 0 and k == 0: ox, oy, oz = -ox, -oy, -oz
            wd = wi * min(1., .55 + 2.2 * s) * (1 - max(0., (s - tp) / (1 - tp)) ** 2.4) + .3
            fl = .52 * (1 - hm)
            for j in range(nc):
                e = (j / (nc - 1) - .5) * 2; bl = (1 - e * e) * wd * .22; P[i, k, j, 0] = p[0] + ax * e * wd * .5 + ox * bl; P[i, k, j, 1] = p[1] + ay * e * wd * .5 + oy * bl; P[i, k, j, 2] = p[2] + az * e * wd * .5 + oz * bl
                hx, hy, hz = p[0], p[1] + 8, p[2] - 20; q = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-6; Nn[i, k, j, 0] = hx / q * .75 + ox * .35 + ax * e * .45; Nn[i, k, j, 1] = hy / q * .75 + oy * .35 + ay * e * .45 + fl; Nn[i, k, j, 2] = hz / q * .75 + oz * .35 + az * e * .45
NS, NC = 16, 5
def fell(x):
    """how far something has come down, x seconds after it was let go: past its rest a little, and back"""
    x = np.maximum(x, 0); return 1 - np.exp(-(x * 3.4) ** 1.8) * np.cos(5.2 * x) if True else x
def roots(s):
    """where her locks grow, which way they lie, how long and wide. Worked out once: a lock is as long as it must be to end, hanging, at its own height"""
    G_ = np.random.default_rng(11); R = []
    for z, n in ((111.5, 6), (106, 8), (96, 15), (84, 22), (70, 24), (54, 22), (34, 18), (12, 14), (-14, 11), (-38, 9)):
        for k in range(n):
            f = (k + .5 + .3 * G_.uniform(-1, 1)) / n * 360 - 180
            if z > hairline(f) + 6: R.append((f, z + G_.uniform(-4, 4)))
    R = A_(R); f, z = R.T; a = np.radians(f); P = s.warp(base(a, np.clip(z, -100, 110))); c = A_([0, -8, 20.]); N_ = P - c; N_ /= np.linalg.norm(N_, axis=1, keepdims=True); P = P + N_ * (7 + 9 * ss(85, 112, z))[:, None]
    D = A_([0, 0, -1.]) + .25 * np.stack([np.sin(a), np.cos(a), 0 * a], -1); D -= N_ * (D * N_).sum(1, keepdims=True); D /= np.linalg.norm(D, axis=1, keepdims=True)
    to = np.where(np.abs(f) < 46, 43 + 9 * G_.uniform(-1, 1, len(f)), -64 + 15 * G_.uniform(-1, 1, len(f))); to = np.where((f > 46) & (f < 98), 27 + 5 * G_.uniform(-1, 1, len(f)), to); W = np.where(np.abs(f) < 46, 23, 34) * G_.uniform(.8, 1.2, len(f))
    i = np.argmin(np.abs(f + 54) + np.abs(z - 70) * .3); to[i] = -122; W[i] = 25; to = np.minimum(to, z - 14); n = len(f); S = G_.uniform(0, 1, n); C = G_.normal(0, .75, n); Q = np.zeros((n, 90, NC, 3)); _locks(P, N_, D, np.full(n, 89 * 4.), W, S, np.ones((n, 90)), A_([0, 0, -1.]), np.zeros((n, 90, 3)), np.full(n, 89 * 4.), W, Q, np.zeros_like(Q))
    zz = Q[:, :, 2, 2]; L = A_([4. * max(np.argmax(zz[k] < to[k]), 7) for k in range(n)]) ; return P, N_, D, L, W, S, G_.uniform(.72, 1.12, n), f, weed(P, N_, D, f, z, i, L)
def weed(P, N_, D, f, z, long, L):
    """the same cut, lifted: some eighteen broad locks as long as crown to jaw, each made of a few that go together, going out and then up"""
    G_ = np.random.default_rng(23); n = len(f); g_ = [int(np.argmax(P[:, 2]))]
    while len(g_) < 18: g_.append(int(np.argmax(np.min([np.linalg.norm(P - P[k], axis=1) for k in g_], 0))))
    w = np.argmin([np.linalg.norm(P - P[k], axis=1) for k in g_], 0); th = np.degrees(np.arctan2(P[g_, 0], P[g_, 1] + 8)); th = th + 34 * np.sign(th + .1) * np.exp(-(th / 60) ** 2); h = ss(-20, 100, P[g_, 2])
    q = lambda a: a[w]; r = lambda s_: G_.normal(0, s_, n); fr = np.abs(f) < 46; sl = G_.uniform(0, 1, n)
    return dict(th=q(th) + r(5), e0=np.where(fr, -30, q(-52 + 22 * h)) + r(5), e1=q(np.where(fr[g_], 22, 16 + 44 * h) + G_.uniform(-16, 16, 18)) + r(6), bend=q(G_.normal(0, 30, 18)) + r(7), cling=np.where(fr, q(G_.uniform(1.0, 2.0, 18)), q(G_.uniform(.50, .85, 18) - .30 * (P[g_, 2] > 100) * (np.arange(18) % 2))), ph=q(G_.uniform(0, 6.28, 18)) + r(.16), LF=np.where(np.arange(n) == long, 262, np.where(fr, np.minimum(L * 1.06, 82), q(np.where(fr[g_], 84, 176) * G_.uniform(.88, 1.14, 18)) * G_.uniform(.74, 1.1, n))), WF=np.where(sl < .24, 4.5, np.where(fr, 22, 25) * G_.uniform(.8, 1.15, n)), D=D, N=N_)
def drift(w, t, loose, lag, wav=0.):
    """the direction of every step of every floating lock at second t: slow, the ends later than the roots"""
    k = np.linspace(0, 1, NS)[None]; c = lambda n: w[n][:, None]; sw = loose * (.25 + .75 * k); th = np.radians(c('th') + c('bend') * k + 15 * sw * np.sin(t * .55 + c('ph') - 2.4 * k)) - lag * 1.5 * k; el = np.radians(c('e0') + (c('e1') - c('e0')) * k ** .8 + 11 * sw * np.sin(t * .43 + 1.7 * c('ph') - 2.0 * k))
    if wav: q = 9.5 * k + 3 * c('ph') - t * .5; th = th + wav * np.sin(q) * (.3 + k); el = el + wav * np.cos(q) * (.3 + k)
    U = np.stack([np.cos(el) * np.sin(th), np.cos(el) * np.cos(th), np.sin(el)], -1); b = (ss(0, .30, k) if 'cling' not in w else ss(.06, 1., k / c('cling')))[..., None]; U = (1 - b) * (w['D'][:, None] * .55 + w['N'][:, None] * .75 if 'cling' not in w else w['D'][:, None] * .4 + A_([0, 0, -1.]) + w['N'][:, None] * .16) + b * U; return U / np.linalg.norm(U, axis=-1, keepdims=True)
def locks(s, p, key):
    if key not in s.cache: s.cache[key] = roots(s) if key == 'bob' else curls(s)
    P0_, N_, D, L, W, S, tone, f, wd = s.cache[key]; n = len(L); ns = NS if key == 'bob' else 30; k = np.linspace(0, 1, ns); fall = p['fall']
    if p['fallt'] is not None: HH = fell(p['fallt'] - .16 * S[:, None] - .26 * k[None])
    else: HH = np.full((n, ns), float(fall))
    g_ = rot(p['yaw'], p['pitch'], p['roll']).T @ A_(p['down'], float); X, M_ = np.zeros((n, ns, NC, 3)), np.zeros((n, ns, NC, 3))
    U = drift(wd, float(p['time']), float(p['loose']), math.radians(p['lag'])) if key == 'bob' else waves(wd, float(p['time']), float(p['loose']))
    if key == 'curls': U = U @ rot(.5 * p['yaw'], .5 * p['pitch'], .5 * p['roll'])       # the head turns inside it; the ends stay where they were in the air
    _locks(P0_, N_, D, L, W, S, HH, g_, U, wd['LF'], wd['WF'], X, M_, s.w.get('taper', .80) if key == 'bob' else .42, LOCKSOFT); s.cache['ends'] = X[:, 21 if key == 'curls' else -2, NC // 2]
    e = np.linspace(-1, 1, NC); u = 8. * np.arange(n)[:, None, None] + 3 * e[None, None]; u = np.broadcast_to(u, X.shape[:3]); v = np.broadcast_to(k[None, :, None], X.shape[:3]); tn = np.broadcast_to(tone[:, None, None] * (.62 + .5 * np.sin(np.pi * np.clip(k * .8 + .15, 0, 1)))[None, :, None], X.shape[:3])
    if key == 'curls': fo = np.sin(8.2 * k + wd['ph'][:, None] + .9)[:, :, None]; tn = tone[:, None, None] * (1 - .42 * np.abs(e) ** 3 * (1 + .5 * np.sign(e)))[None, None] * (1 - .20 * np.clip(fo * e[None, None], 0, 1)) * (.62 + .38 * ss(0, .16, k))[None, :, None]
    q = lambda a: a.reshape(n * ns, NC, *a.shape[3:]); sk = np.zeros((n * ns - 1, NC - 1), np.bool_); sk[ns - 1::ns] = True; return q(X), q(M_), q(tn).copy(), q(u).copy(), q(v).copy(), sk, 9 if key == 'bob' else 15
def bob(s, p, key='bob'):
    if 'cap' not in s.cache:
        a, z = np.meshgrid(np.radians(np.linspace(-180, 180, 181)), np.linspace(113, -66, 80)); X = s.warp(base(a, z)); q = normals(X); q = q * np.sign((q * (X - A_([0, -8, 0.]))).sum(-1, keepdims=True)); s.cache['cap'] = (X + q * (7 if s.w['name'] == 'alison' else 4 + 14 * ss(70, 100, z)[..., None]), q, np.full(a.shape, .62), np.degrees(a), z, np.zeros((79, 180), np.bool_), 7 if s.w['name'] == 'alison' else 14)
    if 'ear' not in s.cache: s.cache['ear'] = ear()
    return [s.cache['cap'], locks(s, p, key)] + (s.cache['ear'] if key == 'bob' else [])
def curls(s):
    """the navigator's: one white mass. Broad flat waves in three rows (hairline, crown, back) that start at the hairline, are swept back and out over the skull, lie on each other, and come loose as curls only in their last third"""
    G_ = np.random.default_rng(8); R = []
    for row, (n, a1) in enumerate(((19, 128), (19, 134), (21, 142))):
        for k in range(n): R.append((row, (k + .5 + .25 * G_.uniform(-1, 1)) / n * 2 * a1 - a1))
    R = A_(R); row = R[:, 0].astype(int); b = np.radians(R[:, 1]); n = len(b); c, si = np.cos(b), np.sin(b); u = lambda a, z: G_.uniform(a, z, n)
    P = np.stack([A_([70, 84, 82])[row] * si, np.where(row == 0, 66 * np.maximum(c, 0) ** .8 + 6 * np.minimum(c, 0), A_([0, 4, -52.])[row]), np.where(row == 0, 8 + 66 * c, A_([0, 22, 22.])[row] + A_([0, 92, 86.])[row] * c)], -1); N_ = P - A_([0, -8, 20]); N_ /= np.linalg.norm(N_, axis=1, keepdims=True); D = np.stack([si, 0 * b - .6, c], -1); D /= np.linalg.norm(D, axis=1, keepdims=True); sg = np.where(np.abs(b) < .12, G_.choice([-1, 1], n), np.sign(b))
    L = A_([172, 168, 176.])[row] * u(.86, 1.1); W = A_([36, 44, 46.])[row] * u(.85, 1.15)
    return P, N_, D, L, W, u(0, 1), u(.92, 1.08), np.degrees(b), dict(b=b, sg=sg, sweep=np.radians(u(38, 74)) * np.where(np.abs(b) > 1.7, .25, 1), curl=np.radians(u(90, 190)) * -sg * G_.choice([1, 1, -1], n), ph=u(0, 6.28), back=A_([1.5, .7, .2])[row], LF=L, WF=W, row=row)
def waves(w, t, loose):
    """the direction of every step of those"""
    k = np.linspace(0, 1, 30)[None]; c = lambda n: w[n][:, None]; a = c('b') + c('sg') * c('sweep') * ss(0, .75, k) + .50 * np.sin(8.2 * k + c('ph')) * (.35 + .65 * k) + loose * .20 * np.sin(t * .5 + c('ph') - 2.2 * k) * k + c('curl') * ss(.58, 1.05, k)
    U = np.stack([np.sin(a), -c('back') * (1 - ss(.0, .55, k)) + .12 * np.sin(5 * k + c('ph')), np.cos(a)], -1); return U / np.linalg.norm(U, axis=-1, keepdims=True)
def cloud(s, p): return bob(s, p, 'curls') + tags(s, p)
def tags(s, p):
    """the plates of every ship she has left, on short chains; the burnt one on a red cord at her left"""
    if 'ends' not in s.cache or 'tie' not in s.cache: locks(s, p, 'curls')
    c0 = A_([0, -26, 50.]); o = []; t = p['time']; E_ = s.cache['ends']; tie = s.cache.setdefault('tie', {}); h = float(p['fall']); q = np.linspace(0, 2 * np.pi, 41); dn = rot(p['yaw'], p['pitch'], p['roll']).T @ A_(p['down'], float)
    for k, (ph, el, sh, sz) in enumerate(((-26, 47, 0, 15), (18, 52, 1, 16), (48, 34, 2, 15), (68, 12, 3, 17), (-52, 38, 4, 14), (84, -14, 0, 17), (-8, 68, 3, 14), (62, 56, 1, 14), (-92, -14, 2, 15), (104, 24, 4, 16), (-100, 30, 1, 16), (36, 74, 0, 13), (-24, 22, 0, 14), (30, 26, 3, 13), (4, 38, 2, 12), (50, 8, 1, 14), (-71, 9, 9, 23))):
        if sh == 9 and p['burnt'] < .5: continue
        a, b = math.radians(ph), math.radians(el); n = A_([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)]); 
        if k not in tie: c_ = (E_ - c0) @ n / np.linalg.norm(E_ - c0, axis=1) + .5 * ((E_ - c0)[:, 1] > 20) * (sh == 9); c_[list(tie.values())] = -9; tie[k] = int(np.argmax(c_))
        r0 = E_[tie[k]] + A_([0, 16, 0.]); L = (30 if sh == 9 else 13) + sz * .9
        d = n * .55 + A_([.5 * math.sin(k * 2.4), 0, .6 * math.cos(k * 2.4) * (sh != 9) - .5]) + .30 * p['loose'] * A_([math.sin(t * .9 + k * 1.7), .3 * math.sin(t * .7 + k), math.cos(t * .8 + k * 2.1)]) + p['push'] * A_([1.6, .2, .3]) * (1 if k % 3 else .7); d = d / np.linalg.norm(d); d = d * (1 - h) + (dn + .25 * n) * h; d /= np.linalg.norm(d)
        s.cache['tag%d' % k] = (r0, r0 + d * L)
        x = np.cross(d, n + A_([0, .8, 0])); x /= np.linalg.norm(x); y = np.cross(x, d); tw = .5 * math.sin(t * .6 + k * 3); x = x * math.cos(tw) + y * math.sin(tw); y = np.cross(x, d); y = y if y @ (n + A_([0, .8, 0])) > 0 else -y; m = r0 + d * L; cs, sn = np.cos(q), np.sin(q)
        R_ = {0: 1 / np.maximum(np.abs(cs) / .62, np.abs(sn) / 1.05), 1: 1.15 / (np.abs(cs) / .72 + np.abs(sn)), 2: 0 * q + .85, 3: 1.05 * .5 / np.maximum(np.maximum(-sn, sn * .5 + np.abs(cs) * .87), .2), 4: .8 + .25 * np.cos(q * 6), 9: (1.15 / (np.abs(cs) / .72 + np.abs(sn))) * (1 + .10 * np.sin(q * 9) + .07 * np.sin(q * 15 + 1))}[sh] * sz
        rr = np.linspace(0, 1, 4)[:, None]; X = m + (rr * R_ * cs)[..., None] * x - (rr * R_ * sn)[..., None] * d; o.append((X, np.broadcast_to(y + .25 * x, X.shape).copy(), np.full(X.shape[:2], .95 if sh == 9 else .42), np.broadcast_to(q * 3, X.shape[:2]).copy(), np.broadcast_to(rr, X.shape[:2]).copy(), np.zeros((3, 40), np.bool_), 11 if sh == 9 else 10))
        l = np.linspace(0, 1, 6)[:, None] * (L - sz * .8); w = 1.7 if sh == 9 else .9; X = np.stack([r0 + l * d - w * x, r0 + l * d + .6 * y, r0 + l * d + w * x], 1); o.append((X, np.broadcast_to(y, X.shape).copy(), np.ones(X.shape[:2]), np.zeros(X.shape[:2]), np.ones(X.shape[:2]) * .5, np.zeros((5, 2), np.bool_), 12 if sh == 9 else 10))
    return o
def quad(c, x, y, n, u=.5, v=.5, kind=10):
    X = A_([[c - x + y, c + x + y], [c - x - y, c + x - y]], float); return (X, np.broadcast_to(A_(n, float), X.shape).copy(), np.ones((2, 2)), np.full((2, 2), float(u)), np.full((2, 2), float(v)), np.zeros((1, 1), np.bool_), kind)
BROWEND = 0.                                                            # 1: the brows begin in hairs (F7, where there is nothing but the eyes)
LOCKSOFT = 0.                                                           # 5: a lock seen edge-on does not choose a side (F2: one turned over for three drawings and lost its red)
def collar(s, open=0):
    """what she wears that stands up round the neck: outside, inside, and what closes it. In the body's space, not the head's"""
    w = dict(s.w['coat'], **(dict(gap=(52, -44), zf=-150, x1=122, buckle=0) if open and s.w['name'] == 'alison' else {})); a0, a1 = map(math.radians, w['gap']); q = np.linspace(0, 1, 90); a = a0 + (a1 + 2 * np.pi - a0) * q; v = np.linspace(0, 1, 14)[:, None]; bk = .5 - .5 * np.cos(a); zb = w['z0'] + 14 * bk; zt = w['zf'] + (w['zb'] - w['zf']) * bk ** .8; fl = v ** 1.3
    X = np.stack([(w['x0'] + (w['x1'] - w['x0']) * fl) * np.sin(a), -22 + (w['y0'] + (w['y1'] - w['y0']) * fl) * np.cos(a), zb + (zt - zb) * v], -1); n = normals(X); n = n * np.sign((n * (X - A_([0, -22, -140.]))).sum(-1, keepdims=True)); u = np.broadcast_to(np.where(q > .5, 999 + q, q), X.shape[:2]).copy(); V_ = np.broadcast_to(v, X.shape[:2]).copy(); f = np.zeros((13, 89), np.bool_)
    o = [(X, n, np.full(u.shape, 1.) * (.75 + .35 * np.sin(a * 5) ** 2), u, V_, f, 8), (X - n * 2.5, -n, np.full(u.shape, .40), u, np.minimum(V_, .8), f, 8)]
    if w['buckle']:
        y = -22 + w['y0'] * 1.06; c = A_([-8., y + 20, w['z0'] + 20]); n_ = A_([.1, 1, .15]); o.append(quad(c - A_([4, 3, 0]), A_([46., -7, 3]), A_([0, 0, 9.]), n_, 1, .5, 13))
        for dx, dz, hx, hz in ((-15, 0, 3, 18), (15, 0, 3, 18), (0, 15, 18, 3), (0, -15, 18, 3), (0, 0, 14, 1.6)): o.append(quad(c + A_([dx, 1.5 + max(dz, 0) * .8, dz]), A_([hx, 0, 0.]), A_([0, 0, hz * 1.]), n_))
    return o

# ------------------------------------------------------------------ the two of them
YOUNG = dict(name='alison', epaulettes=0, coat=dict(gap=(-14, -30), z0=-176, zf=-126, zb=-78, x0=58, x1=112, y0=60, y1=104, buckle=1), mm=152, key=(.58, .68, .45), smooth=.68, run=15., smear=.93, wavy=1.5, lower=-.035, jaw=.012, cheekw=.02, forehead=1.0, move=[((40, -42, 18, 18), (.5, 3.2, 0)), ((33, 24, 26, 9), (0, -1.6, .5)), ((0, -37, 13, 11), (-.8, -3.2, 2.4)), ((14, -38, 8, 9), (-2.6, -.4, 1.2)), ((24, -67, 12, 10), (-1.8, .6, 0)), ((0, -56, 16, 8), (0, 0, 1.2))],
 points=dict(b0=(0, 0, -2.4), b1=(0, 0, -4.0), b2=(0, 0, -5.2), b3=(0, 0, -4.4), b4=(0, 0, -1.2)), folds=[([(18, 8), (26, 10.4), (36, 10.2), (45, 6)], 1.0, .30, 'none', 0), ([(21, -40), (27, -48), (31, -57)], 3.2, 0, 'smile', .4), ([(22, -12.5), (30, -15), (40, -12)], 2.2, .0, 'smile', .5)],
 open=.98, tilt=.4, hood=0., cav=.36, look=-10, lash=2.3, lashlow=.8, wing=1.6, brow=3.6, pupil=3.0, iris=7.9, collar=-190, light=-1, soft=2.2, strand=.8, tone=[(17, -1, 6, 12, .16), (32, 13, 13, 5, .10)], glow=(.72, .45, .62), hair=bob,
 G=grade(SKIN=(1.0, .80, .33), LIP=(.9, .9, .4), BROW=(.6, 1., .1), HAIR=(1.15, 1., .1), TOOTH=(1.5, .7, .2), CLOTH=(.6, 1., .1)),
 **ramps({SKIN: [1, 2, 3, 9, 10], LIP: [0, 1, 2, 3], BROW: [0, 1, 2], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 4, 5, 5, 4], HOLE: [0, 0], TOOTH: [3, 9, 10], HAIR: [0, 0, 13], METAL: [1, 8, 9, 10], TRIM: [1, 2, 3], CLOTH: [0, 1, 2, 3], WALL: [0, 1, 2, 3], SASH: [3, 14, 15], CHAR: [3, 9, 10]}, (WALL, CLOTH, WHITE, IRIS, HAIR, LIP, BROW, SASH, CORD, CHAR)))    # SASH, CHAR: her skin in lamp light in steps, and the same without colour
OLDER = dict(name='navigator', epaulettes=1, coat=dict(gap=(20, -20), z0=-186, zf=-138, zb=-118, x0=56, x1=74, y0=56, y1=74, buckle=0), key=(.44, .82, .34), mm=140, smooth=.72, run=0., smear=0., wavy=0., lower=-.01, jaw=.02, cheekw=.045, forehead=0., move=[((40, -40, 16, 14), (0, 2.0, -1)), ((0, -36, 13, 10), (1.0, -.4, -1.2)), ((15, -38, 9, 8), (2.2, .4, -.4)), ((38, -86, 13, 12), (1.0, 1.8, -1.)), ((0, -67, 24, 11), (1.0, 2.0, 0)), ((40, 23, 16, 10), (0, .3, 1.8))],
 points=dict(b0=(0, 0, 3.6), b1=(0, 0, 2.2), cup=(0, 0, .6), cup0=(0, 0, .6), ub1=(0, 0, .8), li0=(0, .4, -.8), li1=(0, .4, -.8), sl0=(0, 1., 0), sl1=(0, 1., 0)),
 folds=[([(18, 7), (26, 8.8), (36, 8.4), (46, 3)], 1.1, .45, 'none', 0), ([(22, -41), (27, -48), (31, -56), (32, -63)], 4.2, .42, 'smile', .56), ([(20, -12), (29, -16), (39, -14)], 2.6, .45, 'smile', .3), ([(27, -72), (30, -79), (31, -86)], 2.6, .14, 'smile', .25),
        ([(50, 1), (56, 4), (61, 8)], .9, .12, 'smile', .8), ([(50, -2), (57, -3), (62, -4)], .9, .10, 'smile', .8), ([(49, -5), (55, -9), (59, -14)], .9, .05, 'smile', .7), ([(5, 14), (5.5, 20), (6, 26)], 1.1, .15, 'knit', .6),
        ([(0, 36), (14, 38), (30, 37)], 1.1, .10, 'brow', .5), ([(0, 45), (14, 47), (30, 45)], 1.1, .10, 'brow', .5)],
 open=.88, tilt=-.3, hood=.8, cav=.30, look=9, lash=2.1, lashlow=.4, wing=0., brow=1.9, pupil=2.8, iris=7.7, collar=-190, light=-1, soft=2.2, strand=.42, tone=[(17, -1, 6, 12, .05), (32, 13, 13, 5, .10)], glow=(.70, .45, .62), hair=cloud,
 G=grade(SKIN=(.77, .92, .33), LIP=(.82, .9, .42), BROW=(1.2, .8, .1), HAIR=(1.5, .62, .2), TOOTH=(1.5, .7, .2), CLOTH=(.6, 1., .1)),
 **ramps({SKIN: [0, 1, 2, 14, 15], LIP: [0, 1, 2, 3, 13], BROW: [1, 8, 9], LASH: [0, 0], WHITE: [1, 2, 3, 8, 9, 10], IRIS: [0, 0, 1, 2, 14], HOLE: [0, 0], TOOTH: [3, 9, 10], HAIR: [2, 8, 9, 10], CLOTH: [0, 1, 2, 3], METAL: [1, 8, 9, 10], TRIM: [2, 14, 14, 15], CHAR: [0, 2, 8], CORD: [0, 13, 13], SASH: [1, 2, 3], WALL: [0, 1, 2, 3]}, (WALL, CLOTH, WHITE, IRIS, HAIR, LIP, BROW, SASH, CORD, CHAR)))

# ------------------------------------------------------------------ in somebody else's picture
SLOT = dict(alison=32, navigator=48, steward=64, apprentice=88, admiral=112, captain=136)          # where the materials of each begin, in tables of 160 rows (more, if you move somebody further back: act5.SLOT['steward'] = 200). 0-31 are yours
PEOPLE = dict(alison=YOUNG, navigator=OLDER); FACES = {}
def person(d, like=None):
    """makes somebody known: a dict like YOUNG (name=...). person(d, like=OLDER): everything d does not say is taken from there. Returns the whole dict"""
    d = {**(like or {}), **d}; assert d['name'] in SLOT, d['name']; PEOPLE[d['name']] = d; FACES.pop(d['name'], None); return d
def tables(RAMP=None, NR=None, OWN=None):
    """your ramps (32 rows) with everybody's behind them -> RAMP, NR, OWN of 160 rows, for burin.engrave. Call it after person()"""
    N_ = max(160, max(SLOT[w] for w in PEOPLE) + NM); R = np.zeros((N_, 8), np.int64); n = np.full(N_, 2, np.int64); o = np.zeros(N_, np.int64)
    if RAMP is not None: k = min(32, len(NR)); R[:k, :RAMP.shape[1]] = RAMP[:k]; n[:k] = NR[:k]; o[:k] = OWN[:k]
    for w in PEOPLE.values(): a = SLOT[w['name']]; k = 16 if a < 64 else NM; R[a:a + k] = w['RAMP'][:k]; n[a:a + k] = w['NR'][:k]; o[a:a + k] = w['OWN'][:k]
    return R, n, o
def face(name):
    """the Face of somebody, made once in a process (about 2 s)"""
    if name not in FACES: FACES[name] = PEOPLE[name].get('cls', Face)(PEOPLE[name])
    return FACES[name]
def patch(s, inside, mat, lift=.5, tone=1., rule=None):
    """something ON the skin that moves with it (paint, a scar, a plate, cropped hair): inside(u, v) in mm of the net (u round from the middle of the face, + their right; v height; z = 0 the pupils) says how far inside its edge a place is (> 0: drawn).
    lift: mm off the skin. rule(u, v): along what it is ruled. For use in a hair function: it needs the skin of this very frame, s.S"""
    u, v = GPHI * U, GVV; d = np.asarray(inside(u, v), float) + 0 * u; far = d < -3
    return (s.S + s.N * lift, s.N, np.full(u.shape, 1.) * tone, (rule(u, v) if rule else v) + 0. * u, d, far[:-1, :-1] & far[1:, :-1] & far[:-1, 1:] & far[1:, 1:], 100 + mat)
def burnt_at(p, at, facing=(0, -1, 0), up=(0, 0, 1)):
    """where the burnt tag is in your space (metres), and where its cord is tied, for a head put with the same p, at, facing and up"""
    s = face('navigator'); locks(s, p, 'curls'); tags(s, p); f_ = A_(facing, float); u = A_(up, float); u /= np.linalg.norm(u); f_ = f_ - u * (f_ @ u); f_ /= np.linalg.norm(f_); B = np.stack([np.cross(f_, u), f_, u]); R = rot(p['yaw'], p['pitch'], p['roll'])
    r0, m = s.cache['tag%d' % 16]; return tuple(A_(at) + (R @ (q - PIV) + PIV) @ B / 1000 for q in (m, r0))
def put(M, T, F, K, Z, cam, who, at, p=None, facing=(0, -1, 0), up=(0, 0, 1), key=(.5, -.6, .5), kp=1., fill=None, fp=.30, amb=.12, light=-1, rim=None, coat=True, scale=1., soft=2.2, plane=0., steps=0, fade=0., stub=None):
    """Puts a head (with neck, hair, and with coat=True the collar and a piece of the shoulders) into your picture, in place, in front of whatever is farther away.
      M, T, F, K, Z  what burin.trace gave you (M int16). Then engrave with act.tables(RAMP, NR, OWN)
      cam            your burin.Cam, in metres.   who  the name of somebody known to person()
      at             the MIDDLE OF THE HEAD at the height of the eyes when her head is straight, in metres: the eyes are 0.070 IN FRONT of it, the nose 0.095, the back of the skull 0.085 behind. The head turns about a point 0.095 below and 0.022 behind it. The top of the shoulders is 0.19 below
      stub           (row, z), mm: the head has no shoulders; below that row of the net (-190: under the collar line) its neck runs to a point z below. For a head on a body that has a neck and clothes
      p              act.pose(...): expression, yaw / pitch / roll of the head against the body in degrees, gaze (a point in YOUR space, or None: straight ahead), hair: time (seconds, so that it drifts), fall 0 floats .. 1 hangs, fallt seconds since it was let go
      facing, up     her body's forward and up in your space: people stand on walls here. Hair falls along -up unless pose(down=...) says otherwise (in the body's space)
      key, fill, rim directions TOWARD the light in your space. light: the register of the last step (15 a lamp, 10 the engine, 12 the baton; -1 her own). rim = (direction, power, register)
      plane          over 0 (try .35): the skin that faces the key is one flat plane of its colour, with one edge; smaller is wider
      steps, fade    with plane, 'alison' only: steps=1 cuts the lit side in three (15 on what stands out, 14, and 3 along the shadow); fade 0..1 takes the yellow out of it until it is 10, 9, 3
    Only the part of the picture she covers is worked on, with fewer triangles when she is small. No shadow falls from your things on her or from her on them."""
    P = dict(p or pose()); f_ = A_(facing, float); u = A_(up, float); f_ = f_ - u * (f_ @ u) / (u @ u); f_ /= np.linalg.norm(f_); u = u / np.linalg.norm(u); B = np.stack([np.cross(f_, u), f_, u]); at = A_(at, float); k = 1000. / scale
    class C: pass
    c = C(); c.eye = B @ (cam.eye - at) * k; c.f, c.r, c.u, c.mm = B @ cam.f, B @ cam.r, B @ cam.u, cam.mm; H, W = M.shape; fp_ = cam.mm / 36 * W
    if P['gaze'] is not None: P['gaze'] = tuple(B @ (A_(P['gaze'], float) - at) * k)
    m = A_([0, -20, -30. if coat else 20.]); R_ = 370. if coat else 320.; e = m - c.eye; d = e @ c.f
    if d < 60: return
    x, y, r = W / 2 + fp_ * (e @ c.r) / d, H / 2 - fp_ * (e @ c.u) / d, fp_ * R_ / max(d - 100, 60); b = [int(max(0, x - r)), int(max(0, y - r)), int(min(W, x + r + 1)), int(min(H, y + r + 1))]
    if b[2] <= b[0] or b[3] <= b[1]: return
    lo = lambda v: tuple(B @ A_(v, float)); m_, t, f, kk, z = face(who).draw(W, H, P, c, key=lo(key), kp=kp, fill=lo(fill) if fill is not None else (-.75, .75, -.05), fp=fp, amb=amb, light=light, rim=(lo(rim[0]), *rim[1:]) if rim else None, box=b, lod=1 if r > 420 else 2 if r > 130 else 4, coat=coat, soft=soft, plane=plane, steps=steps, fade=fade, **(dict(stub=stub) if stub else {}))
    j, i = np.mgrid[b[1]:b[3], b[0]:b[2]]; z = z / k * np.sqrt(1 + ((i + .5 - W / 2) ** 2 + (H / 2 - j - .5) ** 2) / fp_ ** 2); s = (slice(b[1], b[3]), slice(b[0], b[2])); q = (m_ >= 0) & (z < Z[s])
    M[s][q] = m_[q] + SLOT[who]; T[s][q] = t[q]; F[s][q] = f[q]; K[s][q] = kk[q]; Z[s][q] = z[q]
# ------------------------------------------------------------------ what one puts on a head
def ears(tone=1.):
    """two plain ears, without rings"""
    return [(e[0], e[1], e[2] * tone) + tuple(e[3:]) for e in (ear(1)[0], ear(-1)[0])]
def lathe(rings, mat, around=(-180, 180), n=121, tone=1., yc=-8., rule=0):
    """a shape turned round the head: rings [(z in front, z behind, half width, front y, back y), ...] from below upward, mm -> one sheet of the material mat. rule 0: ruled round the head, 1: up and down"""
    r = np.asarray(rings, float); a = np.radians(np.linspace(*around, n))[None]; c, s_ = np.cos(a), np.sin(a); zf, zb, xs, yf, yb = (r[:, k][:, None] for k in range(5)); z = zb + (zf - zb) * (.5 + .5 * c); X = np.stack([xs * s_, np.where(c > 0, yc + (yf - yc) * c, yc + (yc - yb) * c), z + 0 * a], -1); N_ = normals(X) if len(r) > 1 else None
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, n // 2], axis=0), axis=1))][:, None]; o = np.ones(X.shape[:2]); return (X, N_, o * tone, (np.degrees(a) * 1.3 if rule else l) * o, o, np.zeros((len(r) - 1, n - 1), np.bool_), 100 + mat)
def peaked(low=40, cap=CAP, band=BAND, peak=PEAK):
    """an officer's cap: band, crown that flares, flat top, a peak that shades the eyes. low: how high over the pupils it sits in front, mm"""
    z = low; lin_ = lambda a, b, k: [tuple(p + (q - p) * t for p, q in zip(a, b)) for t in np.linspace(0, 1, k)]
    b0, b1 = (z, z - 2, 78, 93, -101), (z + 20, z + 16, 79, 95, -102); c0, c1, c2 = b1, (z + 66, z + 48, 101, 118, -112), (z + 74, z + 55, 98, 113, -106)
    p0, p1 = (z + 4, z + 4, 78, 94, 94), (z - 13, z + 4, 84, 134, 94)
    return [lathe(lin_(b0, b1, 5), band), lathe(lin_(c0, c1, 8) + lin_(c1, c2, 4)[1:], cap, rule=1), lathe(lin_(c2, (z + 80, z + 79, 1, -7, -9), 9), cap, tone=.8), lathe(lin_(p0, p1, 8), peak, around=(-64, 64))]
