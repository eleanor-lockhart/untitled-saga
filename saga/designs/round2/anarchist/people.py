"""One person, in four sets of clothes. A version is a pose, a pile of patterns, a mask, and what things are made of."""
from mask import *
from garments import *
from light import *
import hashlib, inspect, time
HO, NH, SHOW = 460, 26, 640                                                                                                                    # two hoses; SHOW: + 0 right hand, + 1 left hand, + 2 bare forearms, + 3 hoses, + 4 bare neck
LEN = 650                                                                                                                                      # pattern lengths, so that a hem knows it is one: + part
SHIRT, GLOVE, BOOTM, SOLEM, NECKM, HOSEM, ROLL, CLO = 35, 36, 37, 38, 39, 29, 19, 40                                                                                # CLO + part: the cloth; + 10: its inside; + 20: a second colour
@njit(fastmath=True)
def solids(x, y, z, P):
    d, m = headgear(x, y, z, P)
    q = cap(x, y, z, P[C7], P[C7 + 1], P[C7 + 2] - .1, P[HED], P[HED + 1] + .012, P[HED + 2] - .07, .052, .049)
    if q < d: d = q; m = NECKM
    if P[SHOW + 3] > 0:
        for k in range(2):
            q, a = hose(x, y, z, P[HO + k * 90:], .0142)
            if q < d: d = q; m = HOSEM
    for k in range(2):
        if P[SHOW + k] > 0:
            q = fingers(x, y, z, P, HAR if k == 0 else HAL); e, w = (ELR, WRR) if k == 0 else (ELL, WRL)
            c = cap(x, y, z, P[w], P[w + 1], P[w + 2], P[w] * .72 + P[e] * .28, P[w + 1] * .72 + P[e + 1] * .28, P[w + 2] * .72 + P[e + 2] * .28, .0275, .033); q = smin(q, c, .015)
            if q < d: d = q; m = GLOVE
        elif q < 9:
            e, w = (ELR, WRR) if k == 0 else (ELL, WRL); q = cap(x, y, z, P[w], P[w + 1], P[w + 2], P[w] * .5 + P[e] * .5, P[w + 1] * .5 + P[e + 1] * .5, P[w + 2] * .5 + P[e + 2] * .5, .024, .034)
            if q < d: d = q; m = GLOVE
    if P[SHOW + 5] > 0:                                                                                                                          # what is worn under an open coat
        q = trunk(x, y, z, P, .001)
        if q < d: d = q; m = SHIRT
    if P[SHOW + 6] > 0:                                                                                                                          # a jacket's sleeves, knotted in front: a roll round the waist and a knot
        a, b, c = local(x, y, z, P, PEL, PELF); c -= .100; th = math.atan2(a, -b); ex = math.hypot(a / 1.16, b) - .134; q = math.hypot(ex, (c + .012 * math.cos(th)) * .72) - .026 - .0045 * math.sin(th * 9 + c * 60)
        q = smin(q, ell(a - P[SHOW + 7], b + .158, c + .008, .042, .030, .040) - .004 * math.sin(a * 110 + c * 90), .012)
        if q < d: d = q; m = ROLL
    if P[SHOW + 2] > 0:
        q = arms(x, y, z, P, .001)
        if q < d: d = q; m = SHIRT if P[SHOW + 2] > 1.5 else SKIN
    if z < .5:
        q, s = boots(x, y, z, P)
        if q < d: d = q; m = SOLEM if s else BOOTM
    return d * .92, m
@njit(fastmath=True)
def lines(x, y, z, nx, ny, nz, m, P):
    if m in (GLOVE, BOOTM, SOLEM): return (z - y * .6) * 120
    if m == NECKM: return z * 120
    if m == SHIRT: return (z + x * .6) * 130
    if m == ROLL: return (x + z * 1.5) * 110
    if m == HOSEM:
        a = hose(x, y, z, P[HO:], .0142); b = hose(x, y, z, P[HO + 90:], .0142); return (a[1] if a[0] < b[0] else b[1]) / .0135 * 2 + .25
    return head_phase(x, y, z, m, P)
def assemble(v):
    """walk the pose, hang the clothes; remembered on disk by what went in. late: what is put on last, once they have settled"""
    src = ''.join(inspect.getsource(sys.modules[k]) for k in ('garments', 'cloth', 'figure')) + inspect.getsource(boot.py_func); fr = walk(v['poses'], v.get('steps', 14)); P = fr[-1]; ms = []
    for wear, frames, sim in ((v['wear'], fr, v.get('sim', {})), (v.get('late', []), np.array([P, P]), {**dict(sub=600, move=.1, settle=1.4, h=.0105), **v.get('latesim', {})})):
        if not wear: continue
        key = hashlib.md5((repr(v['poses']) + repr(wear) + repr(sim) + repr(v.get('finish')) + src).encode()).hexdigest()[:12]; f = ROOT / f'out/designs2/wip/anarchist/cache/{key}.npz'
        if f.exists(): ms.append(np.load(f, allow_pickle=True)['m'].item()); continue
        t = time.time(); g = Cloth()
        for name, kw in wear: globals()[name](g, frames[0], **kw)
        g.done(); drape(g, flesh, frames, pinframe, **sim); m = finish(g, **v.get('finish', {})); print('  hung in %.0f s' % (time.time() - t), flush=True); f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, m=np.array(m, object)); ms.append(m)
    
    for q in ms: vi = q['f'][q['part'] == VEST]; q['v'][vi.ravel()] -= q['n'][q['part'] == VEST].reshape(-1, 3) * 0; s_ = np.unique(vi); q['v'][s_] += (P[W0:W0 + 3] + V(0, 0, .15) - q['v'][s_]) * .09                  # what is under a coat stays under it
    n = np.cumsum([0] + [len(m['v']) for m in ms]); m = {k: np.concatenate([q[k] + (n[i] if k == 'f' else 0) for i, q in enumerate(ms)]) for k in ms[0]}; return P, m, None
def fit(v, P, m=None):
    """what the pose vector has to know besides the pose"""
    o = dict(kind=0, glass=1, cap=1, open=.075, gx=0, gz=0, filters=1); o.update(v.get('mask', {})); P[OPT:OPT + 7] = [o[k] for k in ('kind', 'glass', 'cap', 'open', 'gx', 'gz', 'filters')]
    s = dict(handr=1, handl=0, skin=0, hoses=1, neck=0, shirt=0, roll=0); s.update(v.get('show', {})); P[SHOW:SHOW + 7] = [s[k] for k in ('handr', 'handl', 'skin', 'hoses', 'neck', 'shirt', 'roll')]; P[SHOW + 7] = -.035
    for k, sg in enumerate((-1, 1)):
        a = on_head(P, sg * .56, .50, -.62); b = on_head(P, sg * .70, .12, -.95); sh = P[SHR if sg < 0 else SHL:][:3]; c = P[C7:C7 + 3]; up = v.get('hoselift', .035)
        p = [a, b, on_head(P, sg * .74, -.20, -1.22) * .6 + (c * .5 + sh * .5 + V(0, -.03, .085)) * .4, c * .52 + sh * .48 + V(0, .015, .070 + up), c * .56 + sh * .44 + V(0, .105, .015 + up), c * .62 + sh * .38 + V(0, .150, -.10)]; p = v.get('hosepath', lambda P, sg, p: p)(P, sg, p)
        q, L = tube(p, .014, NH); P[HO + 90 * k:HO + 90 * k + 2] = NH, L; P[HO + 90 * k + 2:HO + 90 * k + 2 + 3 * NH] = q.ravel()
    for part, l in v.get('len', {}).items(): P[LEN + part] = l
    P[LEN + 9] = v.get('mend', 0); P[LEN + 10] = 0; P[LEN + 13] = v.get('band', 0)
    if v.get('pocket') and m is not None:                                                                                                       # a patch pocket, sewn on where the hand went in
        q = m['part'] == JACKET; c = m['v'][m['f'][q]].mean(1); w = P[WRL:WRL + 3]; w = w + unit(w - P[ELL:ELL + 3]) * .01; k = np.argmin(np.linalg.norm(c - w, axis=1)); P[LEN + 10:LEN + 13] = 1, *m['uv'][q][k].mean(0)[:2]
    return P
W1, W2 = 1, 2
def panel(v, P, mesh, cam, W, H, ss, az, key, rim, lamp=None, k=(1., .8, 0., .16), pitch=6., back=None, ramps=None, scene=solids, soft=(10, 22), n=(20, 12), quiet=1.2, paint=None, raw=False, expo=None):
    w, h = W * ss, H * ss; Lm = np.zeros((0, 4)) if lamp is None else lamp; e = .5 / cam.mm * 36 / w
    M, L, F, Z, N = see(scene, scene, lines, paint or v['paint'], w, h, cam.row(), P, *mesh, patch(turn(key, az), soft[0], n[0]), patch(turn(rim, az), soft[1], n[1]), Lm, dome(64), .28, .35, 30., e)
    if raw: return M, L, F, Z, N
    L[..., 3] *= np.where(M >= CLO, .20, np.where(M == PLATE, .30, np.where((M == CAP) | (M == HOSEM) | (M == DISC) | (M == RIMG), .32, np.where((M == SNOUT) | (M == RUBBER) | (M == FILTER) | (M == FCAP), .62, 1.)))); skin = (M >= SKIN) & (M <= PUPIL)
    if P[SHOW + 2] != 1 and not v.get('eyekey'): L[..., 1][skin] = 0; L[..., 2][skin] = 0                                                                            # behind the glass only the near lamp counts
    for q, x in {**v.get('expo', {}), **(expo or {})}.items(): L[..., 1][M == q] *= x
    T, K = mix(M, L, *k); T = soften(M, T, quiet * ss * H / 1080); T[M == GLINT] = 1; j, i = np.mgrid[:h, :w].astype(np.float32); bg = M < 0
    if back is not None:
        b, f = back(i / h, (h - j) / h)
        if v.get('ground', True):
            q = burin.rays(cam, w, h); t_ = -cam.eye[2] / np.minimum(q[..., 2], -1e-4); gx, gy = cam.eye[0] + q[..., 0] * t_, cam.eye[1] + q[..., 1] * t_; dk = np.zeros((h, w), np.float32)
            for a_, f_ in ((ANR, FR), (ANL, FL)):
                cx, cy = P[a_] + P[f_] * .06, P[a_ + 1] - P[f_ + 1] * .06; u_ = (gx - cx) * P[f_] - (gy - cy) * P[f_ + 1]; v_ = (gx - cx) * P[f_ + 1] + (gy - cy) * P[f_]; dk = np.maximum(dk, np.exp(-((u_ / .24) ** 2 + (v_ / .15) ** 2)))
            b = np.where((q[..., 2] < -1e-3) & (t_ < 30), b * (1 - .85 * dk), b)
        M[bg] = 90; T[bg] = b[bg]; F[bg] = f[bg]; K[bg] = -1
    return burin.down(cut(M, T, F, K, {90: ([0, 1, 2, 3],), **(ramps or v['ramps'])}, pitch * ss), ss)
def wall(cx, cy, r, lo=.22, hi=.92, sq=1.):
    """the backdrop: a dark wall with one soft light on it, behind the side the sun misses"""
    def f(x, y): q = np.hypot((x - cx) * sq, y - cy) / r; return lo + (hi - lo) * np.exp(-q ** 2), y * 150 + 0 * x
    return f
def sheet(v, out, scale=1., ss=2, only=''):
    W, H = int(1920 * scale), int(1080 * scale); wl = W // 3; Wr = W - wl; P, m, _ = assemble(v); P = fit(v, P, m); mesh = pack([m]); ims = []; t = time.time()
    if only != 'head':
        P[OPT + 1] = 1; at = V(*v.get('at', (-.05, 0, .945))); D = 7.5; az = v.get('az', 30); cam = Cam(eye(V(at[0], at[1], v.get('low', .85)), az, D, 0.), at, .885 * H / wl * D / 1.90 * 36)
        ims.append(panel(v, P, mesh, cam, wl, H, ss, az, v.get('sun', (-.84, -.38, .50)), v.get('rim', (.84, .50, .05)), k=v.get('mix', (.95, .75, 0, .2)), pitch=4.6 * scale + 1.2, back=wall(*v.get('wall', (.50, .30, .42)))))
    if only != 'body':
        P[OPT + 1] = 0; hc = P[HED:HED + 3]; at = hc + V(*v.get('hat', (.0, 0, -.045))); D = 2.4; az = v.get('haz', 31); cam = Cam(eye(at, az, D, v.get('hup', -.10)), at, H / Wr * D / v.get('tall', .50) * 36); f = P[HM + 3:HM + 6]; X = P[HM:HM + 3]; U = P[HM + 6:HM + 9]
        dash = hc + SK * (f * v.get('dash', (4.2, 1.0, -1.3))[0] + X * v.get('dash', (4.2, 1.0, -1.3))[1] + U * v.get('dash', (4.2, 1.0, -1.3))[2]); lamp = np.column_stack([ball(dash, .05, 16), np.full(16, .55)])
        ims.append(panel(v, P, mesh, cam, Wr, H, ss, az, v.get('headsun', (-.80, -.45, .52)), v.get('headrim', (.80, .55, .15)), lamp, k=v.get('headmix', (1.0, .7, 1.5, .2)), pitch=6.4 * scale + 1.2, back=wall(*v.get('hwall', (1.05, .40, .75))), n=(28, 14), expo=v.get('headexpo')))
    img = np.hstack(ims)
    if len(ims) == 2: g = max(2, int(4 * scale)); img[:, wl - g:wl + g] = (burin.SRGB[0] * 255).astype(np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), img[..., ::-1]); print(out, '%.0f s' % (time.time() - t)); return img
@njit(fastmath=True)
def sew(part, u, v, vs, x, y, z, inside, rim, P):
    """what is on the cloth itself: hems, seams, mends. Lines run across the weave, so that they ride over every fold"""
    m = CLO + part; s = 1.; f = vs * 95; L = P[LEN + part]
    if inside: return m + 10, .55, f
    if L > 0 and L - .034 < v < L - .028: s = .35                                                                                            # the hem, turned up and stitched
    if part == TROUSER:
        if abs(u) < .0022: s = .4                                                                                                             # the outer seam
        q = u + .058 - (v - .045) * .28                                                                                                        # the pocket: a slanted mouth, its edge stitched
        if .045 < v < .215 and abs(q) < .0035: s = .15
        if .045 < v < .215 and abs(q + .016) < .0016: s = .5
        if P[LEN + 9] > 0 and x > P[KNR] * .5 + P[KNL] * .5:
            a, b = abs(u + .085), abs(v - .615)
            if a < .078 and b < .098: m = CLO + 20 + part; s = .45 if (a > .072 or b > .092) else 1.
    if P[LEN + 13] > 0 and rim == 0 and (part == JACKET or part == SLEEVEL or part == SLEEVER) and m < CLO + 20:                                  # the reflecting band of a working coat, dull with washing
        b = abs(v - (.50 if part == JACKET else .30)) if part != JACKET else abs(v - .50 - abs(u) * 0.)
        if b < .026: m = CLO + 20 + part; s = .45 if b > .0225 else 1.
    if part == JACKET and rim == 0:
        if abs(u) < .0025 and y < 0: s = .3
        if P[LEN + 10] > 0 and y < P[W0 + 1] + .12:
            a, b = u - P[LEN + 11], v - P[LEN + 12] - .095
            if abs(a) < .092 and abs(b) < .105 and (abs(a) > .087 or abs(b) > .100): s = .30
            if abs(a) < .092 and -.105 < b < -.097: s = .05
    if part == SLEEVEL or part == SLEEVER:
        if v < .006: s = .35
        if L > 0 and v > L + .001: m = CLO + 20 + part                                                                                          # past the end of the sleeve is the cuff, turned back, lining out
    return m, s, f
CLOTHR = ([0, 1, 2, 2, 8, 9, None], [0, 1, 2, 2, 3], [0, 1, 2, 14, 14]); DARKR = ([0, 1, 2, 2, 3, 8, 9], [0, 1, 2, 2, 3], [0, 1, 2, 14]); ORANGER = ([0, 2, 2, 14, 14, 14, 14, None], [0, 2, 14, 14, 14], [0, 2, 14, 15]); PALER = ([0, 1, 8, 9, 9, None], [0, 1, 2, 3, 3], [0, 2, 8, 14, 15]); INR = ([0, 0, 1, 1, 2],)
BASE = {NECKM: ([0, 1, 2],), SKIN: ([0, 1, 2, 3], [0, 1, 2], [0, 2, 14, 14, 15]), LID: ([0, 1, 2, 3], [0, 1, 2], [0, 2, 14, 14]), WHITE: ([1, 8, 9], [1, 2, 3], [2, 9, 10, 10]), IRIS: ([0, 1, 2], [0, 1], [0, 2, 14]), PUPIL: ([0, 0],),
 PLATE: ([1, 2, 8, 9, 10, 10], [1, 2, 3, 3, 3], [1, 2, 8, 9, 10, 10]), BARREL: ([0, 0, 1, 2, 8], [0, 1, 2], [0, 1, 2, 14]), RIMG: ([0, 1, 8, 9, 10], [0, 1, 2, 3], [0, 8, 9, 15]), GLASSM: ([1, 1, 2, 3], [1, 2], [1, 2]), RUBBER: ([0, 0, 1, 2, 8], [0, 1, 2], [0, 1, 2, 14]),
 SNOUT: ([0, 1, 14, 14, 14, 10], [0, 2, 14], [0, 2, 14, 15]), SLOTM: ([0, 0],), FILTER: ([0, 1, 8, 8, 9, 10], [0, 1, 2, 3], [0, 1, 8, 14]), FCAP: ([0, 1, 8, 9, 10], [0, 1, 2, 3], [0, 1, 8, 14]), HOSEM: ([0, 0, 1, 2, 8, 9], [0, 1, 2, 3], [0, 1, 2, 14]), CAP: ([0, 1, 2, 2, 3, 9], [0, 1, 2], [0, 1, 2]),
 DISC: ([0, 1, 8, 9, 10], [0, 1, 2, 3], [0, 1, 8]), STRAP: ([0, 0, 1, 8], [0, 1, 2], [0, 1]), GLINT: ([10, 10],), GLOVE: PALER, SHIRT: DARKR, ROLL: ORANGER, BOOTM: DARKR, SOLEM: ([0, 1, 2, 8, 9], [0, 1, 2])}
def cli(v, n, a=None):
    a = sys.argv[1:] if a is None else a; only = 'head' if '--head' in a else 'body' if '--body' in a else ''; small = '--small' in a
    sheet(v, ROOT / (f'out/designs2/anarchist_{n}.png' if not small and not only else f'out/designs2/wip/anarchist/a{n}{only}.png'), .5 if small else 1., 2, only)
