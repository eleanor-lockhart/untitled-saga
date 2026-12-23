"""D2: the pit from above. Eight rings, forty people with lights, and a hole. The last frame: ring centre (.5 W, .52 H), outermost ring radius .62 H (T1 takes over there).
RINGS: the radii of the eight rings on the last frame, as shares of H (outermost first)."""
from digkit import *
N8, R0, DR, ST = 8, 12., 1.28, 1.05                                                        # rings, outer radius, width of a step, its height
def rad(k): return R0 - DR * k
@njit(fastmath=True, inline='always')
def wob(a, k): return .10 * math.sin(a * 5 + k * 1.7) + .06 * math.sin(a * 13 + k * 3.1) + .04 * math.sin(a * 29 + k)
@njit(fastmath=True)
def pit(x, y, z, E):
    """E: the edge of each of the nine steps, by angle (edges())"""
    r = math.sqrt(x * x + y * y); u = (math.atan2(y, x) / (2 * math.pi) + .5) * 4096; i = int(u); f = u - i; i = min(i, 4095); d = 1e9
    for k in range(9):
        p = E[k, i] * (1 - f) + E[k, i + 1] * f - r; q = z + 1.05 * k; d = min(d, math.sqrt(max(p, 0.) ** 2 + max(q, 0.) ** 2) + min(max(p, q), 0.))
    return d
@njit(fastmath=True)
def edges():
    E = np.zeros((9, 4097))
    for k in range(9):
        for i in range(4097): a = (i / 4096. - .5) * 2 * math.pi; E[k, i] = 12. - 1.28 * k + wob(a, k) if k < 8 else 1.75 + .3 * wob(a, 9)
    return E
EDGES = edges()
@njit(fastmath=True)
def pit_(x, y, z, calm):
    r = math.sqrt(x * x + y * y); a = math.atan2(y, x); d = 1e9
    for k in range(9):
        R = 12. - 1.28 * k + wob(a, k) * calm if k < 8 else 1.75 + .3 * wob(a, 9); top = -1.05 * k; p, q = R - r, z - top; b = math.sqrt(max(p, 0.) ** 2 + max(q, 0.) ** 2) + min(max(p, q), 0.); d = min(d, b)
    return d
@njit(parallel=True, fastmath=True)
def ground(M, T, F, K, Z, C, sx0, sy0, L, S, calm, part=0):
    """L: lamps (x, y, z, power). S: who throws a shadow (x, y, z of the feet, height)"""
    H, W = M.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W - sx0, (H / 2 - j - .5) / W - sy0; dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            t = max((1. - C[2]) / dz, 0.) if dz < 0 else 1e9
            if t > 1e8: continue
            for _ in range(120):
                d = pit(C[0] + dx * t, C[1] + dy * t, C[2] + dz * t, calm)
                if d < .012: break
                t += d * .9
                if C[2] + dz * t < -30: break
            x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; Z[j, i] = t
            if z < -9.6: M[j, i] = HOLE; continue
            e = .02; g = pit(x, y, z, calm); nx, ny, nz = pit(x + e, y, z, calm) - g, pit(x, y + e, z, calm) - g, pit(x, y, z + e, calm) - g; n = ln(nx, ny, nz) + 1e-9; nx /= n; ny /= n; nz /= n
            r = math.sqrt(x * x + y * y); a = math.atan2(y, x); bump = vn(x * 2.3, y * 2.3 + z) * .6 + vn(x * 7, y * 7 + z * 3) * .4; flat = nz > .6; dep = clamp(1 + z / 12., .15, 1.)
            tone = (.20 if flat else .07) * dep * (.4 + 1.2 * bump)
            if flat:                                                                        # the lip of every step catches the sky
                k = min(math.floor(-z / 1.05 + .5), 8.); R = 12. - 1.28 * k + wob(a, k)  if k < 8 else 1.75 + .3 * wob(a, 9); u = r - R; tone += (.62 - .035 * k) * clamp(1.15 - u / .16, 0., 1.) * (.75 + .5 * bump)
                if k == 0: tone *= clamp(1.6 - (r - 12) / 9, .15, 1.)
            if part == 1: tone = 0.
            for q in range(L.shape[0] if part != 2 else 0):
                lx, ly, lz = L[q, 0] - x, L[q, 1] - y, L[q, 2] - z; D = ln(lx, ly, lz)
                if D > 5.5: continue
                nl = (nx * lx + ny * ly + nz * lz) / D
                if nl <= 0: continue
                v = L[q, 3] * nl / (1 + (D / 1.7) ** 2) * clamp((5.5 - D) / 2, 0., 1.)
                if v < .03: continue
                sh = 1.
                for s in range(1, 7):
                    f = s / 7.
                    if pit(x + nx * .05 + lx * f, y + ny * .05 + ly * f, z + nz * .05 + lz * f, calm) < .0: sh = 0.; break
                if sh > 0:
                    for s in range(S.shape[0]):
                        if abs(S[s, 0] - x) > 5 or abs(S[s, 1] - y) > 5: continue
                        ax, ay = S[s, 0] - x, S[s, 1] - y; f = clamp((ax * lx + ay * ly) / (lx * lx + ly * ly + 1e-9), 0., 1.)
                        if f <= .02 or f >= .97: continue
                        w = math.hypot(ax - f * lx, ay - f * ly); zz = z + f * lz
                        if w < .20 and S[s, 2] - .1 < zz < S[s, 2] + S[s, 3]: sh = 0.; break
                tone += v * sh * (.7 + .6 * bump)
            M[j, i] = EARTH; T[j, i] = tone; F[j, i] = r * 15 + 1.2 * vn(x * 1.5, y * 1.5) if flat else a * r * 9
def crew():
    """who is where: ring, angle, what they do, which phase. do: 0 digs, 1 carries, 2 stands with a lamp"""
    r = np.random.default_rng(12); out = []
    for k, n in enumerate((10, 8, 7, 6, 5, 4, 3, 1)):
        for i in range(n): out.append((k, 2 * math.pi * (i + r.uniform(-.28, .28)) / n + k * .7, 0 if r.random() < .68 else 1, r.uniform(0, 1), i % 2 == 0 or k > 5))
    return out
CREW = crew(); HERO = 13
def man(k, a, do, ph, t, i):
    """a small person of a few boxes: triangles and what they are made of"""
    R = rad(k) + (.62 if k else 1.0); z = -ST * k; u = (t * .72 + ph) % 1.; swing = sm(0, .22, u) - sm(.45, .62, u); lift = sm(.62, .8, u) - sm(.9, 1, u); out = np.array([math.cos(a), math.sin(a), 0]); al = np.array([-out[1], out[0], 0]) * (1 if i % 2 else -1); walk = 0.
    if do == 1: a2 = a + (1 if i % 2 else -1) * .045 * (t - 1.5) * 12 / R; out = np.array([math.cos(a2), math.sin(a2), 0]); al = np.array([-out[1], out[0], 0]) * (1 if i % 2 else -1); walk = math.sin(t * 7 + ph * 6)
    f = out * R + np.array([0, 0, z]); up = np.array([0, 0, 1.]); fw = al if do == 1 else -out * .35 + al * .94; fw /= np.linalg.norm(fw); sd = np.cross(fw, up); bend = .45 + .35 * swing if do == 0 else .22; hip = f + up * .86; ch = hip + up * .56 * math.cos(bend) + fw * .56 * math.sin(bend); hd = ch + up * .20 + fw * (.08 + .1 * bend)
    V, m = [], []
    def add(v, mm): V.append(v); m.append(np.full(len(v), mm))
    for q in (-1, 1): add(beam(f + sd * .11 * q + fw * (.24 * q if do == 0 else .26 * walk * q), hip + sd * .09 * q, .075, .10, side=sd), CLOTH)
    add(beam(hip - up * .04, ch + up * .06, .17, .25, .11, .13, sd), CLOTH); add(beam(hd - up * .11, hd + up * .13, .11, .10, side=sd), SKIN)
    if do == 0:
        g = ch + fw * (.50 - .1 * lift) - up * (.34 - .55 * lift); tip = g + fw * (.45 + .2 * lift) - up * (.62 - .75 * lift - .10 * (1 - swing)); top = g - (tip - g) * .75
        add(beam(top, tip, .022, .022, side=sd), IRON); add(beam(tip - (tip - g) * .1, tip + (tip - g) * .35, .13, .09, .03, .03, sd), BLADE)
    else: g = ch + fw * .36 - up * .30; add(beam(g - up * .13, g + up * .16, .20, .24, .16, .2, sd), EARTH); tip = None
    for q in (-1, 1): add(beam(ch + sd * .24 * q, g + sd * (.06 if do == 0 else .2) * q, .075, .055, side=up), ORANGE if i == HERO and q == 1 else CLOTH)
    return (np.concatenate(V) - f) * 1.35 + f, np.concatenate(m), f, tip, u
DEND = 28.7
def camera(t, W=1920, H=1080):
    """-> cam, shift: from the rim, leaning over, to straight down the hole. The shift puts the centre at .52 H"""
    u = keys(t, (0, 0.), (.5, .0), (3.42, 1.), (4, 1.)); u = .06 * min(t / .5, 1) * (1 - u) + u; el = math.radians(mix(33, 90, u ** .85)); mm = 30.; D = mix(24.5, 1600 * R0 / (.62 * 1080), u) + 6.5 * math.sin(math.pi * u ** 1.3); c = np.array([0, 0, mix(-3.5, 0., u)]); eye = c + D * np.array([0, -math.cos(el), math.sin(el)]); return aim(eye, c, mm, up=(0, math.sin(el), math.cos(el))), -.02 * H / W * sm(.0, 1, u)
def D2(t, W, H, ss=2):
    t2 = two(t); cam, sh = camera(t, W, H); C = cam.row(); B = blank(W, H, ss); ppl = [man(*c[:4], t2, i) for i, c in enumerate(CREW)]; lamps = []
    for i, c in enumerate(CREW):
        if c[4]: a = c[1] + .8 / rad(c[0]); R = rad(c[0]) + .95; lamps.append((R * math.cos(a), R * math.sin(a), -ST * c[0] + 1.7, 1.7))
    LP = np.array(lamps); S = np.array([(*p[2], 2.3) for p in ppl]); ground(B.M, B.T, B.F, B.K, B.Z, C, 0., sh, LP, S, EDGES, 2); lo = blank(W, H, 1); ground(lo.M, lo.T, lo.F, lo.K, lo.Z, C, 0., sh, LP, S, EDGES, 1); B.T += np.repeat(np.repeat(lo.T, ss, 0), ss, 1) * (B.M == EARTH)          # the lamps at half the fineness, the edges of the steps at the whole
    cs = aim(cam.eye, cam.eye + cam.f, cam.mm, up=cam.u); cs.f = cam.f - cam.u * 0; f0 = cam.f * (cam.mm / 36) - cam.u * sh; cs.f = f0 / (cam.mm / 36); V, m = [], []
    for v, mm, *_ in ppl: V.append(v); m.append(mm)
    for x, y, z, _ in lamps: p = np.array([x, y, z]); V.append(beam(p - (0, 0, 1.7), p, .025, .025)); m.append(np.full(12, IRON)); V.append(beam(p - (0, 0, .02), p + (0, 0, .22), .11, .09)); m.append(np.full(12, LAMP))
    V = np.concatenate(V); m = np.concatenate(m); c = V.mean(1); near = np.argsort(((c[:, None] - LP[None, :, :3]) ** 2).sum(-1), 1)[:, 0]
    for q in range(len(LP)):
        k = near == q
        if k.any(): tris(B, cs, V[k], m[k], [light(1, LP[q, :3], 1.6, -1, 1.6), light(0, (-.3, .5, .8), .30, -1)], amb=.10, freq=60.)
    B.T[B.M == BLADE] = .8 + .19 * math.sin(int(t * 12) * 2.1); img = ink(B); glow(img, (B.M == LAMP) * 1., 10, ss, H, .8, ((5, .9), (16, .5), (60, .3))); glow(img, (B.M == BLADE) * 1., 12, ss, H, 1., ((4, .9), (14, .8))); return burin.down(img, ss)
RINGS = [1600 * rad(k) / (DEND + ST * k) / 1080 for k in range(N8)]
