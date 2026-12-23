"""Things: O1 to O8, W1, W2. Everything here is parts (kitbag.py) and hands (saga/hand.py)."""
from kitbag import *
import functools
from ease import sm, mix, two, keys
A_ = np.array; U = (0, 0, 1); lerp = lambda a, b, u: A_(a, float) * (1 - u) + A_(b, float) * u
def unit(v): v = A_(v, float); return v / np.linalg.norm(v)
def rot(v, ax, a): v = A_(v, float); k = unit(ax); return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1 - math.cos(a))
RA2 = {33: [0, 1, 11, 12], 34: [0, 1, 2, 3], 35: [0, 1, 2, 14], 36: [0, 1, 8, 9, 10]}
for m_, r_ in RA2.items(): ramp(m_, r_)
def ground(W, H, ss=2, at=(.5, .5), size=(.6, .7), top=.7, m=34, floor_=.10):
    """a soft pool of light on nothing in particular, ruled level: so that a dark thing has an edge"""
    h, w = H * ss, W * ss; Y, X = np.mgrid[:h, :w].astype(np.float32); q = np.hypot((X / w - at[0]) / size[0], (Y / h - at[1]) / size[1]); return np.full((h, w), m, np.int16), (floor_ + (top - floor_) * np.exp(-q * q * 2.2)).astype(np.float32), Y / (6.6 * ss * W / 1920)
def cuff(P, m=LEATHER, a=.045, off=.095, L=.10):
    f = P[16] * P[3:6] + P[17] * P[6:9] + P[18] * P[9:12]; c = P[0:3] + f * (off + L); return [part(LIMB, c, f, (0, .1, 1) if abs(f[2]) < .9 else (1, 0, 0), 1, a * .92, a, L, m=m), part(TORUS, P[0:3] + f * (off - .008), f, (0, .1, 1) if abs(f[2]) < .9 else (1, 0, 0), 1, a * .95, .0065, m=TRIM)]
def rings(P, which=((0, .55), (2, .5), (3, .55))):
    out = []
    for i, u in which: a, b = HD.where(P, i, 0), HD.where(P, i, 1); d = unit(b - a); out.append(part(TORUS, a + (b - a) * u, d, (0, .2, 1) if abs(d[2]) < .9 else (1, 0, 0), 1, .0098, .0028, m=TRIM))
    return out
def pop(t, a, d=.18): u = min(max((t - a) / d, 0), 1); return u * (1 + .5 * math.sin(u * math.pi) * (1 - u))          # comes a little too far, and back

# ------------------------------------------------------------------ O1: the tablet
SEG = {0: 'abcdef', 1: 'bc', 2: 'abged', 3: 'abgcd', 4: 'fgbc', 5: 'afgcd', 6: 'afgedc', 7: 'abc', 8: 'abcdefg', 9: 'abcdfg'}
SEGP = dict(a=((0, 0), (1, 0)), b=((1, 0), (1, 1)), c=((1, 1), (1, 2)), d=((0, 2), (1, 2)), e=((0, 1), (0, 2)), f=((0, 0), (0, 1)), g=((0, 1), (1, 1)))
def digits(S, n, x, y, h, reg, wd):
    for c in str(n):
        if c == ' ': x += h * .28; continue
        for s in SEG[int(c)]: a, b = SEGP[s]; cv2.line(S, (int(x + a[0] * h * .46 + (.05 * h * (2 - a[1]))), int(y + a[1] * h / 2)), (int(x + b[0] * h * .46 + .05 * h * (2 - b[1])), int(y + b[1] * h / 2)), reg, wd)
        x += h * .70
    return x
def crate(S, x, y, s, reg, wd):
    a, b = (int(x - s), int(y - s * .8)), (int(x + s), int(y + s * .8)); cv2.rectangle(S, a, b, reg, wd); cv2.line(S, a, b, reg, wd); cv2.line(S, (b[0], a[1]), (a[0], b[1]), reg, wd); cv2.line(S, (a[0], int(y)), (b[0], int(y)), reg, wd)
def screen(t, on, count, target, first):
    """registers, 960 x 592"""
    S = np.zeros((592, 960), np.uint8); S[:] = 1; S[::6] = 0
    if t < on: S[:] = 0; return S
    u = t - on
    if u < .16: S[:] = 1; k = int(u / .16 * 290) + 6; S[296 - k:296 + k] = 2; return S
    q = sm(count - .5, count - .1, t); cv2.rectangle(S, (24, 22), (936, 274), 2, -1)
    c = (142, 148); cv2.circle(S, c, 84, 15, 17); cv2.line(S, (c[0] - 34, 40), (c[0] - 34, 256), 15, 15); cv2.line(S, (c[0] + 34, 40), (c[0] + 34, 256), 15, 15)
    v = 1 - (1 - min(max((t - count) / 1.15, 0), 1)) ** 2.2; n = int(4800000 * v) if v < 1 else 4800000; s = ('%7d' % n); s = s[0] + ' ' + s[1:4] + ' ' + s[4:]; S2 = S
    x = 256
    for ch in s:
        if ch == ' ': x += 30 if len(s) else 0; x += 0 if s.index(ch) else 0; continue
        x = digits(S, int(ch), x, 88, 120, 15, 17)
    f = sm(first - .34, first + .02, t); blink = (t - first) % .5 < .33
    if t > target:
        g = pop(t, target); X = 200 + 480 * f; reg = 9 if f < .5 else 3; hh = int(g * 230); cv2.rectangle(S, (int(X - 160), 430 - hh // 2 - 8), (int(X + 160), 430 + hh // 2 + 8), reg, 7)
        if g > .9:
            cv2.circle(S, (int(X - 60), 400), 40, reg, -1); cv2.ellipse(S, (int(X - 60), 536), (76, 78), 0, 180, 360, reg, -1)           # somebody. No face
            for y in (398, 462): cv2.ellipse(S, (int(X + 84), y), (44, 32), 0, 50, 310, 15 if f < .5 else 8, 14)                    # the sign: like an epsilon
    if t > first:
        g = pop(t, first, .22); y = 430 - (1 - g) * 220; r = 14 if blink else 3; cv2.rectangle(S, (40, int(y) - 132), (360, int(y) + 132), r, 9); crate(S, 200, y, 96, r if blink else 14, 12)
        cv2.arrowedLine(S, (400, 430), (480, 430), 14 if blink else 3, 14, tipLength=.5)
    return S
def lcd(img, cam, M, corners, S, w, h):
    src = np.float32([(0, 0), (960, 0), (960, 592), (0, 592)]); dst = np.float32([proj(cam, c, w, h) for c in corners]); Q = cv2.warpPerspective(S, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_NEAREST); k = M == SCREEN; img[k] = burin.LIN[Q[k]]; return img
@functools.lru_cache(None)
def held(): return HD.PINCH
def O1(t, W, H):
    tt = two(t); u = sm(-.6, 1.0, tt); k = math.exp(-max(tt - 1, 0) * 5) * math.sin(max(tt - 1, 0) * 16) * .012
    a = mix(.62, .0, u); b = mix(.5, .03, u); at = lerp((.10, .16, .055), (0.018, 0, 0), u) + (-k, 0, .003 * math.sin(tt * 1.3)); f = A_([-math.cos(a), 0, math.sin(a)]); f = rot(f, U, b * .8); up = rot(A_([math.sin(a), 0, math.cos(a)]), U, b * .8)
    cam = Cam((0, -.52, .01), (0, 0, .0), 48); T_ = part(TABLET, at, f, up); R = T_[3:12].reshape(3, 3); wp = lambda x, y, z: at + x * R[0] + y * R[1] + z * R[2]
    hin = sm(.45, 1.0, tt); gp = wp(.137, .0075, -.045) if tt >= 1 else lerp((-.26, -.02, -.14), wp(.137, .0075, -.045), hin); kw = HD.on_sheet(gp, R[1], -R[0] * .9 + R[2] * .42, right=False, shape=HD.blend(HD.RELAXED, HD.PINCH, sm(.6, 1.02, tt)) | {'sheet': HD.PINCH['sheet']}); P = HD.pose(**kw, forelen=.2)
    S = screen(tt, 1.1, 2.2, 3.4, 4.6); g = .55 if tt > 1.1 else 0
    L = [light(0, (-.4, -.5, .7), 1.3 if tt < 1.1 else 1.0, -1), light(1, tuple(at + R[1] * .16 + R[2] * .05), g * 1.2, 15, .16), light(0, (.7, .5, .5), .5, -1)]
    cs = [wp(sx * .1345, .0, sz * .0825) for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return shoot(cam, [T_, *cuff(P)], [(0, P)], L, W, H, 2, .08, bg=ground(W, H, at=(.6, .4), top=.45), over=lambda im, Z, M, w, h: lcd(im, cam, M, cs, S, w, h))
# ------------------------------------------------------------------ O2: heels
def O2(t, W, H):
    tt = two(t); parts = [part(GRATE, (0, 0, 0))]; L = [light(1, (-.9, -.9, 1.1), 2.6, 15, 1.3), light(0, (.8, .5, .35), 1.1, -1)]
    for hit, x, y in ((.8, -.17, .10), (1.6, .19, -.12)):
        z = .34 * (1 - sm(hit - .45, hit, tt) ** 2.4) if tt < hit else 0.; on = tt >= hit; tilt = .42 * (z / .34) ** .7; f = A_([math.cos(tilt), -.32, -math.sin(tilt) * .9 + .0]); up = A_([math.sin(tilt), 0, math.cos(tilt)]); parts.append(part(BOOT, (x, y, z + tilt * .06), f, up, 1.0, a=1 if on else 0))
        if on: v = math.exp(-(tt - hit) * 3.5); L.append(light(1, (x - .05, y - .10, .03), (.35 + 1.5 * v), 12, .05 + .06 * v, near=.03))
    for i in range(5):                                                                    # what is loose jumps, and does not come down again
        h = .8 if i < 3 else 1.6; v = max(tt - h, 0); q = i * 2.4; parts.append(part(SCREW, (.02 + .34 * math.sin(q * 1.7 + 1.0) + v * .03 * math.cos(q), -.36 + .10 * math.cos(q * 2.1), .018 + v * (.10 + .035 * i)), (math.sin(q + v * 2), math.cos(q + v), .4 + math.sin(v * 3)), U, .8))
    return shoot(Cam((.12, -1.22, .17), (.05, 0, .150), 50), parts, [], L, W, H, 2, .06, f=560, bg=ground(W, H, at=(.5, .35), top=.62))
# ------------------------------------------------------------------ O3: a tag of her own
def O3(t, W, H):
    tt = two(t); g, cl = 1.4, 3.6; sh = HD.blend(HD.blend(HD.RELAXED, HD.FLAT, .55), HD.FIST, .80 * sm(cl, cl + .45, tt)); P = HD.pose((-.105, .0, -.035 + .004 * math.sin(tt * 1.4)), (1, .12, .10), (-.10, -.50, .86), shape=sh, right=False, fore=(-1, -.1, -.35), forelen=.24)
    rest = A_([-.018, -.020, .014]); u = sm(-.2, g, tt); back = sm(g + .15, g + 1.1, tt); q = lerp((.13, .0, .16), rest + (0, 0, .004), u); tg = q if tt < g else rest + (-.014 * sm(cl, cl + .3, tt), -.0, .006 * math.sin((tt - g) * 2) * (1 - sm(cl, cl + .3, tt)))
    fw = unit(rot((-.9, -.35, .12), (0, 0, 1), .25 * math.sin(tt) * .5)); n = unit((-.08, -.62, .78)); fw = unit(fw - n * (fw @ n)); up = np.cross(fw, n); T_ = part(TAG, tg, fw, up, 1.12)
    hp = q + A_([.026, 0, .0]) + back * A_([.34, .02, .20]); kw = HD.on_sheet(hp + n * .001, n, (-1, .0, -.35), right=True, shape=HD.blend(HD.PINCH, HD.RELAXED, .45 * sm(g + .05, g + .3, tt)) | {'sheet': HD.PINCH['sheet']}); N_ = HD.pose(**kw, thick=1.08, forelen=.25)
    L = [light(1, (-.15, -.42, .46), 2.2, 15, .42), light(0, (.7, .55, .4), .9, -1), light(0, (-.6, -.5, .2), .25, -1)]
    def tone(M, T, K, Z): k = M == 18; T[k] = np.maximum(T[k] * 1.5, .60); T[M == 0] *= .95
    return shoot(Cam((.02, -.56, .30), (.02, 0, .022), 56), [T_, *cuff(P), *cuff(N_, 11, .048), *rings(N_)], [(0, P), (5, N_)], L, W, H, 2, .06, tone=tone, bg=ground(W, H, at=(.5, .4), top=.42))
# ------------------------------------------------------------------ W1: without touching
def W1(t, W, H):
    """no thread, nothing crosses: she turns an unseen screwdriver, twice, and all four screws turn with her, by the same angle at the same moment"""
    tt = two(t); s0, off = .8, 2.8; C = A_([.120, .06, .0]); sx, sz = .092, .080; order = [(-1, 1), (1, 1), (1, -1), (-1, -1)]; parts = [part(WALL, (.120, .092, 0), (-1, 0, 0), U, 1, 1, .082, .06, .072, m=WALLM), part(PLATE, (.120, .17, 0), (1, 0, 0), U, 1, .2, .004, .2, .001, m=WALLM)]
    a1, a2 = sm(s0, s0 + .55, tt), sm(1.65, 2.20, tt); back = sm(1.40, 1.65, tt); TW = 1.75; hand_ = TW * (a1 - back + a2); scr = TW * (a1 + a2); up_ = .5 * a1 + .5 * a2; moving = max(4 * a1 * (1 - a1), 4 * a2 * (1 - a2)) ** .5
    gone = sm(off, off + .75, tt); pc = C + gone * A_([.03, -.16, .26]); parts.append(part(PLATE, pc, unit((1, gone * .5, -gone * .6)), unit((gone * .6, gone * .6, 1)), 1, .114, .008, .102, .006, m=36)); parts.append(part(PLATE, pc - (0, .009, 0), unit((1, gone * .5, -gone * .6)), unit((gone * .6, gone * .6, 1)), 1, .055, .004, .048, .003, m=36)); sc = []
    for a, b in order: d = max(tt - 2.2, 0); p = C + (a * sx, -.012 - .062 * up_ - .012 * d, b * sz) + A_([a, 0, b]) * (.020 * up_ + .010 * d); sc.append(p); fw = unit((a * .28 * up_, -1, b * .28 * up_)); parts.append(part(SCREW, p, fw, rot(U, fw, .5 + scr), 1.75))
    push = sm(off - .2, off + .35, tt); near = sm(-.2, .6, tt); sh = HD.blend(HD.blend(HD.RELAXED, HD.PINCH, .62), HD.FLAT, .85 * push); fd = unit((.94, .16, .16 + .55 * push)); n0 = unit((.25, -.45, -.86)); P = HD.pose(A_([-.262, -.05, -.045]) + (near - 1) * A_([.12, .05, .06]) + push * A_([.01, 0, .02]), fd, rot(n0, fd, -.9 + hand_ + .6 * push * 0), shape=sh, right=True, fore=(-1, -.12, -.42), forelen=.25)
    cam = Cam((-.030, -.72, .035), (-.030, 0, .0), 42); L = [light(1, (-.32, -.56, .42), 1.7, 15, .5), light(0, (.7, -.4, .5), .5, -1)]
    if tt > off + .1: L.append(light(1, (.12, .13, -.02), 1.3 * gone, 12, .08))
    parts.append(part(ION, (.165, .13, -.02), (-1, .1, .15), U, .42, a=3)); tip = lambda i: HD.where(P, i, 3)
    def bend(w, h): return [([WALLM], proj(cam, np.mean([tip(i) for i in range(5)], 0), w, h), proj(cam, C, w, h), sm(.45, .8, tt) * (1 - sm(off + .3, off + .8, tt)) * (.72 + .28 * moving), -.35 * hand_)]
    def over(im, Z, M, w, h):
        for i in range(4): ticks(im, proj(cam, sc[i] + (0, -.012, 0), w, h),   .034 * w, scr + .5, w, u=moving)
        ticks(im, proj(cam, np.mean([tip(i) for i in (0, 1, 2, 4)], 0), w, h), .044 * w, hand_ + .5, w, u=moving)
        for i in (0, 4): ticks(im, proj(cam, tip(i), w, h), .016 * w, hand_, w, n=1, u=moving)
        return im
    def tone(M, T, K, Z): T[M == WALLM] *= .62
    return shoot(cam, [*parts, *cuff(P)], [(0, P)], L, W, H, 2, .05, tone=tone, over=over, bend=bend)
# ------------------------------------------------------------------ W2: four checks
def gun(at, right=True, up=(.30, 0, 1), n=(-.86, -.50, 0), r=.0165, down=-.004, s=1., open_=0.):
    u = unit((-up[0], up[1], up[2])); n = unit(n); kw = HD.on_bar(A_(at, float) + u * down, u, n, r=r, right=right, **({'open_': open_} if open_ else {})); return HD.pose(**kw, fore=(.55, -.25, -.80), forelen=.26)
def W2(t, W, H):
    tt = two(t); parts, hands = [], []; T0 = dict(ion=.3, pl=2.4, ri=4.4, ba=7.8); home = A_([.09, -.25, -.040]); cam = Cam((0, -1.0, .0), (0, 0, 0), 46)
    def weapon(kind, t0, t1, at, drift, spin, sc=1., **k):
        """rises into the light at a - .3, is let go at b and drifts away behind"""
        if tt < t0 - .35: return
        u = pop(tt, t0 - .35, .30); v = max(tt - t1, 0.); w = 1 - math.exp(-v * 1.1); p = lerp(A_(at) - (0, 0, .5), at, u) + A_(drift) * (w + .06 * v); f = rot(rot((-1, 0, 0), (0, 1, 0), spin[0] * (w + .1 * v)), U, spin[1] * (w + .1 * v)); up = rot(rot(U, (0, 1, 0), spin[0] * (w + .1 * v)), U, spin[1] * (w + .1 * v)); parts.append(part(kind, p, f, up, sc, **k))
        if v < .45: q = sm(0, .45, v); hands.append((0, gun(lerp(A_(at) - (0, 0, .5), at, u) + q * A_([.05, -.05, -.55]), open_=.9 * sm(0, .12, v), **(HK.get(kind, {})))))
    HK = {BATON: dict(up=(-1, 0, .16), n=(0, .55, .85), r=.0165, down=0.), PLASMA: dict(up=(.22, 0, 1), r=.019), RIFLE: dict(up=(.34, 0, 1), r=.017)}
    lit = max(0, min(3, int((tt - .62) / .22) + 1)) if .62 < tt < 1.75 else 0
    weapon(ION, .3, 2.0, home, (-.62, 1.48, .27), (.35, .5), a=lit)
    weapon(PLASMA, 2.4, 4.0, home, (-.68, 1.38, -.30), (-.4, -.4))
    k = sum(sm(c, c + .13, tt) * .999 for c in (4.75, 5.35, 5.95, 6.5)); k = k + .01 if k > 3.9 else k; weapon(RIFLE, 4.4, 7.35, (.13, .66, -.07), (-.05, 1.2, .36), (.12, .15), a=k)
    on = 7.8 <= tt < 9.5; bo = sm(7.62, 7.8, tt) - .0 * sm(9.5, 9.7, tt); weapon(BATON, 7.8, 99, (.13, -.12, -.05), (0, 0, 0), (0, 0), a=bo, b=1 if on else 0)
    if hands and tt > 7.5: pass
    pg = 1.0 if 2.75 < tt < 3.9 else .25
    fl = (.9 + .10 * math.sin(tt * 9)) * sm(7.8, 7.95, tt) * (1 - sm(9.42, 9.5, tt)); L = [light(0, (-.5, -.62, .60), 1.0 * (1 - .75 * fl), 15), light(0, (.7, .55, .4), .8 * (1 - .5 * fl), -1)]
    if lit: L.append(light(1, tuple(home + (-.165, -.05, .072)), .55 * lit, 12, .10))
    if pg > .5 : L.append(light(1, tuple(home + (-.08, -.12, .02)), 1.4, 14, .12))
    if fl > .02: L += [light(1, (-.10, -.12, .02), 2.4 * fl, 12, .30), light(1, (-.18, .20, .10), 2.2 * fl, 12, .9)]
    g = ground(W, H, at=(.46, .47), size=(.62 + .7 * fl, .75 + .8 * fl), top=.60 + .30 * fl, m=33 if fl > .05 else 34)
    def over(im, Z, M, w, h):
        if fl > .02:                                                                       # it crackles: three thin arcs that jump along the rod
            rng = np.random.default_rng(int(tt * 12)); a, b = proj(cam, (.04, -.12, -.05), w, h), proj(cam, (-.29, -.12, -.05), w, h)
            for i in range(3): q = np.linspace(0, 1, 14); p = a + (b - a) * q[:, None] + np.stack([rng.normal(0, .006, 14), rng.normal(0, .020, 14) * np.sin(q * math.pi)], 1) * w; line(im, p, w * .0016, 10 if i else 12)
        return im
    def tone(M, T, K, Z):
        if pg < .5: k = M == 13; T[k] *= .55; M[k] = 11
        k = Z > 1.5
        if tt > 2.05: T[k & (M < 33)] *= (.8 if tt < 4 or tt > 7.4 else 1.)
    return shoot(cam, parts + sum([cuff(q[1], L=.26) for q in hands], []), hands, L, W, H, 2, .07, bg=g, over=over, tone=tone)
# ------------------------------------------------------------------ O4: one left
def O4(t, W, H):
    """one lit, four empty, from the first frame; the thumb rubs the window and moves off it"""
    tt = two(t); dn = sm(2.75, 3.45, tt); sc = 1.25; at = A_([.012, 0, -.006 + .003 * math.sin(tt * 1.6)]) + dn * A_([.0, .012, -.108]); f = unit((1, -.12, 0)); y_ = unit(np.cross(U, f)); parts = [part(INHALER, at, f, U, sc, a=1)]
    kw = HD.on_bar(at + (0, 0, -.036), (.05, .0, 1), (.86, -.50, 0), r=.0185, right=False, spread=(3, 0, -3, -6)); kw['shape'] = {k: v.copy() for k, v in kw['shape'].items()}
    rub = sm(.35, .6, tt) * (1 - sm(1.55, 1.8, tt)); z = .034 + .019 * math.sin((tt - .6) * 2 * math.pi / .5) * rub; tgt = at + sc * (y_ * -.0145 + A_([0, 0, z])) + A_([-.030, .006, -.012]) * (1 - rub); kw['shape'] = HD.reach(kw['shape'], 4, tgt, **{k: v for k, v in kw.items() if k != 'shape'}); P = HD.pose(**kw, fore=(-.75, .25, -.62), forelen=.25)
    parts += [part(SLIT, (.02, -.050, -.150), (1, 0, .05), U, 1, .19, .010, .070, .008, m=LEATHER), part(LIMB, (.02, -.062, -.083), (1, 0, .05), U, 1, .0050, .0050, .145, m=TRIM), part(PLATE, (.02, .085, -.150), (1, 0, .05), U, 1, .30, .012, .085, .010, m=LEATHER)]
    L = [light(1, (-.30, -.42, .40), 2.3, 15, .5), light(0, (.7, .5, .3), 1.1, -1), light(0, (.2, -.9, .1), .25, -1)]
    return shoot(Cam((0, -.50, .035), (.0, 0, .004), 54), parts + cuff(P), [(0, P)], L, W, H, 2, .06, bg=ground(W, H, at=(.55, .35), top=.55))
# ------------------------------------------------------------------ O5: she sets it to burn
def O5(t, W, H):
    tt = two(t); go = sm(3.8, 5.4, tt); kt = sm(1.0, 1.35, tt); dt = sm(2.4, 3.3, tt); parts = [part(PLATE, (-.085, .02, 0), (1, 0, 0), U, 1, .215, .012, .165, .010, m=36), part(PLATE, (-.085, .006, .105), (1, 0, 0), U, 1, .190, .004, .026, .003, m=11)]
    kp, dp = A_([-.205, .004, -.030]), A_([-.055, .006, -.020]); parts += [part(TUBE, kp, (0, -1, 0), U, 1, .024, .006, .002, m=10), part(KEY, kp + (0, -.006, 0), (0, -1, 0), rot(U, (0, 1, 0), 1.57 * kt), 1.15), part(KNOB, dp, (0, -1, 0), rot(U, (0, 1, 0), -1.0 + 2.3 * dt), 1.45)]
    lit = 7 * dt
    for i in range(7): parts.append(part(BULB, (-.235 + .050 * i, .0, .105), (0, -1, 0), U, 1.25, m=LAMPC if i < lit else LAMPE if tt > 1.2 or i < 1 else LAMPOFF))
    gc = A_([.225, .10, .005]); s = 7 * max(tt - 3.8, 0) ** 1.6 * .55 + .10 * tt
    for i, (r, ax) in enumerate(((.115, (0, 0, 1)), (.090, (1, 0, 0)), (.065, (.6, 0, .8)))): f = rot((0, 1, .2) if i != 1 else (.0, 1, 0), ax, s * (1, -1.3, 1.7)[i] + .6 + i); parts.append(part(TORUS, gc, f, (0.1, .3, 1), 1, r, .0075, m=10 if i != 1 else 26 if False else 10))
    parts += [part(BALL, gc, a=.032, m=LAMPC if go > .1 else 11), part(WALL, (0, .24, 0), (-1, 0, 0), m=WALLM, a=1)]
    # the hand: turns the key, then pushes the pointer round with one finger
    if tt < 1.75:
        an = 1.57 * kt; q = kp + (0, -.092, 0); al = rot((0.0, 0, 1), (0, 1, 0), an); fc = rot((1, 0, 0), (0, 1, 0), an); inn = 1 - sm(.35, .9, tt) + 1.2 * sm(1.45, 1.75, tt); kw = HD.on_sheet(q + (0, -.012, 0) + A_([-.05, -.16, -.22]) * inn, fc * -1, (0, 1, .25), right=False, shape=HD.KEY); P = HD.pose(**kw, fore=(-.25, -.25, -.95), forelen=.25)
    else:
        a = -1.0 + 2.3 * dt; tip = dp + rot((0, 0, .056), (0, 1, 0), a) + (0, -.045, 0) + rot((-.012, 0, 0), (0, 1, 0), a); inn = 1 - sm(1.75, 2.3, tt) + 1.1 * sm(3.4, 3.8, tt); P0 = HD.pose((0, 0, 0), unit((.42, .62, .66)), unit((.5, .45, -.75)), shape=HD.POINT, right=False); P = HD.pose(tip - HD.where(P0, 0, 3) + A_([-.10, -.16, -.24]) * inn, unit((.42, .62, .66)), unit((.5, .45, -.75)), shape=HD.POINT, right=False, fore=(-.35, -.5, -.8), forelen=.25)
    L = [light(1, (-.42, -.42, .34), 1.35, 15, .5), light(0, (.7, -.5, .5), .35, -1)] + [light(1, (-.235 + .05 * 3, -.10, .105), .9, 12 if dt > .5 else 14, .10), light(1, tuple(gc + (0, -.05, 0)), 1.6 * go, 12, .16)]
    def tone(M, T, K, Z): T[M == WALLM] *= .55
    return shoot(Cam((-.015, -.70, .02), (-.015, 0, .0), 44, roll=-26 * go ** 1.5), parts + cuff(P), [(0, P)], L, W, H, 2, .05, tone=tone)
# ------------------------------------------------------------------ O6: the red band
def O6(t, W, H):
    tt = two(t); a = 2.4 * (1 - sm(-.4, .8, tt)) + .10 * tt; at = A_([-.045, 0, -.012 + .004 * math.sin(tt * 2)]); f = rot((-.95, -.35, 0), U, a); f = rot(f, (0, 1, 0), .30); parts = [part(INHALER, at, f, rot(U, (0, 1, 0), .30 + .1 * tt), 1.45, a=1)]
    r = keys(tt, (.2, .16), (.75, .0), (1.0, .0), (1.25, .055), (2., .075)); sh = HD.blend(HD.blend(HD.POINT, HD.RELAXED, .55), HD.FLAT, sm(1.0, 1.25, tt) * .8); P = HD.pose((.225 + r, .03, -.045), (-.96, -.05, .22), (-.1, .72, -.62), shape=sh, right=True, thick=1.08, fore=(1, .0, -.40), forelen=.25); k = sm(.7, .9, tt)
    L = [light(1, (-.32, -.42, .36), 1.6, 15, .42), light(0, (.7, .5, .35), .8, -1), light(1, (-.02, -.12, -.02), .9 * k, 13, .10)]
    def tone(M, T, K, Z): T[(M == 15)] = .95
    return shoot(Cam((.0, -.52, .02), (.03, 0, .0), 52), parts + cuff(P, 11, .048) + rings(P), [(5, P)], L, W, H, 2, .06, tone=tone, bg=ground(W, H, at=(.36, .5), top=.60))
# ------------------------------------------------------------------ O7: it comes by itself
def O7(t, W, H):
    tt = two(t); a, b = .6, 2.8; hv = A_([-.012, 0, .010]) * (sm(b, b + .12, tt) - .7 * sm(b + .12, b + .5, tt)); hol = A_([-.165, .0, -.075]); palm = A_([.155, .0, .030]); u1 = sm(a, a + .9, tt); u2 = sm(a + .75, b, tt); mid = hol + (.05, -.03, .165); p = lerp(lerp(hol + (0, 0, .055), mid, u1), palm, u2) - (0, 0, .02 * math.sin(u2 * math.pi)) + hv; an = mix(math.pi / 2, 0, sm(a + .7, b - .15, tt)) + 2 * math.pi * sm(a + .8, b - .1, tt); f = A_([-math.cos(an), 0, -math.sin(an)]); up = A_([-math.sin(an), 0, math.cos(an)])
    parts = [part(HOLSTER, hol, (1, 0, .08), (-.08, 0, 1), 1.15), part(LIMB, (-.215, .115, .10), (.03, 0, 1), (1, 0, 0), 1, .118, .085, .40, m=LEATHER), part(TORUS, (-.215, .115, -.012), (.10, 0, 1), (1, 0, 0), 1, .108, .013, m=TRIM), part(ION, p, f, up, 1.0, a=3 if tt > b + .15 else 1 if tt > a else 0)]
    cl = sm(b - .16, b + .04, tt); P = gun(hv + palm + (1 - sm(b - .5, b, tt)) * A_([.045, .0, -.015]), open_=1 - cl); 
    cam = Cam((-.01, -.76, .03), (-.01, 0, .02), 44); L = [light(1, (-.30, -.5, .5), 2.3, 15, .6), light(0, (.7, .5, .4), 1.0, -1), light(1, tuple(p + f * .16 + (0, -.05, 0)), .8, 12, .08)]
    def bend(w, h): return [([34], proj(cam, np.mean([HD.where(P, i, 3) for i in range(5)], 0), w, h), proj(cam, p, w, h), sm(a - .45, a - .05, tt) * (1 - sm(b - .45, b - .1, tt)), -.8 * tt)]
    return shoot(cam, parts + cuff(P), [(0, P)], L, W, H, 2, .06, bend=bend, bg=ground(W, H, at=(.5, .42), top=.50))
# ------------------------------------------------------------------ O8: it falls
def O8(t, W, H):
    tt = t; l = .9; g = 9.8; bs = ((0, 0., 0), (l, 0., 1.25), (l + .255, 0., .62), (l + .381, 0, .25), (l + .432, 0, 0)); z = .5 * g * max(l - tt, 0) ** 2 if tt < l else 0.
    for (a, _, v), (b, _, _) in zip(bs[1:], bs[2:]):
        if a <= tt < b: z = max(v * (tt - a) - .5 * g * (tt - a) ** 2, 0)
    done = sm(l + .3, l + .45, tt); sp = 7 * min(tt, l + .43) + 2.0; lift = sm(3.15, 3.9, tt); wob = (1 - done); n = unit((.55 * wob * math.sin(sp), .6 * wob * math.cos(sp), 1)); fw = unit(rot((.96, -.28, 0), U, -.9 * wob)); tk = 3.05
    rest = A_([0, 0, .006]); at = rest + (0.05 * (1 - min(tt / 1.33, 1)) * -1, 0, z); 
    if tt > tk: at = rest + lift * A_([.02, -.02, .085]); n = unit(lerp((0, 0, 1), (.2, -1, .25), sm(3.1, 3.6, tt)))
    fw = unit(fw - n * (fw @ n)); parts = [part(GRATE, (0, 0, 0)), part(TAG, at, fw, np.cross(fw, n), 2.0, a=1)]
    hole = at + fw * .037; N = 11; pts = []
    for i in range(N):
        s = i / (N - 1); L_ = .20 * s; hang = hole + A_([.012 * math.sin(s * 9 + tt * 9), .01 * math.cos(s * 7), L_ * .9]); q = sm(l + .02 + .22 * s, l + .16 + .34 * s, tt); lie = A_([.048 + .085 * s + .028 * math.sin(s * 8.), -.014 + .060 * math.sin(s * 5.2), .0085]); p = lerp(hang, lie, q)
        if tt > tk: p = lerp(lie, hole + A_([.01 * math.sin(s * 6), 0, -L_ * .85]), sm(3.1 + .15 * s, 3.55 + .25 * s, tt)); p[2] = max(p[2], .0085)
        pts.append(p)
    pts[0] = hole; L = []
    for a, b in zip(pts, pts[1:]): d = b - a; k = np.linalg.norm(d) + 1e-6; parts.append(part(LIMB, (a + b) / 2, d / k, (0, 1, .1) if abs(d[1]) / k < .9 else (1, 0, 0), 1, .0036, .0036, k / 2, m=REDCORD))
    fl = 1 + .025 * math.sin(tt * 4.1) + .015 * math.sin(tt * 6.7); L = [light(1, (.62, -.10, .30), 4.0 * fl, 10, .75), light(0, (-.6, -.5, .6), .30, -1)]; hands = []
    if tt > 2.4: inn = 1 - sm(2.45, 3.0, two(tt)); e = n; ln_ = A_(at) - fw * .030; kw = HD.on_sheet(ln_ + n * .002 + A_([-.10, -.03, .26]) * inn, n, unit((.55, .10, -.55) if tt < tk else lerp((.55, .10, -.55), (.6, .1, -.2), lift)), right=True, shape=HD.blend(HD.PINCH, HD.RELAXED, .35 * (inn > .05)) | {'sheet': HD.PINCH['sheet']}); P = HD.pose(**kw, fore=(-.62, .30, .72), forelen=.25); hands = [(0, P)]; parts += cuff(P)
    sh = .004 * math.exp(-max(tt - l, 0) * 9) * math.sin(tt * 90) if tt > l else 0
    def tone(M, T, K, Z): k = M == FLOORM; T[k] *= 1.0; k = M == 19; T[k] = np.minimum(T[k], .45)
    return shoot(Cam((-.02, -.52, .27 + sh), (.035, 0, .035 + sh), 52), parts, hands, L, W, H, 2, .05, tone=tone, bg=ground(W, H, top=.3))
for f_ in (O1, O2, O3, W1, W2, O4, O5, O6, O7): f_.on = 2                                # everything in them changes on twos; O8 falls on ones
