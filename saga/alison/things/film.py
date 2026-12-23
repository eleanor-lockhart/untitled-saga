"""Things: O1 to O8, W1, W2, W3. Everything here is parts (kitbag.py) and hands (saga/hand.py)."""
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
# ------------------------------------------------------------------ W1: without touching. The wall, the mark and the hole are common/niche.py: its origin is the middle of the marked plate
PLACE = lambda: part(NICHE, (0, 0, 0)); WALLS = [NI + k for k in (niche.PLATE, niche.PANEL, niche.SCREW, niche.SCRATCH, niche.WALL)]
for k_, r_ in {niche.PLATE: [0, 1, 2, 3, 8, 9], niche.PANEL: [0, 1, 2, 3, 8, 9], niche.SCREW: [0, 1, 2, 8, 9, 10], niche.WALL: [0, 1, 2, 3, 8], niche.HOLE: [0, 0, 1, 2, 3, 8]}.items(): ramp(NI + k_, r_, 0 if k_ != niche.WALL else 1)
def unlit(cam, M, T, K, Z, own=1.):
    """nobody goes there: the wall lies two steps down, so that what is held in front of it is the light in the picture. Warm edges stay; her plate (own 0..1) is a touch lighter; the scratch is bright"""
    h, w = M.shape; k = np.isin(M, WALLS); edge = k & (K == 15) & (T > .80); q = .44 + 0 * T
    if own > 0: ray = burin.rays(cam, w, h); X, Zz = cam.eye[0] + ray[..., 0] * Z, cam.eye[2] + ray[..., 2] * Z; q[(np.abs(X) < .211) & (np.abs(Zz) < .211)] += .13 * own
    T0 = T.copy(); T[k] = np.minimum(T[k], 1.) * q[k]; T[edge] = np.minimum(T0[edge], 1.) * .86; e = M == NI + niche.SCRATCH; T[e] = np.maximum(T0[e], .80); e = M == NI + niche.SCREW; T[e] *= 1.25; K[k & ~edge] = -1
def W1(t, W, H):
    """no thread, nothing crosses: she turns an unseen screwdriver, twice, and all four screws turn with her, by the same angle at the same moment"""
    tt = two(t); s0, off = 1.2, 3.6; order = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
    a1, a2 = sm(s0, s0 + .55, tt), sm(s0 + .85, s0 + 1.40, tt); back = sm(s0 + .60, s0 + .85, tt); TW = 1.75; hand_ = TW * (a1 - back + a2); scr = TW * (a1 + a2); up_ = .5 * a1 + .5 * a2; moving = max(4 * a1 * (1 - a1), 4 * a2 * (1 - a2)) ** .5
    lift = sm(off - .25, off, tt); gone = sm(off, off + 1.0, tt); pose_ = (lift * A_([0, -.030, 0]) + gone * A_([.42, -.16, .30]), unit((1, -gone * .35, -gone * .5)), unit((gone * .5, gone * .25, 1))); Q = niche.state(pose=pose_, screws=0, other=0, t=tt); parts = [PLACE()]; sc = []
    for a, b in order: d = max(tt - s0 - 1.4, 0); p = A_([a * .178, -.004 - .075 * up_ - .016 * d, b * .178]) + A_([a, 0, b]) * (.018 * up_ + .013 * d); sc.append(p); fw = unit((a * .28 * up_, -1, b * .28 * up_)); parts.append(part(SCREW, p, fw, rot(U, fw, .5 + scr), 1.45))
    push = sm(off - .2, off + .35, tt); near = sm(-.2, .7, tt); sh = HD.blend(HD.blend(HD.RELAXED, HD.PINCH, .62), HD.FLAT, .85 * push); fd = unit((.94, .16, .16 + .55 * push)); n0 = unit((.25, -.45, -.86)); P = HD.pose(A_([-.325, -.34, -.035]) + (near - 1) * A_([.16, .05, .08]) + push * A_([-.02, 0, -.02]), fd, rot(n0, fd, -.9 + hand_), shape=sh, right=True, fore=(-1, -.12, -.42), forelen=.25)
    cam = Cam((-.035, -1.05, .045), (-.035, 0, .012), 43); L = niche.lights(at=(-.42, -.80, .42), hole=.9 * gone) + [light(1, (-.42, -.80, .34), 1.0, 15, .5, skip=-2)]; tip = lambda i: HD.where(P, i, 3)
    def bend(w, h): return [(WALLS, proj(cam, np.mean([tip(i) for i in range(5)], 0), w, h), proj(cam, (0, 0, 0), w, h), sm(s0 - .5, s0, tt) * (1 - sm(off + .2, off + .7, tt)) * (.72 + .28 * moving), -.35 * hand_)]
    def over(im, Z, M, w, h):
        for i in range(4): ticks(im, proj(cam, sc[i] + (0, -.012, 0), w, h), .030 * w, scr + .5, w, u=moving)
        ticks(im, proj(cam, np.mean([tip(i) for i in (0, 1, 2, 4)], 0), w, h), .044 * w, hand_ + .5, w, u=moving)
        for i in (0, 4): ticks(im, proj(cam, tip(i), w, h), .016 * w, hand_, w, n=1, u=moving)
        return im
    return shoot(cam, [*parts, *cuff(P)], [(0, P)], L, W, H, 2, .05, f=420., over=over, bend=bend, place=Q, tone=lambda M, T, K, Z: unlit(cam, M, T, K, Z, 1 - gone))
# ------------------------------------------------------------------ W2: four checks, at the hole
def gun(at, right=True, up=(.30, 0, 1), n=(-.86, -.50, 0), r=.0165, down=-.004, s=1., open_=0.):
    u = unit((-up[0], up[1], up[2])); n = unit(n); kw = HD.on_bar(A_(at, float) + u * down, u, n, r=r, right=right, **({'open_': open_} if open_ else {})); return HD.pose(**kw, fore=(.55, -.25, -.80), forelen=.26)
BATONW = 2.9                                                                            # how hard the baton lights the wall
def W2(t, W, H):
    """each comes out of the hole to her palm, wakes, is looked at, sleeps, and waits in the air. The first one comes apart, and closes round her hand"""
    tt = two(t); near = lambda a, b: sm(a, b, tt); X = (1, 0, 0); Y = (0, 1, 0); sway = lambda i: A_([.006 * math.sin(tt * .8 + i), .004 * math.sin(tt * .6 + 2 * i), .008 * math.sin(tt * .7 + 1.3 * i)])
    # which, when it is in her palm, when she lets go, where she holds it, where it waits
    G = [(ION, 'ion', .5, 5.12, A_([.085, -.32, -.050]), lerp((-.235, -.10, .075), (-.215, -.10, .205), near(7.6, 8.7))), (PLASMA, 'plasma', 6.0, 7.55, A_([.055, -.32, -.050]), A_([-.300, -.10, -.200])), (RIFLE, 'rifle', 8.4, 11.55, A_([.085, -.42, -.070]), A_([.235, -.10, .235])), (BATON, 'baton', 12.15, 99., A_([.150, -.36, -.055]), None)]
    HK = {ION: {}, PLASMA: dict(up=(.22, 0, 1), r=.019), RIFLE: dict(up=(.34, 0, 1), r=.017), BATON: dict(up=(-1, 0, .16), n=(0, .55, .85), r=.0165, down=0.)}
    # the first one's hour
    o0, o1 = 1.8, 4.8; ex = near(o0, o0 + .85) - near(o1 - .42, o1) if tt < o1 else 0.; three = near(o0 - .1, o0 + .8) - near(o1 - .45, o1 + .1); spin = 2 * math.pi * (1 - (1 - min(max((tt - 3.05) / 1.25, 0), 1)) ** 2.4); lit = min(3., max(0., math.floor((tt - .70) / .17) + 1)) if tt < 4.9 else 3. * (1 - near(4.95, 5.2)); click = .010 * math.exp(-max(tt - o1, 0) * 14) if tt >= o1 else 0.
    pw = near(6.4, 6.55) - near(7.25, 7.45); k = sum(near(c, c + .13) * .999 for c in (9.1, 9.7, 10.3, 10.87)); k = k + .01 if k > 3.9 else k; k = k * (1 - near(11.5, 12.0)); on = 12.4 <= tt < 14.5; bo = near(12.22, 12.4) - near(14.6, 14.85)
    parts, straps, inn = [PLACE()], [], []; at0 = f0 = u0 = None
    for i, (kind, name, t0, t1, home, wait) in enumerate(G):
        go = t0 - (.55 if i == 1 else .75); st = niche.SEAT[name]; inn.append(1 if tt < go - .15 else 2 if tt < go else 0); straps.append(1 if tt >= go else 0)
        if tt < go: continue
        a, b = near(go, t0 - .12), near(go + .22, t0); p = A_(st[0]) * (1 - b) + home * b; p[1] = st[0][1] * (1 - a) + home[1] * a; w = near(t1, t1 + (.75 if i == 0 else 1.1)) if tt > t1 else 0.; f, u = A_(st[1], float), A_(st[2], float)
        if name in ('ion', 'rifle'): f = rot(f, U, -math.pi * b)
        if name == 'baton': f, u = rot(f, Y, -math.pi / 2 * b), rot(u, Y, -math.pi / 2 * b)
        if kind == ION: ax = .62 * three; f, u = rot(f, U, ax), rot(u, X, .22 * three); p = p + three * A_([-.055, .02, .005]) + (0, 0, click)
        if kind == RIFLE: f = rot(f, U, .16 * near(8.5, 9.0) * (1 - w)); p = p + (0, 0, .006 * sum(math.exp(-(tt - c) * 16) for c in (9.23, 9.83, 10.43, 11.0) if tt >= c))
        if w > 0: p = lerp(home, wait, w) + (0, -.05 * math.sin(w * math.pi), 0) + sway(i) * w; f, u = rot(f, U, (.30, -.25, .2)[i] * w + .05 * math.sin(tt * .5 + i) * w), rot(u, (1, 0, 0), .10 * w)
        parts.append(part(kind, p, f, u, 1, **{ION: dict(a=lit, b=ex, c=spin % (2 * math.pi) if spin < 6.28 else 0.), PLASMA: dict(a=pw), RIFLE: dict(a=k), BATON: dict(a=bo, b=1 if on else 0)}[kind]))
        if kind == ION: at0, f0, u0 = p, unit(f), unit(u - f * (u @ f) / (f @ f))
    # her hand: one, all the time, from one grip to the next
    def hold(i, open_):
        kind = G[i][0]; h = HK[kind]; up = unit((-h.get('up', (.30, 0, 1))[0], 0, h.get('up', (.30, 0, 1))[2])); q = HD.on_bar(G[i][4] + up * h.get('down', -.004), up, unit(h.get('n', (-.86, -.50, 0))), r=h.get('r', .0165), right=True, open_=open_); return [q['at'], q['f'], q['n'], q['shape']]
    def go_(a, b, u, by=(0, 0, 0)): return [lerp(a[0], b[0], u) + A_(by, float) * math.sin(u * math.pi), unit(lerp(a[1], b[1], u)), unit(lerp(a[2], b[2], u)), HD.blend(a[3], b[3], u)]
    i = 0 if tt < G[0][3] else 1 if tt < G[1][3] else 2 if tt < G[2][3] else 3; t0, t1 = G[i][2:4]; shut = near(t0 - .06, t0 + .12); h = hold(i, 1 - shut) if i else hold(0, 1 - shut); tilt = 0.
    if i and tt < t0: h = go_(hold(i - 1, near(G[i - 1][3], G[i - 1][3] + .14)), hold(i, 1 - shut), near(G[i - 1][3] + .10, t0 - .16), (.05, -.05, -.11))
    if i == 0 and tt < t0: h[0] = h[0] + (1 - near(-.3, .35)) * A_([.10, -.05, -.10])
    if i == 0 and 1.4 < tt < o1:
        loc_ = lambda q: at0 + f0 * q[0] + np.cross(u0, f0) * q[1] + u0 * q[2]; rest = [A_([.235, -.44, -.130]), unit((-.75, .30, .55)), unit((-.45, .35, -.75)), HD.RELAXED]; fd, n = unit((-.88, .30, -.30)), unit((-.25, -.25, -.93)); sh = HD.blend(HD.POINT, HD.RELAXED, .15); P0 = HD.pose((0, 0, 0), fd, n, shape=sh, right=True); tip = loc_((-.046, .006, .1085 + .062 * ex + .0015)); fl = near(3.02, 3.22); touch = [tip - HD.where(P0, 0, 3) + fl * A_([.055, -.05, .035]), fd, n, sh]
        open1 = hold(0, near(1.42, 1.62)); h = go_(open1, rest, near(1.55, 2.15), (.03, -.05, 0)) if tt < 2.3 else go_(rest, touch, near(2.35, 2.95), (.03, -.03, .02)) if tt < 3.3 else go_(touch, rest, near(3.35, 3.95), (.03, -.03, 0)) if tt < 3.98 else go_(rest, hold(0, 1 - near(o1 - .30, o1)), near(4.0, o1 - .12), (.02, -.03, -.03))
    h[0] = h[0] + (0, 0, click if i == 0 else 0); P = HD.pose(h[0], h[1], h[2], shape=h[3], right=True, fore=(.55, -.25, -.80), forelen=.26)
    # we stand back for the long one, and come in again for the last
    b_ = near(7.7, 8.75); c_ = near(11.5, 12.5); lens = lerp(lerp((-.045, -1.06, .075), (-.170, -1.90, .12), b_), (-.110, -1.50, .09), c_); aim = lerp(lerp((-.045, 0, .015), (-.170, 0, .005), b_), (-.110, 0, .0), c_); cam = Cam(lens, aim, 43)
    fl = (.93 + .07 * math.sin(tt * 9)) * near(12.36, 12.80) * (1 - near(14.44, 14.75)); L = niche.lights(at=(-.42, -.85, .45), brought=1 - .6 * fl, hole=.55 * (1 - .4 * fl) * (1 - .8 * three)); L.append(light(1, (-.40, -.95, .40), 1.5 * (1 - .6 * fl), 15, .55, skip=-2))
    if three > .02: L.append(light(1, (.02, -.66, .02), .95 * three, -1, .26, skip=-2))
    if lit > 0 and ex > .02: L.append(light(1, tuple(at0 + f0 * .08 + u0 * .115), .35 * ex, 12, .10))
    if pw > .02: L.append(light(1, (-.14, -.15, .02), .8 * pw, 14, .16, skip=-2))
    Q = niche.state(plate=0, screws=0, ion=inn[0], plasma=inn[1], rifle=inn[2], baton=inn[3], straps=straps, t=tt, other=0); body = parts + cuff(P, L=.26)
    def tone(M, T, K, Z):
        """the baton is the first light this wall has seen: it is traced by itself, and falls on the wall much harder than on what she holds"""
        unlit(cam, M, T, K, Z, 0)
        if fl <= .02: return
        h, w = M.shape; o = G[3][4]; B = np.array([light(1, tuple(o + A_([-x, .02, 0])), 1., 12, .40, skip=14) for x in (.13, .26, .39)], float); T2 = burin.trace(scene, phase, w, h, cam.row(), pack(bound([p.copy() for p in body]), [(0, P)], 420., 1., Q), B, 6., 0., .5 / cam.mm * 36 / w)[1] * fl
        k = (M >= NI) & (M < NI + niche.ARMS); a = 1 - (1 - np.minimum(T[k], 1)) * np.exp(-BATONW * T2[k]); K[k] = np.where(BATONW * T2[k] > T[k], 12, K[k]); T[k] = np.minimum(a, .93); k = ~k & (M >= 0) & (M != 14); K[k] = np.where(.35 * T2[k] > .4 * T[k], 12, K[k]); T[k] = T[k] + .35 * T2[k]
    def over(im, Z, M, w, h):
        if ex > .05:                                                                       # the thin lines of an exploded drawing: each plate on its own axis; and the dust that comes off
            keep = im.copy(); loc_ = lambda q: at0 + f0 * q[0] + np.cross(u0, f0) * q[1] + u0 * q[2]
            for a, b in (((.02, 0, .09), (.008, 0, .165)), ((.16, 0, .09), (.182, 0, .140)), ((.05, .012, .065), (.046, .078, .055)), ((.05, -.012, .065), (.046, -.078, .055)), ((.17, 0, .062), (.200, 0, .010)), ((.225, 0, .0735), (.312, 0, .0735))):
                a, b = A_(a), A_(b); b = a + (b - a) * ex; n = 5
                for j in range(n): line(im, [proj(cam, loc_(a + (b - a) * (j + .15) / n), w, h), proj(cam, loc_(a + (b - a) * (j + .75) / n), w, h)], max(w * .0011, 1), 9)
            k_ = (M >= 0) & (M < NI); im[k_] = keep[k_]
            if 3.1 < tt < 4.6:
                rng = np.random.default_rng(5); q = tt - 3.1; o = loc_((.02, 0, .17))
                for j in range(9): v = A_([-.10 - .10 * rng.random(), -.03 * rng.random(), .05 * rng.normal() + .02]); c = proj(cam, o + A_([rng.normal() * .03, 0, rng.normal() * .008]) + v * (1 - math.exp(-q * 1.6)), w, h); r = w * .0016 * (1 - q / 1.6); r > .6 and cv2.circle(im, tuple(int(e) for e in c), max(1, int(round(r))), tuple(map(float, burin.LIN[9])), -1)
        if fl > .02:                                                                       # it crackles: three thin arcs that jump along the rod
            rng = np.random.default_rng(int(tt * 12)); o = G[3][4]; a, b = proj(cam, o - (.095, 0, 0), w, h), proj(cam, o - (.42, 0, 0), w, h)
            for i in range(3): q = np.linspace(0, 1, 14); p = a + (b - a) * q[:, None] + np.stack([rng.normal(0, .005, 14), rng.normal(0, .015, 14) * np.sin(q * math.pi)], 1) * w; line(im, p, w * .0014, 10 if i else 12)
        return im
    return shoot(cam, body, [(0, P)], L, W, H, 2, .06, f=420., over=over, tone=tone, place=Q)
# ------------------------------------------------------------------ W3: what she keeps
def W3(t, W, H):
    """from inside the hole: she leaves the blank tag there, and shuts it in. (The rifle is under the lens, as in F16: its seat would fill the picture)"""
    tt = two(t); near = lambda a, b: sm(a, b, tt); drop, shut_ = .9, 3.0; v = max(tt - drop, 0.); cl = near(shut_, shut_ + .75); n0 = unit((.10, .80, .42)); along = unit((-.90, .42, -.18)); rest = A_([-.006, .105, .078]); come = near(-.35, .62)
    tp = rest + (1 - come) * A_([.13, -.20, -.02]) + A_([0, .004, .003 * math.sin(v * 1.6)]) * min(v * 2, 1); tw = math.pi * (1 - (1 - min(v / 2.3, 1)) ** 1.5); fw = unit(-(along - n0 * (along @ n0))); up = np.cross(fw, n0); T_ = part(TAG, tp, fw, rot(up, fw, tw), 1.25)                 # it turns once over: blank on both sides
    # the fingers: with it; gone; back, nearly; and away
    away = keys(tt, (drop + .04, 0.), (drop + .46, 4.6), (1.98, 4.6), (2.46, .50), (2.72, .46), (shut_ + .10, 3.2)); open_ = keys(tt, (drop - .05, 0.), (drop + .10, 1.), (2.0, .7), (2.5, .30), (shut_, .75)); lead = near(1.6, 2.0); hp = rest + (1 - come) * A_([.13, -.20, -.02]) - unit(-fw * 0 + along) * .024 + away * A_([.105, -.15, -.030])
    kw = HD.on_sheet(hp, n0, along, right=True, shape=HD.blend(HD.PINCH, HD.RELAXED, .50 * open_) | {'sheet': HD.PINCH['sheet']}); c_ = kw['shape']['curl'].copy(); c_[2] += lead * A_([34, 30, 14]); c_[3] += lead * A_([44, 34, 16]); kw['shape'] = {**kw['shape'], 'curl': c_}; P = HD.pose(**kw, fore=(.50, -.80, -.38), forelen=.26)      # (two fingers lead)
    Q = niche.state(pose=((.46 * (1 - cl), -.028 * (1 - near(shut_ + .62, shut_ + .75)), 0), (1, 0, 0), U), plate=1 if tt > shut_ - .1 else 0, screws=0, ion=0, plasma=1, rifle=0, baton=0, straps=(1, 0, 0, 0), t=tt); o = 1 - near(shut_ + .1, shut_ + .72)
    L = [light(1, (-.55, -.85, .55), 3.4, 15, .9), light(1, (.10, -.62, .30), 2.6 * o, -1, .6), light(1, (.10, .40, .17), 1.25 * o, -1, .24, skip=-2)]
    def tone(M, T, K, Z): T[M != 18] *= .72; T[M == NI + niche.WALL] *= .52; k = M >= NI + 12; T[k] *= .5; k = (M >= 0) & (M < 5); T[k] = np.minimum(T[k] * 1.75, .74); M[M == NI + niche.SCRATCH] = NI + niche.PANEL; k = M == 18; T[k] = .985 * min(1., o * 1.6); M[k & (T < .06)] = NI + niche.HOLE; M[:] = M if o > .01 else -1
    return shoot(Cam((.012, .475, .150), (.0, -.12, .040), 27), [PLACE(), T_, *cuff(P, L=.26)], [(0, P)], L, W, H, 2, .05 * o, f=420., tone=tone, place=Q)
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
    tt = two(t); a, b = .6, 2.8; hv = A_([-.012, 0, .010]) * (sm(b, b + .12, tt) - .7 * sm(b + .12, b + .5, tt)); hol = A_([-.165, .0, -.075]); palm = A_([.155, .0, .030]); u1 = sm(a, a + .9, tt); u2 = sm(a + .75, b, tt); mid = hol + (.115, -.060, .195); p = lerp(lerp(hol + (.0735, 0, .132), mid, u1), palm, u2) - (0, 0, .02 * math.sin(u2 * math.pi)) + hv; an = mix(math.pi / 2, 0, sm(a + .7, b - .15, tt)) + 2 * math.pi * sm(a + .8, b - .1, tt); f = A_([-math.cos(an), 0, -math.sin(an)]); up = A_([-math.sin(an), 0, math.cos(an)])
    parts = [part(HOLSTER, hol - (0, 0, .016), (1, 0, 0), (0, 0, 1), 1.35), part(LIMB, (-.215, .115, .10), (.03, 0, 1), (1, 0, 0), 1, .118, .085, .40, m=LEATHER), part(TORUS, (-.215, .115, -.012), (.10, 0, 1), (1, 0, 0), 1, .108, .013, m=TRIM), part(ION, p, f, up, 1.0, a=3 if tt > b + .15 else 1 if tt > a else 0)]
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
for f_ in (O1, O2, O3, W1, W2, W3, O4, O5, O6, O7): f_.on = 2                                # everything in them changes on twos; O8 falls on ones
