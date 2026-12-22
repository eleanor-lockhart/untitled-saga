"""One ringed way at three depths, and the fall through them.   uv run python saga/designs/round2/depths/depths.py SHOT CMD ...
SHOT 1 2 3 4; CMD: still | look FRAME [width] | strip FIRST STEP COUNT [width] | loop [crf]. See NOTES.md"""
from craft import *
import subprocess, time
OUT = ROOT / 'out/designs2'; TMP = OUT / 'wip/depths'
G = .09                         # depth gained in one radius of looking ahead
BEND, LEAN = .030, .0035        # how the way curves down, and a little to one side
FPS = 24
def hs(i, s): v = math.sin(i * 127.1 + s * 311.7) * 43758.5453; return v - math.floor(v)
def sm(x, a, b): q = min(max((x - a) / (b - a), 0), 1); return q * q * (3 - 2 * q)
def sn(p, k=1, a=0.): return math.sin(TAU * (k * p + a))
def axis(y, v): return LEAN * v['lean'] * y * y, -BEND * y * y

def rings(v):
    """v: at (rings passed), M (rings in a loop, 0: never the same twice), d (depth here), sway (turns), spin (None: turned by distance), up(q): how far lit"""
    k0 = math.ceil(v['at'] + .55 / S); rows = []
    for k in range(k0, k0 + 62):
        q = k - v['at']; y = q * S; i = k % v['M'] if v['M'] else k; d = v['d'] + G * y; near = min(1., 2.4 / y); slip = sm(d, .20, .55); stand = i % 3 == 1
        a = TAU * (hs(i, 1) + v['sway'] * (1 if hs(i, 2) > .5 else -1)); r = (.115 - .045 * sm(d, .6, 1.)) * slip * near * (.35 + .65 * hs(i, 3)); cx, cz = axis(y, v)
        tl = .10 * slip * near * hs(i, 12); b = TAU * (hs(i, 4) + v['sway'])
        way = (1. if i % 2 else -1.) if stand else (.25 * (hs(i, 5) - .5)); turn = way * (v['spin'] if v['spin'] is not None else -.12 * q) * slip
        rows.append([y, cx + r * math.cos(a), cz + r * math.sin(a), tl * math.cos(b), tl * math.sin(b), turn + slip * hs(i, 6) * TAU / N, .04 * (hs(i, 8) - .5) * slip, i + 1, 1 - sm(d, .15, .5),
                     .050 if stand else 0., (.92 + .16 * hs(i, 9)) * v['up'](q), TAU * hs(i, 10)])
    return np.array(rows)

def rim(img, x, y, r, k, amt, p):
    """the burning edge of the black: a thin uneven line, a little heavier below"""
    H, W = img.shape[:2]; m = int(r * 1.12 + 14 * k); X0, Y0 = int(x) - m, int(y) - m; x0, y0, x1, y1 = max(X0, 0), max(Y0, 0), min(X0 + 2 * m, W), min(Y0 + 2 * m, H)
    if amt <= 0 or x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1].astype(np.float32); d = np.hypot(ii + .5 - x, jj + .5 - y); t = np.arctan2(-(jj - y), ii - x); low = .5 - .5 * np.sin(t + .4 * sn(p)); g = r / (200 * k)
    fl = 1 + .25 * np.sin(11 * t + TAU * p) * np.sin(5 * t - TAU * p) + .12 * np.sin(31 * t); q = img[y0:y1, x0:x1]
    for w, c in (((2.6 + 4.5 * low) * fl * amt * g, 14), ((1.0 + 3.0 * low ** 2) * fl * max(amt * 1.4 - .4, 0) * g, 10)):
        a = np.clip(np.minimum(d - r + .8 * k, r + w * k - d) + .5, 0, 1)[..., None] * min(amt * 3, 1); q[:] = q * (1 - a) + LIN[c] * a

def paint(v, W, H):
    cam = Cam((v['sx'], 0, v['sz']), (v['sx'] * .5 + v.get('lx', 0), 2., v['lz']), 24, roll=v['roll']); R = rings(v); yh, rh = v['black']; cx, cz = axis(yh, v)
    s = Ship(v['pos'], v['nose'], v['size'], v['bank']); lam = s.lamp; aim = np.array(v['aim'], float); aim /= np.linalg.norm(aim); lit = np.array(v.get('lands', v['aim']), float); lit /= np.linalg.norm(lit); h = v['half']
    V = np.array([v['d'], G, yh, rh, cx, cz, v['rate'], v['turn'], v['lamp'], 90., .55, v['glow'], v['fog'], v['cap'], v.get('odd', 0.), v.get('calm', 0.)], float)
    L = np.array([*lam, *lit, math.cos(math.radians(h * 1.15)), math.cos(math.radians(h * .55)), 1.6], float); M, T, F, K, Z, P, D, Q, B = look(H, W, cam.row(), R, V, L)
    img = cut(M, T, F, K, D, P, Q, B, 8 * W / 1920, .08, LIN, RAMPS, STAGE); x, y = project(cam, (cx, yh, cz), W, H); k = W / 1920; rim(img, x, y, rh * W * cam.mm / 36 / yh, k, v['rim'], v['sway'])
    if v['lamp'] > 0: beam(img, Z, cam.row(), lam, aim, math.tan(math.radians(h)), .62 * min(v['lamp'], 1), 7, .75, LIN, .02)
    if v['ship'] > 0: s.draw(img, cam, v['key'], v['edge'], v['ereg'], dark=v['dark'], show=v['ship'])
    flame(img, *project(cam, lam, W, H), amt=min(v['lamp'], 1.)); return img

# ------------------------------------------------------------------ what a depth is: every number that changes, as a function of one
def place(d):
    """d 0 pale, .42 violet, .95 red"""
    q = lambda a, b, c: float(np.interp(d, (0., .42, .95), (a, b, c)))
    return dict(d=d, lean=1., black=(q(13., 9., 6.), .9), glow=q(0, .55, 1.), fog=q(.20, .19, .20), cap=q(.45, .95, 9.), rim=sm(d, .55, .95), key=(q(.7, .6, .8), q(-.5, -.3, -.4), q(.6, .6, .1)), edge=(q(.6, .5, .9), q(.7, .7, -.1)),
                ereg=10, dark=q(0, .20, .30), up=lambda q: 1., half=8.5, lamp=1., ship=1., spin=None, turn=0.)
def stations(p, P):
    """the lamp goes from one place to the next, and stays at each"""
    n = len(P); x = (p % 1) * n; i = int(x); f = sm(x - i, .42, 1.); return np.array(P[i]) * (1 - f) + np.array(P[(i + 1) % n]) * f

def one(p):
    v = place(0.); n = 240; v.update(at=6 * p + .2, M=6, sway=p, rate=6 / n, sx=.02 * sn(p), sz=.03 + .015 * sn(p, 1, .3), lz=-.02, roll=1.0 * sn(p, 1, .1), turn=.15 * sn(p),
             pos=(-.38 + .014 * sn(p, 1, .15), 2.0, -.25 + .012 * sn(p, 1, .4)), nose=(-.62 + .05 * sn(p, 1, .2), .80, -.10 + .03 * sn(p, 1, .6)), bank=.06 * sn(p, 1, .5), size=.0062)
    v['aim'] = (-.52 + .20 * sn(p, 1, .05), .80, -.36 + .22 * sn(p, 1, .30)); return v
def two(p):
    v = place(.41); n = 240; v.update(at=6 * p + .2, M=6, sway=p, rate=6 / n, sx=.03 * sn(p), sz=.03 + .02 * sn(p, 1, .3), lz=-.02, roll=5 + 2.2 * sn(p, 1, .1), turn=.5 + .35 * sn(p), lean=-5.5, key=(-.6, -.4, .6), edge=(-.5, .7),
             pos=(.24 + .015 * sn(p, 1, .15), 2.0, -.24 + .012 * sn(p, 1, .4)), nose=(.62 + .08 * sn(p, 1, .2), .80, -.10 + .05 * sn(p, 1, .6)), bank=.10 * sn(p, 1, .5), size=.0062)
    v['aim'] = (.62 + .24 * sn(p, 1, .05), .75, -.30 + .30 * sn(p, 1, .30)); return v
LEAD = .085                     # of a loop: how long before the lamp turns its light has already gone
SPOTS = [(-.80, .70, -.10), (-.45, .72, -.62), (-.78, .72, -.42)]
def three(p):
    v = place(.95); n = 240; v.update(at=6 * p + .2, M=6, sway=p, rate=6 / n, sx=.02 * sn(p), sz=.03 + .015 * sn(p, 1, .3), lz=-.02, roll=1.2 * sn(p, 1, .1), turn=2.2 + .25 * sn(p),
             pos=(-.25 + .012 * sn(p, 1, .15), 2.0, -.17 + .010 * sn(p, 1, .4)), nose=(-.62 + .05 * sn(p, 1, .2), .80, -.10 + .03 * sn(p, 1, .6)), bank=.06 * sn(p, 1, .5), size=.0062)
    v['aim'] = stations(p, SPOTS); v['lands'] = stations(p + LEAD, SPOTS); return v
# ------------------------------------------------------------------ the fall
LONG = 17.5; _t = np.arange(0, LONG + .01, 1 / 240)
SPEED = np.interp(_t, (0, 4.0, 7.2, 10.2, 12.4, 17.5), (.50, .55, 2.1, 2.1, .75, .60)); SPEED = np.convolve(np.pad(SPEED, 120, 'edge'), np.ones(241) / 241, 'valid')[:len(_t)]
WENT = np.concatenate([[0], np.cumsum(SPEED)[:-1] / 240])
DEEP = np.interp(_t, (0, 3.4, 7.4, 9.4, 12.4, 17.5), (0, 0, .40, .60, .95, .97)); DEEP = np.convolve(np.pad(DEEP, 180, 'edge'), np.ones(361) / 361, 'valid')[:len(_t)]
FSPOTS = [(0, (-.62, .75, -.42)), (3, (-.80, .75, -.10)), (5.5, (-.45, .75, -.60)), (8.5, (-.82, .75, -.22)), (11, (-.74, .72, -.40)), (12.9, (-.74, .72, -.40)), (13.9, (-.48, .72, -.58)), (18, (-.48, .72, -.58))]
def aimed(t):
    for (a, p), (b, q) in zip(FSPOTS, FSPOTS[1:]):
        if t <= b: f = sm(t, a, b); return np.array(p) * (1 - f) + np.array(q) * f
    return np.array(FSPOTS[-1][1])
def fall(p):
    t = p * LONG; at, rate, d = (float(np.interp(t, _t, q)) for q in (WENT, SPEED, DEEP)); v = place(d); e = sm(t, 1., 5.)
    v.update(at=at + .2, M=0, sway=t / 11, spin=-.075 * t, rate=rate / FPS, sx=.02 * math.sin(t * .5) * e, sz=.03 + .015 * math.sin(t * .4 + 1), lz=-.02, roll=9 * sm(t, 4, 12), turn=2.2 * sm(d, 0, .95) + .02 * t,
             lean=1 - 6 * sm(t, 4, 7.5) + 6 * sm(t, 8.5, 12.5), pos=(-.36 + .12 * sm(t, 3, 12) + .012 * math.sin(t * .55), 2.0, -.24 + .07 * sm(t, 3, 12) + .010 * math.sin(t * .47 + 1)), nose=(-.62 + .05 * math.sin(t * .6), .80, -.10 - .05 * sm(t, 5, 12)), bank=.08 * math.sin(t * .5), size=.0062)
    lead = .8 * sm(d, .8, .95); v['aim'] = aimed(t); v['lands'] = aimed(t + lead)
    v['up'] = lambda q: sm(t, .9 + .07 * q, 2.0 + .07 * q)                                          # the light comes in behind us, ring by ring
    v['calm'] = 2.                                                                                  # without it 44% of the fastest part flashes more than three times a second; with it 8%
    v['odd'] = .62 * sm(t, 7.4, 8.4) * (1 - sm(t, 10.0, 11.0))
    out = sm(t, 16.75, 17.15); v['lamp'] = sm(t, .25, .75) * (1 - out); v['ship'] = sm(t, .4, .9) * (1 - sm(t, 16.5, 17.0))
    if t > 13.9: r0 = .9 * 24 / 36 / v['black'][0]; r = r0 * (.80 / r0) ** min(((t - 13.9) / 2.7) ** 1.35, 1.15); v['black'] = (.9 * 24 / 36 / r, .9)
    return v
SHOTS = {1: (one, 240, 40), 2: (two, 240, 100), 3: (three, 240, 90), 4: (fall, 420, 170)}

# ------------------------------------------------------------------ commands
def frame(n, f, W): fn, N_, _ = SHOTS[n]; return burin.down(paint(fn(f / N_), W * 2, W * 2 * 9 // 16), 2)
def save(p, im): cv2.imwrite(str(p), im[..., ::-1])
if __name__ == '__main__':
    TMP.mkdir(parents=True, exist_ok=True); n = int(sys.argv[1]); c = sys.argv[2]; a = [int(x) for x in sys.argv[3:]]; NF, BEST = SHOTS[n][1:]; name = f'depths_{n}'
    if c == 'still': save(OUT / f'{name}.png', frame(n, BEST, 1920))
    elif c == 'look':
        im = frame(n, a[0], a[1] if len(a) > 1 else 1280); save(TMP / f'{name}_look.png', im); save(TMP / f'{name}_200.png', cv2.resize(cv2.resize(im, (200, 112), interpolation=cv2.INTER_AREA), (800, 448), interpolation=cv2.INTER_NEAREST))
    elif c == 'strip':
        w = a[3] if len(a) > 3 else 640; col = 3 if w > 420 else 4; fr = [frame(n, (a[0] + a[1] * i) % NF if n < 4 else min(a[0] + a[1] * i, NF - 1), w) for i in range(a[2])]
        while len(fr) % col: fr.append(fr[-1] * 0)
        save(TMP / f'{name}_strip.png', np.vstack([np.hstack(fr[i:i + col]) for i in range(0, len(fr), col)]))
    elif c == 'loop':
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', '24', '-i', '-', '-an', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'veryslow', '-tune', 'animation',
                              '-crf', str(a[0] if a else 20), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(OUT / f'{name}.mp4')], stdin=subprocess.PIPE)
        prev = first = None; ds = []; t = time.time()
        for i in range(NF):
            im = frame(n, i, 1280); p.stdin.write(im.tobytes()); g = im.astype(np.int16)
            if prev is None: first = g
            else: ds.append(float(abs(g - prev).mean()))
            prev = g
        p.stdin.close(); p.wait(); print(f'{name}: {NF} frames in {time.time() - t:.0f} s, {(OUT / (name + ".mp4")).stat().st_size / 1e6:.1f} MB; one frame to the next: mean {np.mean(ds):.2f}, largest {max(ds):.2f}; last to first {abs(first - prev).mean():.2f}')
