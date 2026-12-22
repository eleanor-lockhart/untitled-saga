"""The watch: the tug going down a lane between rows, and its one lamp taking up one container after another.
    uv run python saga/designs/round2/field/loop.py still | loop [crf] | look frame [w] | strip first step n [w]"""
from kit import *
import subprocess, time
N = 240; P = 56.; TAU = 2 * math.pi
# rows round the lane: x, z, where in the slot (0..1), family, paint, how it lies, how far it turns from one slot to the next
ROWS = [(17., -9., .00, POD, 3., (80, 6, 10), 25.), (22., 15.5, .25, DRUM, 1., (104, -8, 0), 40.), (25., -12.5, .50, SLAB, 14., (74, 8, 118), 24.), (15., 9., .75, TANKS, 9., (96, 8, 25), -30.)]
REST = [(52., 1., .3, PIPES, 2., (90, 0, 0), 30.), (62., 38., .1, POD, 1., (90, 8, 0), 30.), (90., 20., .85, TANKS, 2., (95, 0, 9), 30.), (66., -40., .65, DRUM, 6., (86, 4, 0), 30.), (-20., -14., .45, PIPES, 7., (84, -6, 40), 30.), (125., 44., .2, DRUM, 4., (88, 0, 0), 30.)]
ARMS = float(os.environ.get('ARMS', 1.25))
FIRST = 23.                                                     # metres ahead of the tug where the lamp takes one up
def ease(u): u = min(max(u, 0.), 1.); return u * u * (3 - 2 * u)
def where(row, k, p):
    """the k-th of a row at phase p. It depends on k - p alone, so after one loop each stands where the next one stood"""
    x, z, a, fam, seed, lie, twist = row; s = k - p + a; return np.array([x, s * P + FIRST, z]), turn(lie[0], lie[1], lie[2] + twist * s)
def look_at(p):
    """what the lamp is on: along each container from end to end, then across the dark to the next"""
    def on(i, u): at, R_ = where(ROWS[i % 4], 0 if i < 4 else 1, p); return at + R_[0] * np.interp(u, [0, 1], [-4.2, 4.2])
    q = p * 4; i = int(q); u = q - i; w = ease((u - .36) / .64); return on(i, u) * (1 - w) + on(i + 1, u - 1) * w
VIEW = os.environ.get('VIEW', 'B')
def frame(p, W, H, ss=2):
    p = p % 1.; sn = lambda k, a=0.: math.sin(TAU * (k * p + a)); T_ = turn(90 + 2.5 * sn(1, .1), 1.5 * sn(1, .4), 3 * sn(1, .7)); at = np.array([.8 * sn(1), 0., .6 * sn(1, .3)])
    ya, pi, v = aim_angles(at, T_, look_at(p)); lp = lamp_at(at, T_); o = [thing(TUGK, at, T_, (ARMS, ya, pi), fade=3.)]; u = p * 4 % 1; on = 1 - ease((u - .42) / .3) * (1 - ease((u - .74) / .26)); reach = np.linalg.norm(look_at(p) - lp)
    for r in ROWS: o += [thing(r[3], *where(r, k, p), (r[4],)) for k in range(-6, 6)]
    for r in REST: o += [thing(r[3], *where(r, k, p), (r[4],)) for k in range(-9, 6)]
    cam = {'B': Cam((-38, 33, 7), (4, 8.5, 1.6), 30, roll=-6), 'A': Cam((-6, -46, 14), (2, 30, 0), 26, roll=-4), 'C': Cam((-52, 26, 10), (0, 4, 1), 28, roll=6)}[VIEW]
    L = [lampl(lp, v, 1.9, 30, 9, 10), sun((.45, -.5, .75), .20, -1), sun((-.8, .5, .15), .075, -1), lampl(look_at(p) * .75 + lp * .25, -v, .34 * on, 15, 60, 40, cls=-1)]
    def after(img, Z, w, h): beamlines(img, Z, cam, lp, v, 11, .42, 7, 40, near=1.2, stop=reach - 1); lamp(img, Z, cam, lp, 5., 3, 7., 1.9)
    return draw(o, cam, L, W, H, ss, amb=.012, haze=170., casters=True, stars=0., pl=planet((1., -.83, -.215), 15.5, (-.5, .7, .5), .66, .85, (.1, .3, .95), 34), after=after, lines_from=0., pitch=6.5)
def main():
    a = sys.argv[1:] or ['still']; best = int(os.environ.get('BEST', 200))
    if a[0] == 'still': save(OUT / 'field_loop.png', frame(best / N, 1920, 1080))
    elif a[0] == 'look': t = time.time(); w = int(a[2]) if len(a) > 2 else 960; small(f'loop_{VIEW}', frame(float(a[1]) / N, w, w * 9 // 16)); print(round(time.time() - t, 1), 's')
    elif a[0] == 'strip':
        s, b, n = int(a[1]), int(a[2]), int(a[3]); w = int(a[4]) if len(a) > 4 else 480; c = 4; fr = [frame(((s + b * i) % N) / N, w, w * 9 // 16) for i in range(n)]
        while len(fr) % c: fr.append(fr[-1] * 0)
        save(WIP / f'loop_strip_{VIEW}.png', np.vstack([np.hstack(fr[i:i + c]) for i in range(0, len(fr), c)]))
    elif a[0] == 'loop':
        W, H = (1280, 720) if len(a) < 3 else (int(a[2]), int(a[2]) * 9 // 16); out = OUT / 'field_loop.mp4' if W == 1280 else WIP / 'loop_small.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-', '-an', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'veryslow', '-tune', 'animation', '-crf', a[1] if len(a) > 1 else '18',
                              '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
        first = prev = None; ds = []; t = time.time()
        for i in range(N):
            im = frame(i / N, W, H); p.stdin.write(im.tobytes()); g = im.astype(np.int16)
            if prev is None: first = g
            else: ds.append(float(abs(g - prev).mean()))
            prev = g
        p.stdin.close(); p.wait(); print(f'{out.name}: {N} frames, {out.stat().st_size / 1e6:.2f} MB, {time.time() - t:.0f} s; change from frame to frame, mean {np.mean(ds):.3f} max {np.max(ds):.3f}; last to first {abs(first - prev).mean():.3f}')
if __name__ == '__main__': main()
