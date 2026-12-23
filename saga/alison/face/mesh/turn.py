"""the clip: rest, the eyes leave, a blink inside the turn, the head follows, a polite smile, it goes and the eyes stay.  turn.py [strip]"""
import sys, pathlib, subprocess; sys.path.insert(0, str(pathlib.Path(__file__).parent)); from six import *
def ez(t, a, b): return float(ss(a, b, t))
def key(t, *kv):
    v = kv[0][1]
    for (a, x), (b, y) in zip(kv, kv[1:]): v = v + (y - x) * ez(t, a, b)
    return v
def yaw(t): return key(t, (.0, -25.), (.88, -25.), (1.50, 9.), (1.60, 9.), (1.95, 7.))
def blink(t, t0): f = (t - t0) * 24; return 1 - (np.clip(f / 2, 0, 1) if f < 3 else np.clip(1 - (f - 3) / 4, 0, 1) ** 1.3)       # 2 down, 1 shut, 4 up
def at(t, old):
    A, B = A_([1500., 1300., -60.]), A_([-30., 1250., 0.]); g_ = A + (B - A) * ez(t, .71, .83); y = yaw(t); sm = key(t, (1.95, 0), (2.42, 1.), (2.95, 1.), (3.32, .0)); r = .16 if old else 0.
    return pose(gaze=tuple(g_), yaw=y, pitch=(1 if old else 6) - 4.5 * ez(t, .80, 1.05) + 4.0 * ez(t, 1.15, 1.6) - 1.5 * ez(t, 3.1, 3.5), roll=key(t, (.9, 2.), (1.5, -3.), (3.1, -3.), (3.5, -1.)),
        lid=((.88 if old else .82) + .10 * ez(t, 1.1, 1.3) - .06 * ez(t, 3.25, 3.45)) * blink(t, .96) * blink(t, 3.62 if old else 99), corner=(r + (.60 - r) * sm - .06 * ez(t, 2.95, 3.4), r + (.53 - r) * sm), stretch=1.5 * sm, browin=(1.2 if old else 0) + 2.0 * sm - 1.0 * ez(t, 3.0, 3.4), browout=1.8 * sm, cheek=.1 if old else 0.,
        lag=float(np.clip(yaw(t - .11) - y, -9, 9)))
def clip(who, old, name, W=640, H=640, step=1):
    f = Face(who); d = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', '-threads', '4', str(name)], stdin=subprocess.PIPE)
    for n in range(96): d.stdin.write(f.shot(W, H, at(n / 24, old)).tobytes())
    d.stdin.close(); d.wait()
if __name__ == '__main__':
    if len(sys.argv) > 1:
        rows = []
        for w, o in ((YOUNG, 0), (OLDER, 1)): f = Face(w); rows += [np.hstack([f.shot(320, 320, at(n / 24, o)) for n in r]) for r in ((0, 18, 20, 24, 26, 29), (34, 46, 54, 64, 76, 94))]
        cv2.imwrite(str(OUT / 'wip' / f'turn_{sys.argv[1]}.png'), np.vstack(rows)[..., ::-1])
    else: clip(YOUNG, 0, OUT / 'turn_young.mp4'); clip(OLDER, 1, OUT / 'turn_older.mp4')
