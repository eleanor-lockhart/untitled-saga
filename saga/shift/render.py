"""Look at a shot, or render it. Run from the repository root:

  uv run python saga/shift/render.py still W1 3.5 [w]        one frame, 3.5 s into the shot           -> out/shift/wip/W1_0084.png
  uv run python saga/shift/render.py strip W1 [n=12] [w=480]  n frames spread over the shot, on a sheet -> out/shift/wip/W1_strip.png
  uv run python saga/shift/render.py run W1 3.0 [n=12] [w]    n consecutive frames from 3.0 s           -> out/shift/wip/W1_run.png
  uv run python saga/shift/render.py block W1 [w=640] [every=2] the whole shot, moving: the director watches this -> out/shift/block/W1.mp4
  uv run python saga/shift/render.py final W1 [w=1280] [jobs=4] [threads=8]   numbered frames, only the ones the cut uses (and six each side of every piece), resumes; --all for the whole shot; --force to do them again -> out/shift/final/<w>/W1/f_0000.png
  uv run python saga/shift/render.py time W1 [w=1280]          seconds a frame, averaged over 4 frames

A shot is a function in saga/shift/<folder>/film.py named after it:  def W1(t, W, H): ... return an (H, W, 3) uint8 RGB array.
t is seconds since the shot began. It must depend on t alone (frames are rendered in any order, by many processes at once). If a shot changes only
every second frame, say so with  W1.on = 2  and nobody renders the frames between.  NUMBA_NUM_THREADS is respected."""
import sys, os, time, subprocess, importlib, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = ROOT / 'out/shift'; sys.path[:0] = [str(HERE / 'common'), str(ROOT / 'saga')]
import clock
def fn(i):
    d = HERE / clock.OWNER[i]; sys.path.insert(0, str(d)); return getattr(importlib.import_module('film'), i)
def nframes(i): return round(clock.LEN[i] * clock.FPS)
def used(i, on=1, spare=6):
    """the frames of a shot that the cut shows, with a few to spare at each end of each piece"""
    N = nframes(i); u = set()
    for _, a, b, _, _ in clock.uses(i): u |= set(range(max(0, round(a * clock.FPS) - spare), min(N, round(b * clock.FPS) + spare)))
    return sorted({j // on * on for j in u})
def save(p, im):
    import cv2; p.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(p.stem + f'.{os.getpid()}.tmp.png'); cv2.imwrite(str(q), im[..., ::-1]); os.replace(q, p); return p
def sheet(ims, marks, cols, p):
    import cv2, numpy as np; h, w = ims[0].shape[:2]; o = []
    for im, m in zip(ims, marks):
        b = np.full((18, w, 3), 236, np.uint8); cv2.putText(b, m, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA); o.append(np.vstack([b, im]))
    while len(o) % cols: o.append(np.full_like(o[0], 236))
    return save(p, np.vstack([np.hstack(o[k:k + cols]) for k in range(0, len(o), cols)]))
def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; force = '--force' in sys.argv; every = '--all' in sys.argv; what, i = a[0], a[1]; opt = a[2:]
    if what == 'final':
        w = int(opt[0]) if opt else 1280; jobs = int(opt[1]) if len(opt) > 1 else 4; th = int(opt[2]) if len(opt) > 2 else 8; d = OUT / f'final/{w}/{i}'; d.mkdir(parents=True, exist_ok=True)
        if jobs > 1:
            env = {**os.environ, 'NUMBA_NUM_THREADS': str(th)}; ps = [subprocess.Popen([sys.executable, __file__, 'part', i, str(w), str(k), str(jobs)] + (['--force'] if force else []) + (['--all'] if every else []), env=env) for k in range(jobs)]; bad = sum(p.wait() != 0 for p in ps)
            print(i, 'done' if not bad else f'{bad} PARTS FAILED', len(list(d.glob('f_*.png')))); sys.exit(1 if bad else 0)
        what, opt = 'part', [str(w), '0', '1']
    f = fn(i); on = getattr(f, 'on', 1); N = nframes(i); size = lambda w: (w, w * 9 // 16)
    if what == 'part':
        w, k, n = map(int, opt); d = OUT / f'final/{w}/{i}'; d.mkdir(parents=True, exist_ok=True); fr = list(range(0, N, on)) if every else used(i, on)
        for j in fr[k::n]:
            p = d / f'f_{j:04d}.png'
            if force or not p.exists(): save(p, f(j / clock.FPS, *size(w)))
        return
    if what == 'still': t = float(opt[0]); w = int(opt[1]) if len(opt) > 1 else 960; j = round(t * clock.FPS); t0 = time.time(); print(save(OUT / f'wip/{i}_{j:04d}.png', f(j / clock.FPS, *size(w))), '%.1f s' % (time.time() - t0)); return
    if what == 'strip': n = int(opt[0]) if opt else 12; w = int(opt[1]) if len(opt) > 1 else 480; js = [round(k * (N - 1) / (n - 1)) // on * on for k in range(n)]; name = 'strip'
    if what == 'run': j0 = round(float(opt[0]) * clock.FPS); n = int(opt[1]) if len(opt) > 1 else 12; w = int(opt[2]) if len(opt) > 2 else 480; js = [min(j0 + k, N - 1) for k in range(n)]; name = 'run'
    if what in ('strip', 'run'): print(sheet([f(j // on * on / clock.FPS, *size(w)) for j in js], [f'{i}  {j / clock.FPS:.2f} s  #{j}' for j in js], 4 if n > 6 else 3, OUT / f'wip/{i}_{name}.png')); return
    if what == 'time': w = int(opt[0]) if opt else 1280; f(0, *size(w)); t0 = time.time(); [f(q * clock.LEN[i], *size(w)) for q in (.1, .4, .6, .9)]; print(i, w, '%.2f s a frame' % ((time.time() - t0) / 4), 'threads', os.environ.get('NUMBA_NUM_THREADS', 'all')); return
    if what == 'block':
        w = int(opt[0]) if opt else 640; ev = max(int(opt[1]) if len(opt) > 1 else 2, on); W, H = size(w); H -= H % 2; p = OUT / f'block/{i}.mp4'; p.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(f'{i}.{os.getpid()}.tmp.mp4'); t0 = time.time()
        x = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', f'{clock.FPS}', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(q)], stdin=subprocess.PIPE)
        for j in range(N):
            if j % ev == 0: im = f(j / clock.FPS, W, H).tobytes()
            x.stdin.write(im)
        x.stdin.close(); x.wait(); os.replace(q, p); print(p, '%.0f s' % (time.time() - t0)); return
if __name__ == '__main__': main()
