"""Put the film together from the best there is at this moment.
  uv run python saga/shift/cut.py NAME [--w 960] [--from W1] [--to END] [--blocks] [--crf 20] [--mute] [--list]
The order and the lengths are clock.CUT. For each piece: finished frames (out/shift/final/<any width>/<ID>, if none that it needs is missing), else the block (out/shift/block/<ID>.mp4), else a grey slate.
--from and --to take a shot (W2) or one piece of it (W2.3).
Sound: out/shift/sound/mix.wav if it is there.   -> out/shift/cuts/NAME.mp4"""
import sys, os, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE / 'common'), str(HERE)]
import clock, cv2, numpy as np
OUT = HERE.parents[1] / 'out/shift'; a = sys.argv[1:]
def opt(n, d): return a[a.index(n) + 1] if n in a else d
def frames_dir(i, a, b):
    """the widest finished frames that hold everything from frame a up to b of shot i, and whether they are on ones or twos"""
    for d in sorted((OUT / 'final').glob('*'), key=lambda p: -int(p.name) if p.name.isdigit() else 0):
        q = d / i; h = {int(p.stem[2:]) for p in q.glob('f_*.png')} if q.is_dir() else set()
        if not h: continue
        s = 2 if all(j % 2 == 0 for j in h) else 1
        if all(j // s * s in h for j in range(a, b)): return q, s
    return None, 1
def source(i, a, b, blocks):
    """what there is of frames a..b of shot i: a name, and a generator of pictures (None: the same again)"""
    if not blocks:
        q, s = frames_dir(i, a, b)
        if q: return 'final ' + q.parent.name, (cv2.imread(str(q / f'f_{j // s * s:04d}.png')) if j % s == 0 or j == a else None for j in range(a, b))
    p = OUT / f'block/{i}.mp4'
    if p.exists():
        def g():
            c = cv2.VideoCapture(str(p)); last = None
            for j in range(b):
                ok, x = c.read(); last = x if ok else last
                if j >= a: yield last
        return 'block', g()
    def slate():
        x = np.full((270, 480, 3), 70, np.uint8); cv2.putText(x, i, (190, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (150, 150, 150), 2, cv2.LINE_AA)
        for j in range(a, b): yield x if j == a else None
    return 'MISSING', slate()
def segs(first='W1', last='END'):
    """the rows of the cut from the first use of one shot to the last use of another, in frames: (shot, from, to, film frame, name)"""
    R = [(i, round(a * 24), round(b * 24), round(x * 24), n) for i, a, b, x, n in clock.SEGS]; k0 = min(k for k, r in enumerate(R) if r[0] == first or r[4] == first); k1 = max(k for k, r in enumerate(R) if r[0] == last or r[4] == last); return R[k0:k1 + 1]
def main():
    W = int(opt('--w', 960)); H = W * 9 // 16; H -= H % 2; R = segs(opt('--from', 'W1'), opt('--to', 'END')); blocks = '--blocks' in a
    if '--list' in a:
        for i, p, q, x, n in R: print('%-5s %-8s %5d %4d..%4d  %s' % (n, i, x, p, q, source(i, p, q, blocks)[0]))
        return
    out = OUT / f'cuts/{a[0]}.mp4'; out.parent.mkdir(parents=True, exist_ok=True); wav = OUT / 'sound/mix.wav'; T0 = R[0][3] / 24; D = sum(q - p for _, p, q, _, _ in R) / 24; snd = wav.exists() and '--mute' not in a
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '24', '-i', '-'] + (['-ss', str(T0), '-t', str(D), '-i', str(wav)] if snd else [])
    cmd += ['-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', opt('--preset', 'fast'), '-tune', 'animation', '-crf', opt('--crf', '20'), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709'] + (['-c:a', 'aac', '-b:a', '192k'] if snd else []) + ['-movflags', '+faststart', str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE); miss = []; n = 0
    for i, f0, f1, _, name in R:
        what, g = source(i, f0, f1, blocks); miss += [name] if what == 'MISSING' else []; last = None
        for x in g:
            if x is not None: last = (x if x.shape[1] == W else cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA if x.shape[1] > W else cv2.INTER_LINEAR)).tobytes()
            p.stdin.write(last); n += 1
    p.stdin.close(); p.wait(); print(out, f'{n} frames', f'{out.stat().st_size / 1e6:.1f} MB', 'sound' if snd else 'mute', 'missing: ' + ' '.join(miss) if miss else 'nothing missing')
if __name__ == '__main__': main()
