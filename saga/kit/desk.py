"""The director's desk: where everything stands, and looking at a lot of it at once. From the root of the repository:   uv run python saga/kit/desk.py FILM WHAT ...

  state                                  every shot: no block yet | not handed over | waiting to be drawn | block newer than its finished frames | done
  look A B ... [--n 7] [--w 270]         a row of N pictures from each block: one glance over many shots
  cuts [--w 300]                         every cut: the last picture of a shot beside the first of the next. Do they belong together? Same place in the picture for the eye, no jump of light you did not want
  frames A FROM [--n 36] [--step 2]      pictures in a row from second FROM of a shot, for an action. --cut NAME: of a joined film, FROM in its own seconds
  fin A B ... [--n 5] [--w 380]          finished frames: flashing measured on EVERY frame (the limit is 25%), and a row of them. Do this before a shot is called done: stills hide flashing
  fresh [A ...]                          are the finished frames the newest version of the shot? compared with its block, picture by picture
  pairs [A ...] [--w 460]                block and finished frame side by side, at the moment where they differ most. What a change of light, or a line of one pixel, has done to a shot since you approved it
  stale [A ...] [--gate CMD]             stricter than fresh, and slow: draws one frame of every finished shot from the present code and compares it pixel by pixel. Once, at the very end
  shake [A ...]                          does a body jump there and back in every frame? It does when it is drawn on twos and the camera travels on ones: put WHERE it is on ones, only what it does on twos.
                                         A map for each shot (wip/desk/shake/A.png): a whole figure that glows is the fault; clouds are ruled lines, and a blow shakes on purpose
  flips [A ...] [--n 12]                 what changes and is as before within four drawings: a lock that loses its light, a wall that goes out. Half a minute for a film. Rows of drawings, the longer ones first;
                                         most of it is a hand going by, a shot, or a lamp that signals
  big A B ...                            four finished frames of a shot, large, in one picture (wip/desk/big/A.png), for somebody who has seen nothing yet and looks for mistakes only
  ears [WAV]                             the mix as a picture: spectrum and loudness, every cut marked. A silence that was planned must be there, and black
  hand A B ...                           hand shots over to be drawn (saga/kit/worker.sh FILM does it; start two). Again after every change

Pictures go to out/FILM/wip/desk/WHAT.png (cuts: cuts_1.png ...); --out FILE: somewhere else."""
import sys, time, pathlib, argparse
KIT = pathlib.Path(__file__).resolve().parent; ROOT = KIT.parents[1]; sys.path.insert(0, str(KIT))
import make, cv2, numpy as np

def video(p):
    c = cv2.VideoCapture(str(p)); L = []
    while True:
        ok, x = c.read()
        if not ok: return L
        L.append(x)
def cell(x, w, name):
    b = cv2.resize(x, (w, w * x.shape[0] // x.shape[1]), interpolation=cv2.INTER_AREA); n = 7 * len(name) + 8; b[:16, :n] = b[:16, :n] // 4; cv2.putText(b, name, (4, 12), 0, .4, (255, 255, 255), 1, cv2.LINE_AA); return b
def grid(rows):
    w = max(sum(c.shape[1] for c in r) for r in rows); return np.vstack([np.pad(r, ((0, 3), (0, w - r.shape[1]), (0, 0))) for r in (np.hstack(r) for r in rows)])
def put(p, im): p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), im); print(p, f'{im.shape[1]} x {im.shape[0]}')
def when(p): return p.stat().st_mtime if p.exists() else 0.
def finished(o, i): return sorted((o / f'final/1920/{i}').glob('f_*.png'))
def drawn(o, i, h): return max(min(map(when, h)), when(o / f'done/{i}'))      # since when its frames are right. A frame which came out as before is not written again and keeps its old time

def state(o, C):
    B = {k: [] for k in ('no block', 'not handed over', 'waiting', 'block is newer', 'done')}
    for i in C.ID:
        b, f, fr = when(o / f'block/{i}.mp4'), when(o / f'ready/{i}'), finished(o, i); t = drawn(o, i, fr) if fr else 0.
        B['no block' if not b else 'not handed over' if not f else 'waiting' if t < f else 'block is newer' if b > t + 5 else 'done'].append(i)
    print(time.strftime('%T'), len(C.ID), 'shots'); [print(f'{k:16}{len(v):4}  ', *v) for k, v in B.items()]; print('being drawn          ', *[p.name for p in (o / 'busy').glob('*')])
def look(o, S, n, w):
    R = []
    for i in S:
        L = video(o / f'block/{i}.mp4')
        if not L: print(i, 'has no block'); continue
        R.append([cell(L[k], w, f'{i} {k / 24:.2f}') for k in (int(round(q)) for q in np.linspace(0, len(L) - 1, n))])
    return grid(R)
def cuts(o, C, w, out, cols=3, rows=10):
    E = []; h = w * 9 // 16
    for name, a, b, *_ in C.SEGS:
        L = video(o / f'block/{name}.mp4') or [np.full((h, w, 3), 40, np.uint8)]; E.append([cell(L[min(len(L) - 1, max(0, round(t * 24)))], w, name) for t in (a, b - 1 / 24)])
    T = [np.hstack([E[k][1], E[k + 1][0], np.zeros((h, 8, 3), np.uint8)]) for k in range(len(E) - 1)]; per = cols * rows
    for p in range(0, len(T), per): t = T[p:p + per]; put(out.with_name(f'cuts_{p // per + 1}.png'), grid([t[q:q + cols] for q in range(0, len(t), cols)]))
def frames(o, i, t0, n, step, cut, w=310, cols=6):
    if cut: c = cv2.VideoCapture(str(o / f'cuts/{cut}.mp4')); c.set(1, round(t0 * 24)); L = [c.read()[1] for _ in range(n * step)]; L = [x for x in L if x is not None]; s = round(t0 * 24)
    else: L = video(o / f'block/{i}.mp4')[round(t0 * 24):]; s = round(t0 * 24)
    P = [cell(L[k], w, f'{(s + k) / 24:.2f}') for k in range(0, min(len(L), n * step), step)]; return grid([P[k:k + cols] for k in range(0, len(P), cols)])
def fin(o, S, n, w):
    import flash; R = []
    for i in S:
        fs = finished(o, i)
        if not fs: print(i, 'has no finished frames'); continue
        keep = {int(round(k)) for k in np.linspace(0, len(fs) - 1, n)}; L = []; row = []
        for k, f in enumerate(fs):
            a = cv2.imread(str(f))
            if a is None: print('   UNREADABLE', f); continue
            L.append(flash.light(a)); row += [cell(a, w, f'{i} {int(f.stem[2:]) / 24:.2f}')] if k in keep else []
        on = 2 if len(fs) > 2 and int(fs[1].stem[2:]) - int(fs[0].stem[2:]) == 2 else 1; L = np.repeat(np.array(L), on, 0); m = flash.measure(L, 24.)[1].max(); print(f'{i:4} {len(fs):4} frames{" on twos" if on == 2 else ""}, flashing {100 * m:.0f}%', 'OVER THE LIMIT' if m > .25 else ''); R.append(row)
    return grid(R)
def fresh(o, S):
    small = lambda x: cv2.GaussianBlur(cv2.resize(x, (160, 90), interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype(np.float32); bad = []
    for i in S:
        h = {int(f.stem[2:]): f for f in finished(o, i)}; B = video(o / f'block/{i}.mp4') if h else []
        if not B: continue
        d = [np.abs(small(cv2.imread(str(h[j]))) - small(B[j])).mean() for j in (int(round(q)) for q in np.linspace(0, len(B) - 1, 7)) for j in ((j,) if j in h else (j - 1,)) if j in h]; again = when(o / f'ready/{i}') > min(map(when, h.values()))
        if max(d) > 3: print(f'{i:4} differs from its block by {max(d):.1f} of 255', '(will be drawn again)' if again else ''); bad += [] if again else [i]
    print('hand over again:', *bad) if bad else print('all of them are the newest version, or will be drawn again')
def pairs(o, S, w):
    small = lambda x: cv2.GaussianBlur(cv2.resize(x, (160, 90), interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype(np.float32); R = []
    for i in S:
        h = {int(f.stem[2:]): f for f in finished(o, i)}; B = video(o / f'block/{i}.mp4') if h else []
        if not B: continue
        d, j, k = max((float(np.abs(small(cv2.imread(str(h[k]))) - small(B[j])).mean()), j, k) for j in (int(round(q)) for q in np.linspace(0, len(B) - 1, 13)) for k in ((j,) if j in h else (j - 1,)) if k in h)
        R.append(np.hstack([cell(B[j], w, f'{i} block {j / 24:.2f}  {d:.1f}'), cell(cv2.imread(str(h[k])), w, 'finished'), np.zeros((w * 9 // 16, 8, 3), np.uint8)]))
    return grid([R[q:q + 2] for q in range(0, len(R), 2)])
def stale(film, o, S, gate):
    import subprocess
    for i in S:
        h = finished(o, i)
        if not h: print(f'{i:4} not compared: no finished frames', flush=True); continue
        if when(o / f'ready/{i}') > drawn(o, i, h) or (o / f'busy/{i}').exists(): print(f'{i:4} not compared: it is to be drawn again', flush=True); continue
        f = h[len(h) * 2 // 5]; k = int(f.stem[2:]); t0 = time.time(); q = subprocess.run([*gate.split(), 'uv', 'run', 'python', str(KIT / 'make.py'), film, 'still', i, f'{k / 24 + .002:.4f}', '1920'], capture_output=True, text=True, cwd=ROOT); p = o / f'wip/{i}_{k:04d}.png'
        if when(p) < t0: print(f'{i:4} could not be drawn:', (q.stderr or q.stdout)[-200:].replace('\n', ' '), flush=True); continue
        e = np.abs(cv2.imread(str(f)).astype(int) - cv2.imread(str(p))); print(f'{i:4} {"the same" if not e.any() else f"the same but for rounding: {(e.max(2) > 0).sum()} pixels" if e.max() <= 24 and (e.max(2) > 0).mean() < .001 else f"CHANGED: {100 * (e.max(2) > 24).mean():.2f}% of the picture. Hand it over again"}', flush=True)
def _shake(a):
    """of one shot: how often each place of the picture turns back by more than 3 px (at 1920), over two thirds of a second. Only where there is something to see: in a black wall with hardly a line the flow is noise"""
    o, i = a; cv2.setNumThreads(1); D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); g, L = [], []
    for f in finished(o, i): x = cv2.resize(cv2.imread(str(f)), (640, 360), interpolation=cv2.INTER_AREA); L.append(x); g.append(cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (0, 0), 1.2))
    best = (0., 0, 0, 0, 0.); fl = [D.calc(a, b, None) for a, b in zip(g, g[1:])]; M = []
    for a, b, x in zip(fl, fl[1:], g[1:]): x = x.astype(np.float32); c = cv2.blur(x * x, (21, 21)) - cv2.blur(x, (21, 21)) ** 2; u, v = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2); M.append(((a * b).sum(2) < -.6 * u * v) & (np.minimum(u, v) > 1.) & (c > 16.))
    M = np.array(M, np.float32); n = min(16, len(M)); hot = None
    for q in range(0, len(M) - n + 1, 4) if n > 11 else ():
        m = M[q:q + n].mean(0); s = cv2.GaussianBlur(m, (0, 0), 7); k = float(s.max())
        if k > best[0]: y, x = np.unravel_index(int(s.argmax()), s.shape); best = (k, q, x * 3, y * 3, float((s > .55).mean() * 100)); hot = cv2.addWeighted(L[q + n // 2], .55, cv2.applyColorMap(np.clip(m * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), .8, 0)
    if hot is not None: p = o / f'wip/desk/shake/{i}.png'; p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), hot)
    return i, best
def shake(o, S):
    import concurrent.futures as cf
    S = [i for i in S if len(h := finished(o, i)) > 2 and int(h[1].stem[2:]) - int(h[0].stem[2:]) == 1]                   # a shot that is on twos altogether cannot do it
    with cf.ProcessPoolExecutor(6) as ex: R = sorted(ex.map(_shake, [(o, i) for i in S]), key=lambda r: -r[1][4])
    for i, (k, q, x, y, a) in R:
        if a > .5: print(f'{i:4} {a:5.1f}% of the picture turns back in most frames, from {q / 24:.2f} s, worst at ({x},{y}); look at {o / f"wip/desk/shake/{i}.png"}')
    print(len(R), 'shots with a new picture in every frame looked at')
def _flips(a):
    """of one shot: the places that change and are as before again after one to four drawings"""
    o, i = a; cv2.setNumThreads(1); A, K, R = [], [], []
    for f in finished(o, i):
        x = cv2.resize(cv2.imread(str(f)), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if not A or np.abs(x - A[-1]).max() >= 2: A.append(x); K.append(f)
    for n in (1, 2, 3, 4):
        for k in range(1, len(A) - n):
            s = (np.min([np.abs(A[j] - A[k - 1]).max(-1) for j in range(k, k + n)], 0) - 2.2 * np.abs(A[k + n] - A[k - 1]).max(-1) > 26).astype(np.uint8)
            if s.sum() < 8: continue
            st = cv2.connectedComponentsWithStats(s, connectivity=8)[2][1:]; x, y, w, h, m = map(int, st[st[:, 4].argmax()])
            if m >= 8: R.append((m, i, n, (x / 1.6, y / .9, (x + w) / 1.6, (y + h) / .9), K[max(k - 3, 0):][:8], int(K[k].stem[2:])))
    return sorted(R, key=lambda r: -r[0])[:3]
def flips(o, S, n):
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(4) as ex: R = sorted([r for q in ex.map(_flips, [(o, i) for i in S]) for r in q], key=lambda r: (r[2] < 2, -r[0]))
    rows = []
    for m, i, d, (x0, y0, x1, y1), F, k in R[:n]:
        print(f'{i:4} frame {k:4}, for {d} drawing{"s" * (d > 1)}, at x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} %'); q = min(max(x1 - x0, y1 - y0, 10) * .8, 50); cx, cy = (min(max(v, q), 100 - q) for v in ((x0 + x1) / 2, (y0 + y1) / 2)); row = []
        for f in F: a = cv2.imread(str(f)); h, w = a.shape[:2]; row.append(cell(a[int((cy - q) / 100 * h):int((cy + q) / 100 * h), int((cx - q) / 100 * w):int((cx + q) / 100 * w)], 240, f'{i} {int(f.stem[2:])}'))
        rows.append(np.hstack(row + [np.zeros_like(row[0])] * (8 - len(row))))
    print(len(R), 'places in', len(S), 'shots'); h = min((r.shape[0] for r in rows), default=0); return np.vstack([r[:h] for r in rows]) if rows else np.zeros((9, 16, 3), np.uint8)
def big(o, S):
    for i in S:
        h = finished(o, i)
        if not h: print(i, 'has no finished frames'); continue
        q = [cell(cv2.imread(str(f)), 960, f'{i} {int(f.stem[2:]) / 24:.2f}') for f in (h[min(int(u * len(h)), len(h) - 1)] for u in (.06, .36, .66, .97))]; put(o / f'wip/desk/big/{i}.png', np.vstack([np.hstack(q[:2]), np.hstack(q[2:])]))
def ears(C, wav):
    import wave
    w = wave.open(str(wav)); sr, ch, n, sw = w.getframerate(), w.getnchannels(), w.getnframes(), w.getsampwidth(); raw = np.frombuffer(w.readframes(n), np.uint8).reshape(-1, sw)
    x = (np.concatenate([np.zeros((len(raw), 4 - sw), np.uint8), raw], 1).copy().view('<i4')[:, 0] / 2147483648.).astype(np.float32).reshape(-1, ch); m = x.mean(1); print(f'{n / sr:.2f} s, {sr} Hz, {ch} channels, peak {np.abs(x).max():.2f}, {int((np.abs(x) > .999).sum())} samples at the limit')
    ROW, W, H, N = 50., 1900, 150, 4096; hop = sr * ROW / W; win = np.hanning(N); fr = np.fft.rfftfreq(N, 1 / sr); idx = np.clip(np.searchsorted(fr, np.geomspace(30, 16000, H + 1)), 1, len(fr) - 1); R = []
    for r in range(int(np.ceil(n / sr / ROW))):
        im = np.zeros((H + 46, W), np.uint8)
        for c in range(W):
            p = int((r * W + c) * hop); s = m[max(0, p - N // 2):p + N // 2]; s = np.pad(s, (0, N - len(s))); S = np.abs(np.fft.rfft(s * win)) / N * 4; im[:H, c] = np.clip((20 * np.log10(np.array([S[idx[k]:max(idx[k] + 1, idx[k + 1])].max() for k in range(H)]) + 1e-7) + 96) * 2.9, 0, 255)[::-1]
            q = x[max(0, p - sr // 20):p + sr // 20]; h = int(np.clip((20 * np.log10(np.sqrt((q ** 2).mean()) + 1e-6) + 60) / 1.5, 0, 40)) if len(q) else 0; im[H + 46 - h:, c] = 190
        rgb = cv2.applyColorMap(im, cv2.COLORMAP_INFERNO)
        for _, a, b, t, name in C.SEGS:
            if r * ROW <= t < (r + 1) * ROW: u = int((t - r * ROW) / ROW * W); rgb[:, u] = (90, 255, 90); cv2.putText(rgb, name, (u + 2, 11), 0, .38, (255, 255, 255), 1, cv2.LINE_AA)
        R.append([rgb])
    return grid(R)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('film'); p.add_argument('what', choices='state look cuts frames fin fresh pairs stale shake flips big ears hand'.split()); p.add_argument('names', nargs='*'); p.add_argument('--n', type=int); p.add_argument('--w', type=int); p.add_argument('--step', type=int, default=2); p.add_argument('--cut'); p.add_argument('--gate', default=str(KIT / 'gate.sh')); p.add_argument('--out')
    a = p.parse_intermixed_args(); film, o = make.enter(a.film); import clock as C
    out = pathlib.Path(a.out) if a.out else o / f'wip/desk/{a.what}.png'; bad = [i for i in a.names if a.what in ('look', 'fin', 'fresh', 'pairs', 'stale', 'shake', 'flips', 'big', 'hand') and i not in C.ID]
    if bad: raise SystemExit(f'there is no shot {" ".join(bad)}. There are: ' + ' '.join(C.ID))
    if a.what == 'state': state(o, C)
    elif a.what == 'look': put(out, look(o, a.names, a.n or 7, a.w or 270))
    elif a.what == 'cuts': cuts(o, C, a.w or 300, out)
    elif a.what == 'frames': shot = None if a.cut else a.names[0]; put(out, frames(o, shot, float(a.names[0 if a.cut else 1]), a.n or 36, a.step, a.cut))
    elif a.what == 'fin': put(out, fin(o, a.names, a.n or 5, a.w or 380))
    elif a.what == 'fresh': fresh(o, a.names or C.ID)
    elif a.what == 'pairs': put(out, pairs(o, a.names or C.ID, a.w or 460))
    elif a.what == 'stale': stale(str(film), o, a.names or C.ID, a.gate)
    elif a.what == 'shake': shake(o, a.names or C.ID)
    elif a.what == 'flips': put(out, flips(o, a.names or C.ID, a.n or 12))
    elif a.what == 'big': big(o, a.names)
    elif a.what == 'ears': put(out, ears(C, a.names[0] if a.names else o / 'sound/mix.wav'))
    elif a.what == 'hand': (o / 'ready').mkdir(parents=True, exist_ok=True); [(o / f'ready/{i}').touch() for i in a.names]; print('handed over:', *a.names)
