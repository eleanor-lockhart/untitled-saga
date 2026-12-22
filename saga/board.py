"""board: the storyboard's tools. Everything here is made from the film's own model or measures a picture against it.

    board.clay(kw)              one drawing of a shot, small and fast: dict of grey, depth, line, mask, final (uint8)
    board.sheet(frame, times)   a board: one panel a time, numbered, with its seconds and its length
    board.rough(film, out, wav) THE LIGHT ANIMATIC: the film moving in its real lights, flat, uncut by any line; and its colour strip
    board.overhead(film, times, out)   cameras, lamps, beams and faces from above. board.animatic: held panels, for when nothing moves yet
    board.snap(img)             any picture -> the sixteen registers, nothing between (and how far it had to move)
    board.ask(kw)               the shadowless grey that is sent with a question about light, and its material ids; board.only() makes a mask
    board.overlay(a, b)         our lines in red over somebody's picture. Judged by eye: a score was tried and it could not tell that the witch was missing
    board.three(img)            the squint: three values, 64 wide          board.tone(img)   percentiles, chroma, nine zones
    board.econte(film, dir)     the page: a numbered sheet and what the viewer should know after every cut, from film.BOARD. Needs no frame() yet

    uv run python saga/board.py film_found 3 9.5 12 15 17 20.5 21.7 24.5 26 31      writes out/board/film_found/

kw is what a film's frame(t) returns. A generated picture may be looked at and measured here. It is never pasted."""
import importlib, pickle, subprocess, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import burin, coven as CV, press
ROOT = Path(__file__).parents[1]

def clay(kw, W=960, H=540, final=True):
    """grey: form under one flat light, no style. depth: near is white. line: silhouettes and creases. mask: one grey a material."""
    cam, P = kw['cam'], kw['P']; eps = .5 / cam.mm * 36 / W; e = np.array(cam.eye)
    key = burin.light(0, (-.45, -.65, .62), .75, -1)
    M, T, F, K, Z = burin.trace(CV.scene, CV.phase, W, H, cam.row(), P, np.array([key], float), 6000., .28, eps, CV.GROUND)
    hit = M >= 0; g = np.where(hit, np.clip(T, 0, 1) ** .8 * 215 + 25, 245).astype(np.uint8)
    lz = np.log(np.clip(Z, .2, 3000)); lo, hi = np.log(.3), np.log(200.); d = np.where(hit, (1 - np.clip((lz - lo) / (hi - lo), 0, 1)) * 255, 0).astype(np.uint8)
    jump = lambda a, t: (np.abs(np.diff(a, axis=1, prepend=a[:, :1])) > t) | (np.abs(np.diff(a, axis=0, prepend=a[:1])) > t)
    line = np.where(jump(lz, .06) | jump(M.astype(float), .5), 0, 255).astype(np.uint8)
    out = dict(grey=g, depth=d, line=line, mask=np.where(hit, M.astype(int) * 9, 0).astype(np.uint8))
    if final: out['final'] = press.shot(W=W, H=H, ss=1, **kw)
    return out

def _lab(rgb): return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
OWNED = (4, 5, 6, 7, 13, 15)                                                             # green is the witch, D is alarm, F is tended light: never by accident
def snap(img, block=1, allow=()):
    """-> (register index of every pixel, the picture in registers, mean distance moved in Lab). block>1 judges masses, not marks.
    Owned registers are left out unless allowed by name: nearest-colour turns desert sand into the lamp (tried; it did)."""
    im = img if block == 1 else cv2.resize(img, (img.shape[1] // block, img.shape[0] // block), interpolation=cv2.INTER_AREA)
    pal = (burin.SRGB * 255).round().astype(np.uint8); a = _lab(im).reshape(-1, 1, 3); b = _lab(pal[None])[0]; b[[k for k in OWNED if k not in allow]] = 1e6
    idx = np.empty(len(a), int); far = np.empty(len(a))
    for s in range(0, len(a), 200000): d = np.linalg.norm(a[s:s + 200000] - b[None], axis=2); idx[s:s + 200000] = d.argmin(1); far[s:s + 200000] = d.min(1)
    idx = idx.reshape(im.shape[:2]); return idx, pal[idx], float(far.mean())

def ask(kw, W=2048, H=1152):
    """What is sent when the question is about light: form only, lit from the lens, no cast shadow, so that no answer is already in it. -> grey, clay"""
    c = clay(kw, W, H, False); cam = kw['cam']; head = burin.light(0, tuple(-cam.f + .25 * cam.u), .8, -1, near=1e6)
    M, T, *_ = burin.trace(CV.scene, CV.phase, W, H, cam.row(), kw['P'], np.array([head], float), 6000., .3, .5 / cam.mm * 36 / W, CV.GROUND)
    c['grey'] = np.where(M >= 0, np.clip(T, 0, 1) ** .9 * 190 + 40, 245).astype(np.uint8); c['ids'] = M; return c
def only(c, *materials):
    """a hard mask from ask(): white where these materials are (what may change), black elsewhere. -1 is the sky"""
    return np.where(np.isin(c['ids'], materials), 255, 0).astype(np.uint8)

def three(img):
    """The squint: 64 wide, three values. If the shot does not read here it does not read."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(float); lo, hi = np.percentile(g, 2), max(g.max(), np.percentile(g, 2) + 12)
    v = np.array([12, 96, 235], np.uint8)[np.digitize((g - lo) / (hi - lo), (.16, .5))]; return cv2.resize(v, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
def overlay(layout, picture):
    """The layout's lines in red over the picture. Go round it shape by shape: is each one there, in place, the same size? No score does this (tried)."""
    h, w = layout['line'].shape; p = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA).copy(); p[cv2.erode(layout['line'], np.ones((2, 2), np.uint8)) == 0] = (255, 40, 40); return p
def tone(img):
    """L* at five percentiles, mean chroma, and L* of nine zones. Compare pattern and ratio with ours, never level: image models like it lighter."""
    a = _lab(cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)); L = a[..., 0]
    return dict(L={q: round(float(np.percentile(L, q)), 1) for q in (1, 5, 50, 95, 99)}, chroma=round(float(np.hypot(a[..., 1], a[..., 2]).mean()), 1), zones=[[round(float(z.mean()), 1) for z in np.array_split(r, 3, 1)] for r in np.array_split(L, 3, 0)])

def econte(film, out):
    """The page a film is judged against. film.BOARD: rows of (seconds, what happens, whose light, lamp side / the other thing / she faces, sound, the viewer now knows)."""
    B = film.BOARD; ends = [b[0] for b in B[1:]] + [film.DUR]; rows = [f'| {k + 1:02d} | {b[0]:.2f} | {e - b[0]:.2f} | ' + ' | '.join(b[1:]) + ' |' for k, (b, e) in enumerate(zip(B, ends))]
    head = '| # | at | holds | happens | light | lamp / the other thing / she faces | sound | the viewer now knows |\n|---|---|---|---|---|---|---|---|\n'
    d = Path(out); d.mkdir(parents=True, exist_ok=True); hasattr(film, 'frame') and sheet(film.frame, getattr(film, 'PANELS', None) or [(b[0] + e) / 2 for b, e in zip(B, ends)], film.DUR, out=d / 'board.png', starts=[b[0] for b in B])
    (d / 'ECONTE.md').write_text(f'# {film.__name__}: the page\n\n' + ('![board](board.png)\n\n' if hasattr(film, 'frame') else '') + head + '\n'.join(rows) + '\n')

def _label(im, text):
    bar = np.full((34, im.shape[1], 3), 16, np.uint8); cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (232, 236, 244), 1, cv2.LINE_AA); return np.vstack([im, bar])
def sheet(frame, times, dur, cols=3, kind='final', out=None, starts=None, labels=None):
    W, H = 640, 360; st = starts or times; rgb = lambda a: a if a.ndim == 3 else np.repeat(a[..., None], 3, 2); pan = []
    for k, t in enumerate(times):
        n = (st[k + 1] if k + 1 < len(st) else dur) - st[k]; c = clay(frame(t), W, H, kind in ('final', 'three')); c['three'] = three(c['final']) if 'final' in c else None
        pan.append(_label(rgb(c[kind]), f'{k + 1:02d}   {st[k]:.2f}s   holds {n:.2f}s' + (f'   {labels[k]}' if labels else '')))
    while len(pan) % cols: pan.append(np.full_like(pan[0], 16))
    s = np.vstack([np.hstack(pan[i:i + cols]) for i in range(0, len(pan), cols)])
    if out: press.save(out, s)
    return s
def animatic(frame, times, dur, out, wav=None, kind='final', W=960, H=540, starts=None):
    """Held panels. times: the instant each panel shows. starts: when it is cut to (if not given, the times themselves)."""
    st = starts or times
    d = Path(out).parent / '_panels'; d.mkdir(parents=True, exist_ok=True); txt = []
    for k, t in enumerate(times):
        c = clay(frame(t), W, H, kind in ('final', 'three')); a = three(c['final']) if kind == 'three' else c[kind]; press.save(d / f'{k:03d}.png', a if a.ndim == 3 else np.repeat(a[..., None], 3, 2))
        txt += [f"file '{k:03d}.png'", f'duration {(st[k + 1] if k + 1 < len(st) else dur) - (st[k] if k else 0):.4f}']
    (d / 'list.txt').write_text('\n'.join(txt + [txt[-2]]) + '\n')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(d / 'list.txt'), *(['-i', str(wav)] if wav else []), '-vf', 'fps=24,tpad=stop_mode=clone:stop_duration=20', '-r', '24', '-t', str(dur), '-pix_fmt', 'yuv420p', '-crf', '18', str(out)], check=True)

# ------------------------------------------------------------------ the film in its own light, before any line is cut
_LAST = {}
def flat(film, t, W=480, H=270):
    """One frame in flat registers: the real lights, beams, eyes and what is drawn by hand on top. No engraving (the line gap is closed). A held frame is drawn once."""
    k = film.frame(t); key = pickle.dumps((W, H, k))
    if _LAST.get('key') != key: _LAST.update(key=key, im=press.shot(W=W, H=H, ss=1, gap=.499, **{**k, 'glow': 0}))
    im = _LAST['im']; return film.over(im.copy(), t, k['cam']) if hasattr(film, 'over') else im
def rough(film, out, wav=None, fps=12, W=480, H=270, a=0., b=None):
    """The light animatic: the film moving, at 12, in flat() . With the colour strip beneath it as rough_strip.png. This is what Ellie watches and what is locked."""
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); b = b or film.DUR; reg = []; n = int(round((b - a) * fps))
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', *(['-ss', str(a), '-i', str(wav)] if wav else []), '-t', str(b - a), '-vf', 'scale=960:540:flags=neighbor', '-r', '24', '-pix_fmt', 'yuv420p', '-crf', '17', str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        im = flat(film, a + i / fps, W, H); ff.stdin.write(im.tobytes()); reg.append(np.bincount(snap(im, allow=OWNED)[0].ravel(), minlength=16) / im[..., 0].size)
    ff.stdin.close(); assert ff.wait() == 0; strip(np.array(reg), film, a, fps, out.with_name(out.stem + '_strip.png')); return np.array(reg)
def strip(reg, film, a, fps, out):
    """The whole film as one band: each column a frame, stacked by register. Under it, when tended light F, witch green, white A and alarm D are on screen, however small."""
    n = len(reg); w = max(1, 1536 // n); pal = (burin.SRGB * 255).round().astype(np.uint8); im = np.full((330, n * w, 3), 16, np.uint8)
    for i, r in enumerate(reg):
        y = np.r_[0, np.cumsum(r)] * 200
        for q in range(16): im[int(round(y[q])):int(round(y[q + 1])), i * w:(i + 1) * w] = pal[q]
        for row, qs in enumerate(((15,), (4, 5, 6, 7), (10,), (13,))):
            v = r[list(qs)].sum()
            if v > 0: h = int(np.clip(4 + 22 * v ** .33, 4, 26)); y0 = 234 + row * 28; im[y0 - h:y0, i * w:(i + 1) * w] = pal[qs[-1] if row != 1 else 6]
    for c in [b[0] for b in getattr(film, 'BOARD', [])]:
        x = int((c - a) * fps * w)
        if 0 < x < n * w: im[:, x:x + 1] = 255
    for row, nm in enumerate('F 4-7 A D'.split()): cv2.putText(im, nm, (4, 232 + row * 28), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    press.save(out, im)
AIM = slice(7, 10)                                                                       # where burin.light keeps its aim
def _plan(R, h=300.): return np.array([0, 0, h, 0, 0, -1, 1, 0, 0, 0, 1, 0, h / (2 * R)], float)       # a camera straight above, long lens
def overhead(film, times, out, near=3.4, far=60):
    """Two plans, her and the country round her, over the real ribs and stones. Per time: the camera and what it sees, numbered; lamps; beams from their source; which way she faces. North is y, away from us."""
    import coven; tiles = []
    for R in (near, far):
        S = 700; im = np.full((S, S, 3), 16, np.uint8); px = lambda x, y: (int(S / 2 + np.clip(x, -9 * R, 9 * R) / R * S / 2), int(S / 2 - np.clip(y, -9 * R, 9 * R) / R * S / 2))
        for g in np.linspace(-R, R, 9): cv2.line(im, px(g, -R), px(g, R), (34, 36, 48), 1); cv2.line(im, px(-R, g), px(R, g), (34, 36, 48), 1)
        k0 = film.frame(times[0]); land = burin.trace(CV.scene, CV.phase, S, S, _plan(R), k0['P'], np.array([burin.light(0, (0, 0, 1), .5, -1)], float), 6000., .3, R / S / 300, CV.GROUND)[0]
        for m, tint in ((CV.MESA, (30, 32, 44)), (CV.STONE, (52, 56, 72)), (CV.RIB, (92, 98, 120))): im[land == m] = tint
        for n, t in enumerate(times):
            k = film.frame(t); c = k['cam']; P = k['P']; col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[n * 180 // len(times), 150, 235]]]), cv2.COLOR_HSV2RGB)[0, 0]); half = np.arctan(18 / c.mm); az = np.arctan2(c.f[0], c.f[1])
            for q in (-half, half): cv2.line(im, px(*c.eye[:2]), px(c.eye[0] + np.sin(az + q) * R * .8, c.eye[1] + np.cos(az + q) * R * .8), col, 1, cv2.LINE_AA)
            cv2.circle(im, px(*c.eye[:2]), 5, col, -1, cv2.LINE_AA); cv2.putText(im, str(n + 1), (px(*c.eye[:2])[0] + 8 + 12 * (n % 4), px(*c.eye[:2])[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
            hx, hy, yaw = (P[coven.IX[v]] for v in ('hx', 'hy', 'yaw')); cv2.arrowedLine(im, px(hx, hy), px(hx + np.sin(yaw) * R * .16, hy + np.cos(yaw) * R * .16), col, 2, cv2.LINE_AA)
            for q, (fx, fy) in enumerate(CV.FARS):                                             # the other lamps, once lit
                if P[CV.IX['far']] > q: cv2.circle(im, px(fx, fy), 4, tuple(int(v * 255) for v in burin.SRGB[15]), 1 if max(abs(fx), abs(fy)) > R else -1, cv2.LINE_AA)
            src = [(l[1:3], 15 if l[5] == 15 else 10) for l in k['lights'] if l[0] == 1 and l[4] > 0] + ([(k['shaft']['src'][:2], 10)] if k.get('shaft') else [])
            for l in k['lights']:                                                             # a spot is aimed: show where
                if l[0] == 1 and l[4] > 0 and np.hypot(*l[AIM][:2]) > .05: cv2.arrowedLine(im, px(*l[1:3]), px(l[1] + l[AIM][0] * R * .3, l[2] + l[AIM][1] * R * .3), tuple(int(v * 255) for v in burin.SRGB[int(max(l[5], 9))]), 1, cv2.LINE_AA)
            for (x, y), reg in src:
                pc = tuple(int(v * 255) for v in burin.SRGB[reg]); cv2.circle(im, px(x, y), 6, pc, -1, cv2.LINE_AA)
                if reg == 10: cv2.line(im, px(x, y), px(hx, hy), pc, 1, cv2.LINE_AA); cv2.putText(im, str(n + 1), (min(max(px(x, y)[0] + 8, 4), S - 20), min(max(px(x, y)[1], 14), S - 6)), cv2.FONT_HERSHEY_SIMPLEX, .5, pc, 1, cv2.LINE_AA)
        tiles.append(_label(im, f'{2 * R:g} m across'))
    press.save(out, np.hstack(tiles))

if __name__ == '__main__':
    film = importlib.import_module(sys.argv[1]); ts = [float(a) for a in sys.argv[2:]]; O = ROOT / 'out/board' / sys.argv[1]; O.mkdir(parents=True, exist_ok=True)
    for k in ('grey', 'three', 'final'): sheet(film.frame, ts, film.DUR, kind=k, out=O / f'board_{k}.png')
    c = clay(film.frame(ts[len(ts) // 2]))
    for k, v in c.items(): cv2.imwrite(str(O / f'pass_{k}.png'), v[..., ::-1] if v.ndim == 3 else v)
    i, im, far = snap(c['final']); print('snap moved', round(far, 2))
    w = ROOT / 'out' / sys.argv[1].replace('film_', '') / (sys.argv[1].replace('film_', '') + '.wav'); w = w if w.exists() else None; rough(film, O / 'rough.mp4', w); overhead(film, ts, O / 'overhead.png'); print(O)
