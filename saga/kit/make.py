"""Everything one does to a film, from one place. From the root of the repository:   uv run python saga/kit/make.py FILM WHAT ...
FILM is a folder, saga/next or just next. saga/kit/example is a whole small film to try it on.

  new                                begin a film: a working copy of the example with an empty page. It is private: this repository ignores the folder, and it has a history of its own

  for whoever builds a shot
(numbers go in this order, without a name: `strip A 8 640`)
  still A 3.5 [W: 960]               one frame, 3.5 s into shot A
  strip A [N: 8] [W: 480]            N frames spread over the shot. Under each: the same frame 160 pixels wide in three values, and how much of it is black. If you cannot say what happens from the small ones, nobody will see it
  run A 3.0 [N: 12] [W: 480]         N frames in a row from 3.0 s: how it moves
  block A|all [W: 640] [EVERY: 2]    the shot, moving. Drawn on every frame (EVERY 1) it is also measured for flashing; on every second frame flashing cannot be seen, so nothing is said about it
  time A [W: 1280]                   seconds a frame
  sound                              runs FILM/sound/score.py -> out/FILM/sound/mix.wav, which `join` puts under the picture. After every change of the score or the clock

  for whoever directs
  cut                                every piece: when, how long, what there is of it, and what the viewer knows at the end of it
  sheet A B ... | NAME [PER: 2]      blocks as sheets, a row a shot; or a whole cut, so many pictures a second
  final A|all [W: 1920] [JOBS: 2]    finished frames, only those the cut uses and six to spare at the ends of each piece. Goes on where it stopped, and says so if the code has changed since. --force: again, after a change. --all: the whole shot
  queue A B ... [--w 1920]   and   farm [JOBS: 2] [--once]         approved shots, and something that renders them at the lowest priority while others work. It ends when out/FILM/STOP exists; --once: when the list is done
  join NAME [--w 960] [--from A] [--to B] [--only "A B C"] [--blocks] [--mute] [--crf 20]      the film: of every piece the best there is (finished frames, else the block, else a grey card), with out/FILM/sound/mix.wav
  check NAME                         the joined film, measured on every frame: length, flashing, buzzing, loudness
  read NAME                          a stranger reads it: see read.py          room      the page it is watched and marked on: see room.py

Everything goes to out/FILM/: wip/ block/ final/ cuts/ sound/ reads/ screening/.

A shot is a function in FILM/<folder>/film.py named after it:   def A(t, W, H): return an (H, W, 3) uint8 RGB array.   t is seconds since the shot began, and the frame depends on t alone (frames are drawn in
any order by many processes). If a shot changes only on every second frame, say A.on = 2 and nobody draws the ones between. On the path are the film's folder, its common/, the shot's own folder, saga/ and saga/kit/:
import clock, ease, burin. NUMBA_NUM_THREADS is respected, by every process of a render too. A module that others import needs a name of its own (every folder has a film.py); never load a film.py under an invented name, it spoils numba's cache."""
import sys, os, re, time, json, shutil, subprocess, importlib, pathlib
KIT = pathlib.Path(__file__).resolve().parent; ROOT = KIT.parents[1]
def folder(name):
    for p in (pathlib.Path(name), ROOT / name, ROOT / 'saga' / name, KIT / name):
        if (p / 'clock.py').exists() or (p / 'common/clock.py').exists(): return p.resolve()
    raise SystemExit(f'no film in {name}: there is no clock.py there. A new one:  uv run python saga/kit/make.py saga/NAME new')
def enter(name):
    """makes `import clock` mean this film's -> the film's folder, its folder under out/"""
    f = folder(name); sys.path[:0] = [str(f), str(f / 'common'), str(KIT), str(ROOT / 'saga'), str(ROOT)]; return f, ROOT / 'out' / f.name
def fn(film, i):
    import clock
    if i not in clock.LEN: raise SystemExit(f'there is no shot {i}. There are: ' + ' '.join(clock.ID))
    d = film / clock.OWNER[i]; sys.path.insert(0, str(d)); m = importlib.import_module('film')
    if not hasattr(m, i): raise SystemExit(f'{d / "film.py"} has no function {i}')
    return getattr(m, i)
def nframes(i): import clock; return round(clock.LEN[i] * clock.FPS)
def used(i, on=1, spare=6):
    """the frames of a shot that the cut shows, and a few to spare at each end of each piece"""
    import clock; N = nframes(i); u = set()
    for _, a, b, _, _ in clock.uses(i): u |= set(range(max(0, round(a * clock.FPS) - spare), min(N, round(b * clock.FPS) + spare)))
    return sorted({j // on * on for j in u})
def save(p, im):
    import cv2; p.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(p.stem + f'.{os.getpid()}.tmp.png'); cv2.imwrite(str(q), im[..., ::-1]); os.replace(q, p); return p
def squint(im):
    """what is left of a frame at 160 x 90 in three values -> the picture, the share of it that is black"""
    import cv2, numpy as np; g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(float); lo = np.percentile(g, 2); hi = max(g.max(), lo + 12)
    return np.repeat(np.array([10, 110, 240], np.uint8)[np.digitize((g - lo) / (hi - lo), (.14, .5))][..., None], 3, 2), float((im.max(2) < 40).mean())
def sheet(ims, marks, cols, p, small=False):
    import cv2, numpy as np; h, w = ims[0].shape[:2]; o = []
    for im, m in zip(ims, marks):
        b = np.full((18, w, 3), 236, np.uint8); parts = [b, im]
        if small: s, k = squint(im); m += f'   {100 * k:.0f}% black'; c = np.full((98, w, 3), 236, np.uint8); c[4:94, 4:4 + min(160, w - 4)] = s[:, :w - 4]; parts.append(c)
        cv2.putText(b, m, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA); o.append(np.vstack(parts))
    while len(o) % cols: o.append(np.full_like(o[0], 236))
    return save(p, np.vstack([np.hstack(o[k:k + cols]) for k in range(0, len(o), cols)]))
def encoder(p, W, H, fps, extra=(), crf='20', preset='fast', order='rgb24'):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', order, '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', *extra, '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', preset, '-tune', 'animation', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(p)], stdin=subprocess.PIPE)

# ------------------------------------------------------------------ building a shot
def look(film, out, what, i, opt):
    import clock; f = fn(film, i); on = getattr(f, 'on', 1); N = nframes(i); size = lambda w: (w, w * 9 // 16); FPS = clock.FPS; num = lambda k, d: int(opt[k]) if len(opt) > k else d
    if what == 'still': j = min(round(float(opt[0]) * FPS), N - 1); t0 = time.time(); print(save(out / f'wip/{i}_{j:04d}.png', f(j / FPS, *size(num(1, 960)))), '%.1f s' % (time.time() - t0))
    if what == 'strip': n = num(0, 8); js = [round(k * (N - 1) / max(n - 1, 1)) // on * on for k in range(n)]; print(sheet([f(j / FPS, *size(num(1, 480))) for j in js], [f'{i}  {j / FPS:.2f} s  #{j}' for j in js], 4, out / f'wip/{i}_strip.png', True))
    if what == 'run': j0 = round(float(opt[0]) * FPS); js = [min(j0 + k, N - 1) for k in range(num(1, 12))]; print(sheet([f(j // on * on / FPS, *size(num(2, 480))) for j in js], [f'{i}  {j / FPS:.2f} s  #{j}' for j in js], 4, out / f'wip/{i}_run.png'))
    if what == 'time': w = num(0, 1280); f(0, *size(w)); t0 = time.time(); [f(q * clock.LEN[i], *size(w)) for q in (.1, .4, .6, .9)]; print(i, w, '%.2f s a frame' % ((time.time() - t0) / 4), 'threads', os.environ.get('NUMBA_NUM_THREADS', 'all'))
    if what == 'block':
        W, H = size(num(0, 640)); W -= W % 2; H -= H % 2; ev = max(num(1, 2), on); p = out / f'block/{i}.mp4'; p.parent.mkdir(parents=True, exist_ok=True); q = p.with_name(f'{i}.{os.getpid()}.tmp.mp4'); t0 = time.time(); x = encoder(q, W, H, FPS)
        for j in range(N):
            if j % ev == 0: im = f(j / FPS, W, H)[:H, :W].tobytes()
            x.stdin.write(im)
        x.stdin.close(); x.wait(); os.replace(q, p); p.with_suffix('.json').write_text(json.dumps(dict(every=ev, whole=ev == on, w=W))); print(p, '%.0f s' % (time.time() - t0), flush=True)
        if ev == on: import flash; flash.run(str(p))
        else: print(f'   not measured for flashing: every second frame hides it. When it is nearly right:  block {i} {W} 1')
def safe(jobs):
    """how many render processes may start. `farm --once 320` once meant 320 of them: 34 GB, and it took the desktop down with it (22 December 2026)"""
    if not 1 <= jobs <= 16: raise SystemExit(f'{jobs} processes at once? That number is JOBS, 1 to 16, not a width. (The width of a queued shot is set when it is queued: queue A --w 640)')
    try: free = next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable')) / 1048576
    except (OSError, StopIteration): return min(jobs, 4)
    fit = int((free - 4) // 2)                                                                       # 2 GB each, and 4 left for whoever is using the machine
    if fit < 1: raise SystemExit(f'only {free:.1f} GB of memory free: not starting a render')
    if fit < jobs: print(f'{fit} processes instead of {jobs}: {free:.0f} GB free', flush=True)
    return min(jobs, fit)
def stamp(film, i):
    """a number for the code of a shot: its folder and the film's common/"""
    import clock, hashlib; h = hashlib.sha256(); [h.update(p.read_bytes()) for q in (film / clock.OWNER[i], film / 'common') if q.is_dir() for p in sorted(q.glob('*.py'))]; return h.hexdigest()[:16]
def stale(film, q, i): m = q / 'made_from.txt'; return m.exists() and m.read_text() != stamp(film, i)
def final(film, out, i, w, jobs, th, flags):
    jobs = safe(jobs); th = min(th, int(os.environ.get('NUMBA_NUM_THREADS') or th))
    d = out / f'final/{w}/{i}'; d.mkdir(parents=True, exist_ok=True)
    if '--force' in flags or not any(d.glob('f_*.png')): (d / 'made_from.txt').write_text(stamp(film, i))
    elif stale(film, d, i): print(f'   {i}: the code in its folder has changed since these frames were made. If that was this shot, add --force', flush=True)
    env = {**os.environ, 'NUMBA_NUM_THREADS': str(th)}
    ps = [subprocess.Popen([sys.executable, __file__, str(film), 'part', i, str(w), str(k), str(jobs), *flags], env=env) for k in range(jobs)]; bad = sum(p.wait() != 0 for p in ps)
    print(i, 'done' if not bad else f'{bad} PARTS FAILED', len(list(d.glob('f_*.png'))), 'frames', flush=True); return not bad
def part(film, out, i, w, k, n, flags):
    import clock; f = fn(film, i); on = getattr(f, 'on', 1); fr = list(range(0, nframes(i), on)) if '--all' in flags else used(i, on)
    for j in fr[k::n]:
        p = out / f'final/{w}/{i}/f_{j:04d}.png'
        if '--force' in flags or not p.exists(): save(p, f(j / clock.FPS, w, w * 9 // 16))
def farm(film, out, once, jobs, th):
    L, D, stop = out / 'queue.txt', out / 'queue_done.txt', out / 'STOP'; os.nice(19)
    while not stop.exists():
        todo = [l for l in (L.read_text().splitlines() if L.exists() else []) if l and l not in (D.read_text().splitlines() if D.exists() else [])]
        if not todo:
            if once: break
            time.sleep(10); continue
        i, w, n = todo[0].split(); t0 = time.time(); ok = final(film, out, i, int(w), jobs, th, ['--force'] if n != '1' else [])
        with open(D, 'a') as f: f.write(todo[0] + '\n')
        print(('RENDERED' if ok else 'FAILED'), i, w, 'in %.0f min' % ((time.time() - t0) / 60), time.strftime('%H:%M'), flush=True)
    print('the farm has stopped')

# ------------------------------------------------------------------ the film
def frames_dir(out, i, a, b):
    """the widest finished frames that hold everything from frame a up to b of shot i, and whether they are on ones or twos"""
    for d in sorted((out / 'final').glob('*'), key=lambda p: -int(p.name) if p.name.isdigit() else 0):
        q = d / i; h = {int(p.stem[2:]) for p in q.glob('f_*.png') if p.stem[2:].isdigit()} if q.is_dir() else set()
        if not h: continue
        s = 2 if all(j % 2 == 0 for j in h) else 1
        if all(j // s * s in h for j in range(a, b)): return q, s
    return None, 1
def source(out, i, a, b, blocks=False):
    """what there is of frames a..b of shot i: a name, and pictures (None: the same again)"""
    import cv2, numpy as np
    if not blocks:
        q, s = frames_dir(out, i, a, b)
        if q: return 'final ' + q.parent.name, (cv2.imread(str(q / f'f_{j // s * s:04d}.png')) if j % s == 0 or j == a else None for j in range(a, b))
    p = out / f'block/{i}.mp4'
    if p.exists():
        def g():
            c = cv2.VideoCapture(str(p)); last = None
            for j in range(b):
                ok, x = c.read(); last = x if ok else last
                if j >= a: yield last
        m = p.with_suffix('.json'); return 'block' if not m.exists() or json.loads(m.read_text())['whole'] else 'block on twos', g()
    def card():
        x = np.full((270, 480, 3), 70, np.uint8); cv2.putText(x, i, (190, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (150, 150, 150), 2, cv2.LINE_AA)
        for j in range(a, b): yield x if j == a else None
    return 'MISSING', card()
def pieces(first=None, last=None):
    """rows of the cut from the first use of one shot to the last use of another, in frames: (shot, from, to, frame of the film, name). A piece can be named: A.2"""
    import clock; F = clock.FPS; R = [(i, round(a * F), round(b * F), round(x * F), n) for i, a, b, x, n in clock.SEGS]; hit = lambda q: [k for k, r in enumerate(R) if q in (r[0], r[4])]
    for q in (first, last):
        if q and not hit(q): raise SystemExit(f'the cut has no {q}')
    return R[hit(first)[0] if first else 0:(hit(last)[-1] if last else len(R) - 1) + 1]
def join(film, out, name, W=960, first=None, last=None, blocks=False, mute=False, crf='20', preset='fast', only=None):
    import clock, cv2; H = W * 9 // 16; H -= H % 2; R = pieces(first, last); F = clock.FPS
    if only: R = [x for x in R if x[0] in only or x[4] in only]; mute = True; lost = [i for i in only if i not in {x[0] for x in R} | {x[4] for x in R}]
    if only and lost: raise SystemExit(f'there is no shot {" ".join(lost)} in the cut')
    p = out / f'cuts/{name}.mp4'; p.parent.mkdir(parents=True, exist_ok=True); wav = out / 'sound/mix.wav'; T0 = R[0][3] / F; D = sum(q - p_ for _, p_, q, _, _ in R) / F; snd = wav.exists() and not mute
    x = encoder(p, W, H, F, ['-ss', str(T0), '-t', str(D), '-i', str(wav), '-c:a', 'aac', '-b:a', '192k'] if snd else [], crf, preset, 'bgr24'); n = 0; made = {}
    for i, f0, f1, _, nm in R:
        made[nm], g = source(out, i, f0, f1, blocks)
        if made[nm].startswith('final') and stale(film, out / 'final' / made[nm].split()[1] / i, i): print(f'   {nm}: finished frames that are older than the code. --blocks takes the block instead; final {i} {made[nm].split()[1]} --force draws them again')
        for im in g:
            if im is not None: keep = (im if im.shape[1] == W else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA if im.shape[1] > W else cv2.INTER_LINEAR)).tobytes()
            x.stdin.write(keep); n += 1
    x.stdin.close(); x.wait(); p.with_suffix('.json').write_text(json.dumps(dict(frames=n, made=made, of=[R[0][4], R[-1][4]]))); miss = [k for k, v in made.items() if v == 'MISSING']
    print(p, f'{n} frames, {n / F:.2f} s, {p.stat().st_size / 1e6:.1f} MB,', 'with sound,' if snd else 'mute,', 'missing: ' + ' '.join(miss) if miss else 'nothing missing', flush=True); return p
def loudness(f):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(f), '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr; g = lambda k: re.findall(k + r':\s+(-?[\d.]+|-inf)', r); i, p = g('I'), g('Peak'); return (i[-1], p[-1]) if i and p else (None, None)
def check(film, out, name):
    """measured, not looked at: what is wrong here cannot be seen in a still"""
    import clock, cv2, flash, buzz; p = out / f'cuts/{name}.mp4'; m = json.loads(p.with_suffix('.json').read_text()); c = cv2.VideoCapture(str(p)); n = int(c.get(7)); R = pieces(m['of'][0], m['of'][1]); want = sum(b - a for _, a, b, _, _ in R); W = int(c.get(3))
    print(f'{n} frames at {W} wide;', 'as the clock says' if n == want else f'THE CLOCK SAYS {want}'); rough = [k for k, v in m['made'].items() if 'twos' in v or v == 'MISSING']
    if rough: print('  not finished, so what follows is TOO KIND: every second frame hides flashing.', 'Pieces: ' + ' '.join(rough))
    flash.run(str(p)); o = buzz.buzz(buzz.frames(str(p))); print('buzz: nothing' if not o else f'buzz: {len(o)} places to look at (a flag, not a verdict)')
    for s, t, x, y in o[:6]: print(f'   {s:4.1f}% of the picture at {t:6.2f} s ({clock.shot_at(t + R[0][3] / clock.FPS)[0]}), worst at ({x}, {y}), counted as if the picture were 1920 wide     buzz.py {p} --slice {x},{y},{max(t - 1, 0):.1f},{t + 1:.1f} out.png')
    i, k = loudness(p); print('no sound' if i is None else f'sound {i} LUFS, true peak {k} dBTP (the films so far: -18.5, below -1). Measured, not heard')
def pages(out, name, per):
    """a whole cut as sheets of forty"""
    import cv2; c = cv2.VideoCapture(str(out / f'cuts/{name}.mp4')); F = round(c.get(5)); ims, marks, k, j = [], [], 0, 0
    def put():
        nonlocal ims, marks, k
        if ims: k += 1; print(sheet(ims, marks, 5, out / f'wip/{name}_{k:02d}.png')); ims, marks = [], []
    while True:
        ok, x = c.read()
        if not ok: break
        if j % max(1, round(F / per)) == 0: ims.append(cv2.resize(x, (384, 216), interpolation=cv2.INTER_AREA)[..., ::-1]); marks.append(f'{j / F:.2f} s')
        j += 1
        if len(ims) == 40: put()
    put()
def blocks(out, ids, n=8, w=480):
    import cv2; ims, marks = [], []
    for i in ids:
        p = out / f'block/{i}.mp4'
        if not p.exists(): print(i, 'has no block'); continue
        c = cv2.VideoCapture(str(p)); N = int(c.get(7)); F = c.get(5)
        for k in range(n):
            j = round(k * (N - 1) / (n - 1)); c.set(1, j); ok, x = c.read()
            if ok: ims.append(cv2.resize(x, (w, w * 9 // 16), interpolation=cv2.INTER_AREA)[..., ::-1]); marks.append(f'{i}  {j / F:.2f} s')
    if ims: print(sheet(ims, marks, 4, out / 'wip/blocks.png', True))

# ------------------------------------------------------------------ a new film
def new(name):
    d = pathlib.Path(name) if '/' in name else ROOT / 'saga' / name; d = d if d.is_absolute() else ROOT / d
    if d.exists(): raise SystemExit(f'{d} is there already')
    shutil.copytree(KIT / 'example', d, ignore=shutil.ignore_patterns('__pycache__', '*.md')); [shutil.copy(f, d / f.name) for f in sorted((KIT / 'blank').glob('*.md'))]; git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    x = git('rev-parse', '--git-path', 'info/exclude'); x = pathlib.Path(x) if pathlib.Path(x).is_absolute() else ROOT / x; line = f'/{d.relative_to(ROOT)}/'; x.parent.mkdir(parents=True, exist_ok=True); old = x.read_text() if x.exists() else ''
    if line not in old: x.write_text(old.rstrip('\n') + f'\n# private: a film in progress, with a history of its own\n{line}\n')
    subprocess.run(['git', 'init', '-q', str(d)], check=True); (d / '.gitignore').write_text('__pycache__/\ncache/\n')
    if git('check-ignore', str(d / 'PAGE.md')) == '': raise SystemExit(f'STOP: this repository does not ignore {d}. Put {line} into {x} before you write anything there')
    print(f'{d}\nprivate: git ignores it here, and it has a history of its own (git -C {d.relative_to(ROOT)} ...).\nIt is the example under another name, so everything runs at once:  uv run python saga/kit/make.py {d.name} block all 480 2\nBegin with WORDS.md (what Ellie said, as she said it), then PAGE.md, then clock.py. Commit in there as you go. screening.py, sound/score.py and picture/film.py are still the example\'s: every one of them has to be written again.')

def main():
    raw = sys.argv[1:]
    if len(raw) < 2 or raw[0] in ('-h', '--help'): print(__doc__); return
    name, what, raw = raw[0], raw[1], raw[2:]
    if what == 'new': new(name); return
    take = {'--w', '--from', '--to', '--crf', '--preset', '--ask', '--fps', '--n', '--only'}; opt, flags, kw, k = [], [], {}, 0
    while k < len(raw):
        if raw[k] in take: kw[raw[k][2:]] = raw[k + 1]; k += 2; continue
        if '=' in raw[k]: raise SystemExit(f'{raw[k]}: numbers go in the order that --help gives, without a name')
        (flags if raw[k].startswith('--') else opt).append(raw[k]); k += 1
    film, out = enter(name); import clock; cores = os.cpu_count() or 8; each = lambda q: clock.ID if q == ['all'] else q
    if what in ('still', 'strip', 'run', 'time', 'block', 'final', 'part', 'queue', 'join', 'check', 'read') and not opt: raise SystemExit(f'{what} what?')
    if what in ('still', 'strip', 'run', 'time') or (what == 'block' and opt[0] != 'all'): look(film, out, what, opt[0], opt[1:])
    elif what == 'block': [subprocess.run([sys.executable, __file__, str(film), 'block', i, *opt[1:]]) for i in clock.ID]
    elif what == 'final':
        w = int(opt[1]) if len(opt) > 1 else 1920; jobs = int(opt[2]) if len(opt) > 2 else 2; bad = [i for i in each(opt[:1]) if not final(film, out, i, w, jobs, max(1, cores // jobs), flags)]
        if bad: raise SystemExit('failed: ' + ' '.join(bad))
    elif what == 'part': part(film, out, opt[0], *map(int, opt[1:4]), flags)
    elif what == 'queue':
        out.mkdir(parents=True, exist_ok=True); L = out / 'queue.txt'; w = kw.get('w', '1920'); old = L.read_text().splitlines() if L.exists() else []
        for i in each(opt): fn(film, i) if i not in clock.LEN else None; old.append(f'{i} {w} {1 + sum(l.startswith(f"{i} {w} ") for l in old)}'); print('queued', old[-1])
        L.write_text('\n'.join(old) + '\n')
    elif what == 'farm': n = safe(int(opt[0]) if opt else 2); farm(film, out, '--once' in flags, n, max(1, cores // n))
    elif what == 'sound': raise SystemExit(subprocess.run([sys.executable, str(film / 'sound/score.py')]).returncode)
    elif what == 'cut':
        for i, a, b, x, n in pieces(): print(f'{x / clock.FPS:7.2f}  {n:5s} {(b - a) / clock.FPS:5.2f} s  {source(out, i, a, b)[0]:14s} {clock.KNOWS[i] if n == i or n.endswith(".1") else ""}')
        lost = [n for n, (i, t) in clock.CUES.items() if not any(a - 1e-6 <= t < b for _, a, b, _, _ in clock.uses(i))]; print(f'{clock.TOTAL:7.2f}  the end: {round(clock.TOTAL * clock.FPS)} frames, {len(clock.SEGS)} pieces' + (f'\n         cues that nobody sees, because the cut does not use that second: {" ".join(lost)}' if lost else '') + (''.join(f'\n         {i} is never used' for i in clock.ID if not clock.uses(i))))
    elif what == 'sheet': pages(out, opt[0], float(opt[1]) if len(opt) > 1 else 2) if (out / f'cuts/{opt[0] if opt else ""}.mp4').exists() else blocks(out, each(opt), int(kw.get('n', 8)), int(kw.get('w', 480)))
    elif what == 'join': join(film, out, opt[0], int(kw.get('w', 960)), kw.get('from'), kw.get('to'), '--blocks' in flags, '--mute' in flags, kw.get('crf', '20'), kw.get('preset', 'fast'), kw['only'].replace(',', ' ').split() if 'only' in kw else None)
    elif what == 'check': check(film, out, opt[0])
    elif what == 'read': import read; read.main(film, out, opt[0], int(kw.get('fps', 4)), kw.get('ask'), '--pack' in flags)
    elif what == 'room': import room; room.main(film, out, int(kw.get('w', 1920)), kw.get('crf', '22'), kw.get('preset', 'slow'), '--page' in flags)
    else: raise SystemExit(f'what is {what}?  make.py --help')
if __name__ == '__main__': main()
