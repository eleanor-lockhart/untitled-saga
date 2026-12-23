"""Nobody who makes this can hear it, so it is measured.   out/dock/slot uv run python saga/dock/sound/check.py [next] [short] [only] [close D7,D12 K1,K5 ..]
-> the numbers, CUES.md, and in out/dock/sound: sheet_1.png .., arc.png. short: only the numbers. close: some shots near, one picture for each group (only: nothing else)
A cue is heard if what was put down for it stands 3 dB or more above everything else that sounds just then, in its best band between 150 Hz and 6 kHz (what a small speaker gives), in MONO, and if the mix rises there by 3 dB
against the quarter second before. Sounds that swell are asked over 1.2 s, the others over .3 s. A cue which is there to make something stop is asked how far the mix falls."""
import sys, pathlib, pickle
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import importlib
S = importlib.import_module('score_next' if 'next' in sys.argv else 'score')                                             # next: the version that is being worked on, before it replaces the good one
from dock_inst import *
OUT = S.OUT; Q = S.Q; EDGE = np.geomspace(150, 6000, 19)
STAYS = ('gaps_meet', 'grows')                                                                                       # these are heard because something that sounds already changes
FALLS = ('rays_gone', 'stopped', 'dawn_drowned', 'gaps_seen', 'breath_held', 'eyes_covered', 'closed_in', 'wiped', 'tick_gone')                                       # these are heard by what is no longer there
def dbv(x): return 20 * np.log10(np.sqrt((np.asarray(x, float) ** 2).mean()) + 1e-9)
def band(x, a=None, b=None, k=4):
    s = signal.butter(k, [a, b] if a and b else (a or b), 'band' if a and b else 'high' if a else 'low', fs=SR, output='sos'); return S.by_parts(x.copy(), s)
def cum(x): s = K._kw if False else None; e = kw(x); return np.r_[0, np.cumsum(e)]
def kw(x):
    z = np.zeros((2, 2, 2)); o = np.empty(len(x)); L = 10 * SR
    for i in range(0, len(x), L): y, z = signal.sosfilt(S._KW, x[i:i + L].astype(float), axis=0, zi=z); o[i:i + L] = (y ** 2).sum(1)
    return o
def bands(x, sharp=False):
    """sharp: the window is open at once, or it would fade in over just what one wants to hear"""
    x = x.mean(1) if x.ndim == 2 else x; w = np.hanning(len(x)) if not sharp else np.clip(np.arange(len(x)) / 96., 0, 1) * np.cos(np.linspace(0, np.pi / 2, len(x))); n = max(16384, len(x)); P = np.abs(np.fft.rfft(x * w, n)) ** 2 / (w ** 2).sum(); f = np.fft.rfftfreq(n, 1 / SR); return 10 * np.log10(np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(EDGE, EDGE[1:])]) + 1e-10)
def tone(y, a, b, m, half=1.2):
    """the strongest partial within half a tone and a bit of note m between a and b: (cents away, dB over what lies beside it)"""
    x = y[int(a * SR):int(b * SR)].mean(1); w = np.hanning(len(x)); n = 1 << 19; P = np.abs(np.fft.rfft(x * w, n)); f = np.fft.rfftfreq(n, 1 / SR); lo, hi = hz(m - half), hz(m + half); i = np.flatnonzero((f >= lo) & (f <= hi)); j = i[np.argmax(P[i])]; far = ((f > hz(m - 5)) & (f < hz(m - 1.6))) | ((f > hz(m + 1.6)) & (f < hz(m + 5))); return 1200 * np.log2(f[j] / hz(m)), 20 * np.log10(P[j] / (np.sqrt((P[far] ** 2).mean()) + 1e-12))
def main():
    y, sr = K.sd.read_wav(OUT / 'mix.wav'); y = y.astype(np.float32); M = pickle.load(open(OUT / 'marks.pkl', 'rb')); n = len(y); cs = cum(y); cm = cum(np.repeat(y.mean(1)[:, None], 2, 1)); hi = band(y, 6000); mid = band(y, 2000, 5000, 2); lo = band(y, 28, 120, 2); sk = cum(band(y, 220, None, 2))
    def lk(a, b, c=cs): i, j = max(0, int(a * SR)), min(n, int(b * SR)); return -.691 + 10 * np.log10(max((c[j] - c[i]) / max(1, j - i), 1e-12))
    print('%d samples, film %d (%s); %.1f LUFS; true peak %.2f dBTP; in mono %.1f LUFS, small speaker %.1f' % (n, round(C.TOTAL * SR), 'the same' if n == round(C.TOTAL * SR) else 'NOT THE SAME', S.integrated(S.energy(y)), 20 * np.log10(S.peaks(y).max()), S.integrated(S.energy(np.repeat(y.mean(1)[:, None], 2, 1))), S.integrated(S.energy(band(y, 220, None, 2)))))
    print('\nshot    LUFS    top    low | small spk | mono less by | 28-120 Hz | 2-5 kHz, over 6 kHz, dB under the rest')
    for i, a, b, x, name in C.SEGS:
        z = x + b - a; v = [lk(t, t + .4) for t in np.arange(x, max(x + .01, z - .4), .1)]; s = slice(int(x * SR), int(z * SR)); print('%-5s %6.1f %6.1f %6.1f | %6.1f | %5.1f | %6.1f | %6.1f %6.1f' % (name, lk(x, z), max(v), min(v), lk(x, z, sk), lk(x, z) - lk(x, z, cm), dbv(lo[s]), dbv(mid[s]) - dbv(y[s]), dbv(hi[s]) - dbv(y[s])))
    # the cues
    rows = []; bad = []; what = {}; swell = {}
    for T, stem, c, w, g, sharp in M['log']:
        if c: what[c] = (what[c] + '; ' + w if c in what else w); swell[c] = swell.get(c, True) and not sharp
    for c, (i, _) in C.CUES.items():
        if i not in S.HAVE: continue
        T = Q(c); p = int(T * SR); lev = lk(T, T + .4)
        if c in FALLS: d = lk(T + .1, T + .5) - lk(T - .5, T - .05); q = bands(y[p + N(.1):p + N(.6)]) - bands(y[max(0, p - N(.55)):p - N(.05)]); rows.append((T, c, what.get(c, 'NOTHING'), None, None, lev, 'falls %.0f dB, at most %.0f' % (-d, -q.min()))); bad += ['%s (falls only %.1f)' % (c, -q.min())] if q.min() > -3 else []; continue
        if c not in M['marks']: rows.append((T, c, what.get(c, 'NOTHING'), None, None, lev, '')); continue
        best = None
        for dur in ((1.2,) if swell.get(c) else (.3, .07)):
            d = min(int(dur * SR), n - p); own = np.zeros((d, 2), np.float32); sh = not swell.get(c)
            for a, x in M['marks'][c]:
                u, v = max(a, p - 48), min(a + len(x), p - 48 + d)
                if v > u: own[u - p + 48:v - p + 48] += x[u - a:v - a]
            mix = y[max(0, p - 48):p - 48 + d]; own = own[:len(mix)]; e = bands(own, sh); r = bands(mix - own, sh); j = int(np.argmax(np.where(e > e.max() - 25, e - r, -99))); pre = y[max(0, p - N(.27)):max(1, p - N(.02))]; up = float(np.max(np.where(e > e.max() - 15, bands(mix, sh) - bands(pre), -99))) if len(pre) > 999 else 99.
            if best is None or min(e[j] - r[j], up) > min(best[0], best[1]): best = (e[j] - r[j], up, (EDGE[j] * EDGE[j + 1]) ** .5)
        rows.append((T, c, what.get(c, ''), best[0], best[1], lev, '%d Hz' % best[2])); bad += ['%s (%.1f over, %.1f up)' % (c, *best[:2])] if best[0] < 3 or (best[1] < 3 and c not in STAYS) else []
    print('\n%d cues. Not heard well enough: %s' % (len(rows), '; '.join(bad) or 'none')); print('nothing put down for:', [r[1] for r in rows if r[2] == 'NOTHING'] or 'none')
    # the hello
    print('\nthe hello: cents off, and dB over what lies beside it')
    for nm, cue, sc, tr, k in (('K1', 'hello_hook', 1., 0, 3), ('Y4', 'hello_worker', 1., 12, 3), ('R10', 'hello_end', 1., 0, 2), ('D11', 'hello_ship', 1., 0, 3), ('D12', 'answers', 1., -24, 3)):
        if nm in S.HAVE: print('  %-4s' % nm, '   '.join('%.2f-%.2f s: %+3.0f c, %3.0f dB, %5.1f LUFS' % (a * sc, b * sc, *tone(y, Q(cue) + a * sc + .01, Q(cue) + b * sc, m + tr), lk(Q(cue) + a * sc, Q(cue) + b * sc)) for (a, b), m in list(zip(C.GREET, HELLO))[:k]), '| before it %.1f LUFS' % lk(Q(cue) - .5, Q(cue)))
    print('\nsilences, the loudest 20 ms, dB RMS:'); w = N(.02)
    for a, b, o, i, nm in S.quiet() + getattr(S, 'holes', list)(): s = y[int((a + o + .002) * SR):int((b - i - .002) * SR)]; print('  %-34s %-4s %.2f s: %.0f   (the .4 s before: %.0f LUFS; after: %.0f)' % (nm, C.shot_at(a)[0], b - a, max(dbv(s[k:k + w]) for k in range(0, max(1, len(s) - w), w)), lk(a - .4, a), lk(b, b + .4)))
    print('\nthe blows: the .6 s before; the loudest .4 s; a second later; and the first two on a small speaker (over 220 Hz), LUFS')
    for q, w_ in (('shot1', .3), ('runs_again', .5), ('break', .3), ('all_turn', .3), ('tug_bursts', .5), ('blast', .5), ('fire_comes', .3), ('jolt', .3), ('answers', .6)):
        if C.CUES[q][0] in S.HAVE: T = Q(q); top = lambda c_: max(lk(T + u, T + u + .4, c_) for u in np.arange(0, w_, .02)); print('  %-10s %-4s %6.1f %6.1f %6.1f | %6.1f %6.1f' % (q, C.CUES[q][0], lk(T - .62, T - .02), top(cs), lk(T + 1.1, T + 1.5), lk(T - .62, T - .02, sk), top(sk)))
    # does it stop? The hum in every shot of the dock, and after
    f0 = hz(38); dockband = band(y, 62, 84, 2); dn = [i for i in ('K1', 'K2', 'K3', 'K4', 'Y1', 'K5', 'Y4', 'R1', 'R2', 'K6', 'Y9', 'R3', 'R11', 'R4', 'R12', 'Y7', 'R13', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'K7', 'D12', 'D13', 'END') if i in S.HAVE]; print('\nthe note of the dock and what sits on it (62-84 Hz), dB RMS, the quietest half second of each shot:', ', '.join('%s %.0f' % (i, min(dbv(dockband[int(t * SR):int((t + .5) * SR)]) for t in np.arange(S.on(i), max(S.on(i) + .01, (Q('blast') if i == 'Y7' else S.off(i)) - .5), .25))) for i in dn))
    v = [(lk(t, t + .4), t) for t in np.arange(0, C.TOTAL - .4, .1)]; o = []
    for l, t in sorted(v)[::-1]:
        if all(abs(t - u) > 2.5 for _, u in o): o.append((l, t))
        if len(o) == 14: break
    print('\nthe loudest moments:', ', '.join('%s %.1f: %.1f' % (*C.shot_at(t), l) for l, t in o)); h6 = [(dbv(hi[int(t * SR):int((t + .1) * SR)]), t) for t in np.arange(0, C.TOTAL - .1, .1)]; print('loudest 100 ms over 6 kHz:', ', '.join('%.0f dB at %s %.1f' % (v, *C.shot_at(t)) for v, t in sorted(h6)[::-1][:6]))
    # clicks: an edge over 9 kHz that nothing explains
    from scipy.ndimage import median_filter
    d = np.abs(band(y, 9000)).max(1); w = N(.001); e = d[:len(d) // w * w].reshape(-1, w).max(1); m = median_filter(e, 61); z = np.where((e > .004) & (e > 14 * (m + 2e-4)), e, 0); ks = sorted((k for k in np.flatnonzero(z) if z[k] == z[max(0, k - 40):k + 41].max()), key=lambda k: -z[k]); ev = np.array(M['all']); un = [k for k in ks if np.abs(ev - k / 1000.).min() > .06]; print('\nedges over 9 kHz that come out of nothing: %d; without a sound that begins within 60 ms: %d' % (len(ks), len(un)), ' '.join('%s %.3f (%.4f)' % (*C.shot_at(k / 1000.), z[k]) for k in un[:20]))
    st_ = [(float(np.abs(np.diff(y[int(x * SR) - 3:int(x * SR) + 4], axis=0)).max()), nm) for i, a, b, x, nm in C.SEGS if x > .1]; print('the largest step from one sample to the next on a cut:', ', '.join('%.3f %s' % q for q in sorted(st_)[::-1][:5]))
    if 'short' in sys.argv: return
    o = ['# What one hears, and when', '', 'Written by `check.py` from `out/dock/sound/mix.wav` (%.1f s, %.1f LUFS). Level: LUFS of the .4 s from the cue. Over: how far the cue\'s own sound stands above everything else, in mono, in its best band. Up: how much the mix rises there against the moment before.' % (n / SR, S.integrated(S.energy(y))), '', '| film | shot | cue | what one hears | level | over | up |', '|---|---|---|---|---|---|---|']
    for T, c, w, ov, up, L, f in sorted(rows): i, t = C.shot_at(T); o.append('| %d:%05.2f | %s %.1f | `%s` | %s | %.0f | %s | %s |' % (T // 60, T % 60, i, t, c, w, L, '%.0f (%s)' % (ov, f) if ov is not None else f, '%.0f' % up if up is not None and up < 99 else ''))
    o += ['', '## What sounds without a cue of its own', '', '| film | shot | what one hears |', '|---|---|---|'] + ['| %d:%05.2f | %s %.1f | %s |' % (T // 60, T % 60, *C.shot_at(min(C.TOTAL - .01, max(0, T))), w) for T, s, c, w, *_ in sorted(M['log'], key=lambda l: l[0]) if not c]; (HERE / 'CUES.md').write_text('\n'.join(o) + '\n')
    sheet(y); arc(y)
def sheet(y, pages=3, rows_=3, W=2000, H=300):
    import cv2; part = C.TOTAL / (pages * rows_); f, t, Z = signal.stft(y.mean(1).astype(np.float32), SR, nperseg=4096, noverlap=2048); P = 20 * np.log10(np.abs(Z) + 1e-7).astype(np.float32); del Z; rows = np.geomspace(12000, 28, H)
    for pg in range(pages):
        imgs = []
        for q in range(pg * rows_, (pg + 1) * rows_):
            s = (t >= q * part) & (t < (q + 1) * part); im = np.stack([np.interp(rows, f, c) for c in P[:, s].T], 1); im = cv2.applyColorMap((np.clip((cv2.resize(im.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) + 95) / 75, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
            for fr in (60, 250, 1000, 4000): cv2.putText(im, str(fr), (2, int(np.argmin(np.abs(rows - fr)))), 0, .35, (200, 200, 200), 1)
            for i, a, b, x, nm in C.SEGS:
                if q * part <= x < (q + 1) * part: xx = int((x - q * part) / part * W); cv2.line(im, (xx, 0), (xx, H), (120, 120, 60), 1); cv2.putText(im, nm, (xx + 2, 11), 0, .40, (255, 255, 255), 1)
            for c, (i, _) in C.CUES.items():
                if i in S.HAVE and q * part <= Q(c) < (q + 1) * part: xx = int((Q(c) - q * part) / part * W); cv2.line(im, (xx, H - 12), (xx, H), (0, 255, 200), 1)
            e = np.abs(y[int(q * part * SR):int((q + 1) * part * SR)]).max(1); e = e[:len(e) // W * W].reshape(W, -1).max(1); wf = np.zeros((60, W, 3), np.uint8)
            for k, v in enumerate(e): cv2.line(wf, (k, 30 - int(29 * v)), (k, 30 + int(29 * v)), (200, 220, 160), 1)
            imgs += [im, wf]
        cv2.imwrite(str(OUT / ('sheet_%d.png' % (pg + 1))), np.vstack(imgs))
def arc(y, W=2400, H=420):
    """how loud the film is, from its beginning to its end: .4 s at a time (thin), 3 s at a time (thick)"""
    import cv2; cs = cum(y); n = len(y); im = np.zeros((H, W, 3), np.uint8); lk = lambda a, b: -.691 + 10 * np.log10(max((cs[min(n, int(b * SR))] - cs[max(0, int(a * SR))]) / max(1, int((b - a) * SR)), 1e-12)); X = lambda t: int(t / C.TOTAL * W); Y = lambda l: int(np.clip((-4 - l) / 46, 0, 1) * (H - 30)) + 20
    for l in range(-40, 0, 8): cv2.line(im, (0, Y(l)), (W, Y(l)), (60, 60, 60), 1); cv2.putText(im, str(l), (2, Y(l) - 2), 0, .4, (150, 150, 150), 1)
    for i, a, b, x, nm in C.SEGS: cv2.line(im, (X(x), 14), (X(x), H), (70, 70, 40), 1); cv2.putText(im, nm, (X(x) + 1, 11 if len(nm) < 4 else 22), 0, .33, (255, 255, 255), 1)
    for d, c, w in ((.4, (120, 200, 230), 1), (3., (90, 90, 255), 2)): g = np.arange(0, C.TOTAL - d, .1); cv2.polylines(im, [np.int32([(X(t + d / 2), Y(lk(t, t + d))) for t in g])], False, c, w, cv2.LINE_AA)
    cv2.imwrite(str(OUT / 'arc.png'), im)
def close(y, ids, W=1500, H=230):
    """single shots, near: every cue with its name"""
    import cv2; imgs = []
    for nm in ids:
        i, a, b, x, _ = next(q for q in C.SEGS if q[4] == nm or q[0] == nm); s0, s1 = max(0, x - .3), min(C.TOTAL, x + b - a + .3); seg = y[int(s0 * SR):int(s1 * SR)]; f, t, Z = signal.stft(seg.mean(1).astype(np.float32), SR, nperseg=2048, noverlap=2048 - 256); P = 20 * np.log10(np.abs(Z) + 1e-7); rows = np.geomspace(9000, 40, H)
        im = np.stack([np.interp(rows, f, c) for c in P.T], 1); im = cv2.applyColorMap((np.clip((cv2.resize(im.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) + 95) / 75, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA); X = lambda v: int((v - s0) / (s1 - s0) * W)
        for fr in (73, 147, 294, 587, 1175, 2350, 4700): cv2.putText(im, str(fr), (2, int(np.argmin(np.abs(rows - fr)))), 0, .33, (200, 200, 200), 1)
        for u in (x, x + b - a): cv2.line(im, (X(u), 0), (X(u), H), (160, 160, 90), 1)
        cv2.putText(im, nm, (X(x) + 3, 12), 0, .5, (255, 255, 255), 1)
        for k, (c, (q, _)) in enumerate(C.CUES.items()):
            if q == i and s0 <= Q(c) <= s1: cv2.line(im, (X(Q(c)), 16), (X(Q(c)), H), (0, 200, 160), 1); cv2.putText(im, c, (X(Q(c)) + 2, 26 + 11 * (k % 3)), 0, .36, (0, 255, 200), 1)
        e = np.abs(seg).max(1); e = np.interp(np.linspace(0, len(e) - 1, W + 1), np.arange(len(e)), e); k = len(seg) // W; e = np.abs(seg[:k * W]).max(1).reshape(W, -1).max(1); wf = np.zeros((50, W, 3), np.uint8)
        for k, v in enumerate(e): cv2.line(wf, (k, 25 - int(24 * v)), (k, 25 + int(24 * v)), (200, 220, 160), 1)
        imgs += [im, wf]
    cv2.imwrite(str(OUT / ('close_%s.png' % ids[0])), np.vstack(imgs))
if __name__ == '__main__':
    k = sys.argv.index('close') if 'close' in sys.argv else len(sys.argv)
    if 'only' not in sys.argv: main()
    for g in sys.argv[k + 1:]: close(K.sd.read_wav(OUT / 'mix.wav')[0].astype(np.float32), g.split(','))
