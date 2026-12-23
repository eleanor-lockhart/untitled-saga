"""Nobody who makes this can hear it, so it is measured.   uv run python saga/alison/sound/check.py   -> the numbers, CUES.md, out/alison/sound/sheet_*.png
A cue is heard if the sound laid down for it stands above everything else that sounds at that moment by 3 dB or more in its best band between 150 Hz and 6 kHz (what a small speaker gives), AND the mix rises there
against the quarter second before. Soft cues (they fade in) are asked over 1.2 s, the others over 0.3 s. Cues with nothing under them in the table are silences."""
import sys, pathlib, pickle
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent), str(HERE)]
import clock as C
from alison_inst import *
import score as S
OUT = S.OUT; Q = C.cue_T; EDGE = np.geomspace(150, 6000, 19)
def dbv(x): return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
def bands(x):
    x = x.mean(1) if x.ndim == 2 else x; w = np.hanning(len(x)); P = np.abs(np.fft.rfft(x * w, max(16384, len(x)))) ** 2 / (w ** 2).sum() / 1; f = np.fft.rfftfreq(max(16384, len(x)), 1 / SR); return 10 * np.log10(np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(EDGE, EDGE[1:])]) + 1e-10)
def main():
    y, sr = K.sd.read_wav(OUT / 'mix.wav'); M = pickle.load(open(OUT / 'marks.pkl', 'rb')); n = len(y); kw = K._kw(y); cs = np.r_[0, np.cumsum((kw ** 2).sum(1))]
    lk = lambda a, b: -.691 + 10 * np.log10(max((cs[min(n, int(b * SR))] - cs[max(0, int(a * SR))]) / max(1, min(n, int(b * SR)) - max(0, int(a * SR))), 1e-12))
    hi = filt(y, 6000, None, 4); lo = filt(y, 28, 120, 3); small = filt(y, 220, None, 3); sk = np.r_[0, np.cumsum((K._kw(small) ** 2).sum(1))]
    print('%d samples, film %d; %d Hz; %.1f LUFS; true peak %.2f dBTP' % (n, round(C.TOTAL * SR), sr, K.sd.loudness(y), K.sd.true_peak(y))); print('\nshot   LUFS   top   low | small speaker | 28-120 Hz | over 6 kHz, dB under the rest')
    for i, a, b, x, name in C.SEGS:
        z = x + b - a; g = np.arange(x, max(x + .01, z - .4), .1); v = [lk(t, t + .4) for t in g]; s = slice(int(x * SR), int(z * SR)); sl = -.691 + 10 * np.log10(max((sk[s.stop] - sk[s.start]) / (s.stop - s.start), 1e-12)); print('%-4s %6.1f %6.1f %6.1f | %6.1f | %6.1f | %6.1f' % (name, lk(x, z), max(v), min(v), sl, dbv(lo[s]), dbv(hi[s]) - dbv(y[s])))
    rows = []; bad = []; what = {}; soft_ = {}
    for T, stem, c, w, g, sharp in M['log']:
        if c: what[c] = (what[c] + '; ' + w if c in what else w); soft_[c] = soft_.get(c, True) and not sharp
    for c in C.CUES:
        if C.CUES[c][0] not in S.CUTS: continue
        T = Q(c); i = int(T * SR)
        if c not in M['marks']: rows.append((T, c, 'silence' if c == 'hair_falls' else 'NOTHING', None, None, lk(T, T + .4), '')); continue
        d = int((1.2 if soft_.get(c) else .3) * SR); d = min(d, n - i); own = np.zeros((d, 2))
        for a, x in M['marks'][c]: p = max(a, i); q = min(a + len(x), i + d); own[p - i:q - i] += x[p - a:q - a] if q > p else 0
        mix = y[i:i + d]; e = bands(own); r = bands(mix - own); j = int(np.argmax(np.where(e > e.max() - 25, e - r, -99))); pre = y[max(0, i - int(.27 * SR)):max(1, i - int(.02 * SR))]; up = float(np.max(np.where(e > e.max() - 15, bands(mix) - bands(pre), -99))) if len(pre) > 999 else 99
        rows.append((T, c, what.get(c, ''), e[j] - r[j], up, lk(T, T + .4), '%d' % (EDGE[j] * EDGE[j + 1]) ** .5)); 
        if e[j] - r[j] < 3 or up < 3: bad.append('%s (%.1f over, %.1f up)' % (c, e[j] - r[j], up))
    if 'F13' in S.CUTS: rows = [(t, c, 'NOTHING: everything stops for %.2f s; then `boom`, weight' % S.WEIGHT if c == 'hair_falls' else w, *r) for t, c, w, *r in rows]
    stops = dict(at_lips='a breath in is stopped here: from now on nothing, till it is lowered'); rows = [(t, c, stops.get(c, w), *q) for t, c, w, *q in rows]; bad = [b for b in bad if b.split()[0] not in stops]
    print('\nnot heard well enough:', '; '.join(bad) or 'none'); print('no sound:', [r[1] for r in rows if r[2] == 'NOTHING'])
    print('\nsilences, loudest 20 ms, dB RMS:')
    for nm, a, b in (('before the shot', Q('shot') - .74, Q('shot') - .004), ('hair_falls', Q('hair_falls') + .015, Q('hair_falls') + S.WEIGHT - .05), ('F17, the breath not taken', Q('at_lips') + .13, Q('refuses') + S.LOWER - .20), ('W3, shut in', Q('plate_home') + S.SHUT + .16, S.off('W3') - .02)): s = y[int(a * SR):int(b * SR)]; w = N(.02); print('  %-16s %.2f s: %.0f' % (nm, b - a, max(dbv(s[k:k + w]) for k in range(0, len(s) - w, w))))
    a, b = Q('magnet_off') + .45, Q('thrown'); f = lambda a, b: dbv(lo[int(a * SR):int(b * SR)]); print('the floor, 28-120 Hz, dB RMS: G8 %.0f | from the magnet to the wall %.0f | the second after she is thrown %.0f' % (f(S.on('G8'), S.off('G8')), f(a, b - .01), f(b, b + 1)))
    b = Q('burn'); s = slice(int(b * SR), int((b + 1.5) * SR)); print('the burn: %.1f LUFS, 28-120 Hz %.1f dB RMS; the loudest of anything before it: %.1f LUFS' % (lk(b, b + 1.5), dbv(lo[s]), max(lk(t, t + .4) for t in np.arange(0, b - .4, .1))))
    d = np.abs(filt(y, 9000, None, 4)).max(1); w = N(.001); e = d[:len(d) // w * w].reshape(-1, w).max(1); from scipy.ndimage import median_filter, maximum_filter1d
    m = median_filter(e, 61); z = np.where((e > .004) & (e > 14 * (m + 2e-4)), e, 0); ks = [k for k in np.flatnonzero(z) if z[k] == z[max(0, k - 40):k + 41].max()]; ev = np.array(M['all']); ks = sorted(ks, key=lambda k: -z[k]); print('\nedges over 9 kHz that come out of nothing: %d; those that no logged sound begins within 60 ms of:' % len(ks))
    for k in ks[:400]:
        t = k / 1000.
        if np.abs(ev - t).min() > .06: print('   %s %.3f  %.4f' % (*C.shot_at(t), z[k]))
    h6 = [(20 * np.log10(np.sqrt((hi[int(t * SR):int((t + .1) * SR)] ** 2).mean()) + 1e-9), t) for t in np.arange(0, C.TOTAL - .1, .1)]; print('loudest 100 ms over 6 kHz:', ', '.join('%.0f dB at %s %.1f' % (v, *C.shot_at(t)) for v, t in sorted(h6)[::-1][:5]))
    o = ['# What one hears, and when', '', 'Written by `check.py` from `out/alison/sound/mix.wav`. Level: LUFS of the 400 ms from the cue. Over: how far the cue\'s own sound stands above everything else, in its best band (its middle, Hz). Up: how much the mix rises there against the moment before.', '', '| film | shot | cue | what one hears | level | over | up |', '|---|---|---|---|---|---|---|']
    for T, c, w, ov, up, L, f in sorted(rows): i, t = C.shot_at(T); o.append('| %d:%05.2f | %s %.1f | `%s` | %s | %.0f | %s | %s |' % (T // 60, T % 60, i, t, c, w, L, '%.0f (%s)' % (ov, f) if ov is not None else '', '%.0f' % up if up is not None and up < 99 else ''))
    o += ['', '## What sounds without a cue of its own', '', '| film | shot | what one hears |', '|---|---|---|'] + ['| %d:%05.2f | %s %.1f | %s |' % (T // 60, T % 60, *C.shot_at(max(0, T)), w) for T, s, c, w, *_ in sorted(M['log'], key=lambda l: l[0]) if not c]; (HERE / 'CUES.md').write_text('\n'.join(o) + '\n')
    sheet(y)
def sheet(y):
    import cv2; W, H = 1900, 330; part = C.TOTAL / 4; imgs = []
    f, t, Z = signal.stft(y.mean(1), SR, nperseg=4096, noverlap=2048); P = 20 * np.log10(np.abs(Z) + 1e-7); rows = np.geomspace(12000, 28, H)
    for q in range(4):
        s = (t >= q * part) & (t < (q + 1) * part); im = np.stack([np.interp(rows, f, c) for c in P[:, s].T], 1); im = cv2.applyColorMap((np.clip((cv2.resize(im.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) + 95) / 75, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        for fr in (60, 250, 1000, 4000): yy = int(np.argmin(np.abs(rows - fr))); cv2.putText(im, str(fr), (2, yy), 0, .35, (200, 200, 200), 1)
        for i, a, b, x, nm in C.SEGS:
            if q * part <= x < (q + 1) * part: xx = int((x - q * part) / part * W); cv2.line(im, (xx, 0), (xx, H), (120, 120, 60), 1); cv2.putText(im, nm, (xx + 2, 11), 0, .38, (255, 255, 255), 1)
        for c, (i, _) in C.CUES.items():
            if i in S.CUTS and q * part <= Q(c) < (q + 1) * part: xx = int((Q(c) - q * part) / part * W); cv2.line(im, (xx, H - 12), (xx, H), (0, 255, 200), 1)
        e = np.abs(y[int(q * part * SR):int((q + 1) * part * SR)]).max(1); e = e[:len(e) // W * W].reshape(W, -1).max(1); wf = np.zeros((70, W, 3), np.uint8)
        for k, v in enumerate(e): cv2.line(wf, (k, 35 - int(34 * v)), (k, 35 + int(34 * v)), (200, 220, 160), 1)
        imgs += [im, wf]
    cv2.imwrite(str(OUT / 'sheet_mix.png'), np.vstack(imgs))
if __name__ == '__main__': main()
