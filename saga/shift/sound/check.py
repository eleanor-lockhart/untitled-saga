"""The listening room for The shift. We cannot hear it, so we ask it questions.

    uv run python saga/shift/sound/check.py             the numbers: every shot, every cue, every silence, the small speaker, ten decibels down
    uv run python saga/shift/sound/check.py sheet [stem] a picture of the whole film, or of one stem -> out/shift/sound/sheet_<stem>.png
    uv run python saga/shift/sound/check.py look H7 [stem] [a b]   one piece of the cut, named as clock.py prints it (or a..b, seconds from its start; to..: C3..K4), close -> out/shift/sound/look_H7.png"""
import sys, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import numpy as np, cv2
from scipy import signal
import clock as C, kit as K
from kit import SR, N, filt
import base as B, mind, chase
OUT = K.ROOT / 'out/shift/sound'
P = [(s[4], s[3], s[3] + s[2] - s[1]) for s in C.SEGS]; on, off, Q = B.on, B.off, C.cue_T         # the pieces of the cut
ACTS = (('window', 'W1', 'W4'), ('lamp room', 'L1', 'L3.2'), ('yard', 'Y1', 'Y5'), ('tunnel', 'T1', 'T3.2'), ('glimpse', 'V1', 'V3'), ('hunt', 'H1', 'H6.2'), ('dark', 'H7', 'H8'), ('chase', 'C1', 'C4'), ('crash', 'K1', 'K4'), ('edge', 'K5', 'K5'), ('wreck', 'D3', 'D6.1'), ('vision', 'P1', 'F9'), ('hello', 'D6.5', 'D7.2'), ('last room', 'D8', 'D8'))
def kw(x):
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585], x, axis=0); return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=0)
def mom(y, win=.4, hop=.05):
    """momentary loudness of a K-weighted signal: (times of the middles, LUFS)"""
    p = np.r_[0, np.cumsum((y ** 2).sum(1))]; w, h = N(win), N(hop); i = np.arange(0, len(y) - w + 1, h); return (i + w / 2) / SR, -.691 + 10 * np.log10(np.maximum((p[i + w] - p[i]) / w, 1e-12))
def laptop(x):
    """a small speaker: nothing much under 220 Hz, a bump at 900, tired above 12 k"""
    return filt(filt(x, 230, None, 3), None, 13000, 1)
def rms_db(x): return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
def fresh():
    """is the mix younger than the clock and than everything it was made from? If not, what follows compares two different films"""
    m = (OUT / 'mix.wav').stat().st_mtime; late = [p.name for p in (HERE.parent / 'common/clock.py', *HERE.glob('*.py')) if p.stat().st_mtime > m and p.name != 'check.py']
    if late: print('THE MIX IS OLDER THAN %s. Run score.py first.\n' % ', '.join(late))
    return not late
def load(stem=None): return K.sd.read_wav(OUT / ('mix.wav' if not stem or stem == 'mix' else f'stems/{stem}.wav'))[0]
def numbers():
    x = load(); y = kw(x); T, M = mom(y); yl = kw(laptop(x)); _, ML = mom(yl); st = lambda L, a, b: -.691 + 10 * np.log10(np.maximum((L[int(a * SR):int(b * SR)] ** 2).sum(1).mean(), 1e-12)); print('integrated %.1f LUFS   true peak %.2f dBTP   %.2f s (film %.2f)' % (K.sd.loudness(x), K.sd.true_peak(x), len(x) / SR, C.TOTAL))
    print('\n%-4s %6s %6s %6s | small speaker: %6s   lost   | peak dB' % ('shot', 'LUFS', 'top', 'low', 'LUFS'))
    for i, a, b in P:
        e = .2 if b - a > .9 else .0; m = (T >= a + e) & (T < b - e); print('%-5s %6.1f %6.1f %6.1f | %21.1f  %5.1f   | %6.1f' % (i, st(y, a, b), M[m].max(), M[m].min(), st(yl, a, b), st(yl, a, b) - st(y, a, b), 20 * np.log10(np.abs(x[int(a * SR):int(b * SR)]).max() + 1e-9)))
    ks = {k: kw(load(k)) for k in K.STEMS}; print('\n%-5s' % 'LUFS' + ''.join('%10s' % k for k in K.STEMS))
    for i, a, b in P: print('%-5s' % i + ''.join('%10.1f' % st(ks[k], a, b) for k in K.STEMS))
    print('\nacts:', '  '.join('%s %.1f (top %.1f)' % (n, st(y, on(a), off(b)), M[(T >= on(a)) & (T < off(b))].max()) for n, a, b in ACTS)); lamp = st(y, on('L1'), off('L3.2')); i = int(np.argmax(M)); print('the loudest place: %.1f at %s %.2f, %.1f LU above the lamp room' % (M[i], *C.shot_at(T[i]), M[i] - lamp))
    print('\nsilences (loudest 50 ms, dB RMS):')
    q = C.cue_T
    for n, a, b in (('M5, the dark plain', on('M5') - .1, q('host_lamps') - mind.AFTER - .01), ('after M5, till the eyes open', off('M5'), q('opens_again') - .06), ('L2, no answer', q('keeper_hello') + 2.9, q('lets_go') - .05), ('L3, after the glove', q('glove_grips') + .20, q('hood_up') - .01), ('last star', q('last_star') + .1, on('T1')), ('the glimpse, before the bell', q('her_dark') + .275, q('sees_them') - .01), ('dark, a second and a half', q('dark') + .2, q('dark') + 1.65), ('it stops', q('stops') + .1, q('turns_back')), ('K2, in the air', q('bounce') + .05, q('down_again') - .005), ('K4, before it', q('slam') - .02, q('slam') - .002), ('K5, they are out again', chase.dark_again()[0] + .05, q('goes_away') - .01),
                    ('P3, they stop', q('row_stops') + .14, q('row_stops') + .18), ('F7, it is out', mind.DEAD + .24, B.found('F9', 26.5) - .02), ('D7, the lamp is out', q('far_hello') - .8, q('far_hello') - .02), ('D7, no answer', off('V4') + .05, on('D8')), ('D8, no answer, till the hook moves', q('keeper_asks') + 2.75, q('keeper_asks') + 3.6), ('black', q('cut_black') + .05, on('END') + 1.)):
        s = x[int(a * SR):int(b * SR)]; w = N(.05); v = [rms_db(s[k:k + w]) for k in range(0, max(1, len(s) - w), w)]; print('  %-36s %5.2f s  %6.1f  (mean %.1f)' % (n, b - a, max(v), rms_db(s)))
    onsets(x); masked(); quiet_room(); clicks(x); m = x.mean(1); print('in mono: %.1f LUFS (stereo %.1f)' % (K.sd.loudness(np.c_[m, m]), K.sd.loudness(x)))
def flux(x, hop=120, n=512):
    """how much new sound there is, every 2.5 ms, in five bands, each against its own surroundings"""
    m = x.mean(1) if x.ndim == 2 else x; f, t, Z = signal.stft(m, SR, nperseg=n, noverlap=n - hop, window='hann', padded=False, boundary=None); S = np.abs(Z); o = 0
    for lo, hi in ((40, 200), (200, 600), (600, 1800), (1800, 5000), (5000, 12000)): e = np.sqrt((S[(f >= lo) & (f < hi)] ** 2).sum(0)); L = np.log10(e + 10 ** -4.0); o = o + np.maximum(L[4:] - L[:-4], 0)
    return t[4:] - 2 * hop / SR, o
ERB = np.array([80, 130, 190, 260, 340, 430, 540, 670, 820, 1000, 1220, 1480, 1800, 2180, 2640, 3200, 3900, 4750, 5800, 7100, 8700, 10700])
def bands(x, T, a, b):
    """level in each ear-sized band between T + a and T + b, dB"""
    i, j = max(0, int((T + a) * SR)), int((T + b) * SR); s = x[i:j].mean(1); s = s * np.hanning(len(s)); P = np.abs(np.fft.rfft(s, 16384)) ** 2 / max((np.hanning(len(s)) ** 2).sum(), 1e-9); f = np.fft.rfftfreq(16384, 1 / SR); return 10 * np.log10(np.array([P[(f >= p) & (f < q)].sum() for p, q in zip(ERB, ERB[1:])]) + 1e-13)
def onsets(x):
    """Two questions for each cue that is meant to have an edge. Is it on time: the edge in its own stem, ms from the clock. Can it be heard: how far that sound stands above everything else in
    the mix, in its best band above 200 Hz (what a small speaker gives), in the 30 or the 160 ms after it. For scale, the same question is asked of the same stem at moments where nothing is cued"""
    log = json.loads((OUT / 'log.json').read_text()); stems = {k: load(k) for k in K.STEMS}; print('\ncues with an edge:   on time (own stem)   heard (best band over the rest)'); bad = []; cued = np.array([l['T'] for l in log]); r = np.random.default_rng(0); null = []
    for _ in range(400):
        T = r.uniform(1, C.TOTAL - 5); k = r.choice(['notes', 'hits'])
        if np.abs(cued - T).min() > .35: e = bands(stems[k], T, 0, .16) - bands(stems[k], T, -.17, -.01); null.append((e[3:]).max())
    fl = {k: flux(v) for k, v in stems.items()}; seen = set()
    for l in sorted(log, key=lambda l: l['T']):
        n = l['cue']
        if not n or not l['sharp'] or (n, l['stem']) in seen: continue
        seen.add((n, l['stem'])); T, k = l['T'], l['stem']; t, o = fl[k]; m = (t > T - .1) & (t < T + .1); w = o[m]; q = np.flatnonzero(m); q = min((i for i, z in zip(q, w) if z >= .5 * w.max()), key=lambda i: abs(t[i] - C.cue_T(n))); off = (t[q] - C.cue_T(n)) * 1000; rest = sum(stems[j] for j in K.STEMS if j != k); v = max(((bands(stems[k], T, -.002, w) - np.maximum(bands(rest, T, -.002, w), -90))[3:] for w in (.03, .16)), key=lambda z: z.max()); b = int(np.argmax(v)); ok = abs(off) <= 40; hr = v[b] >= 6
        if not (ok and hr): bad.append(n)
        print('  %-14s %-9s %7.2f  %5.0f ms %s   %5.1f dB at %5.0f Hz %s' % (n, k, C.cue_T(n), off, '  ' if ok else '<<', v[b], ERB[3 + b], '' if hr else '<< masked'))
    print('nothing-cued moments rise by: median %.1f, 95th %.1f dB' % (np.median(null), np.percentile(null, 95))); made = {l['cue'] for l in log if l['cue']}; print('late, early or masked:', ', '.join(dict.fromkeys(bad)) or 'none'); print('cues with a soft sound or none:', ', '.join(n + (' (soft)' if n in made else ' (none)') for n in C.CUES if n not in {a for a, _ in seen}))
MUST = [('the far stamp, W1', 'places', 'head_lifts', -.42, .5), ('the first star', 'notes', 'first_star', 0, 1.5), ('the hum, M1', 'notes', 'lids', .1, .6), ('the mask goes on', 'hits', 'mask_on', 0, .3), ('the child breathes', 'breath', 'mask_on', .15, .25), ('the hit, M2', 'hits', 'glove', 0, .2), ('the hum, M3', 'notes', None, on('M3') - .25, .22), ('the E flat, M3', 'notes', 'red_eyes', 0, .5), ('ten thousand boots', 'hits', None, Q('host_lamps') - mind.AFTER, .24), ('ten thousand lamps', 'hits', 'host_lamps', 0, .3), ('the hello, L2', 'notes', 'keeper_hello', 0, 2.0), ('the half word, L3', 'notes', 'half_word', 0, .4), ('the hit, L3', 'hits', None, mind.Q('half_word') + .5, .2), ('the organ in the glass', 'notes', 'suns', 0, .4),
        ('her lamp, V1', 'notes', None, on('V1') + .5, 2.3), ('her bell, V3', 'notes', 'sees_them', 0, .75), ('the loose voice alone, H3', 'creature', 'ring_moves', .5, 1.6), ('the F sharp inside it, H3', 'creature', None, C.at('H3') + 3.5, .9), ('seven lights, H3', 'creature', 'pores', 0, 2.0), ('her iron, H6', 'hits', None, on('V2.2') + .05, .4), ('the last breath', 'breath', None, B.LAST_T, .5), ('it breathes, H7', 'creature', 'stops', -2.2, 2.1), ('it breathes again', 'creature', 'turns_back', 0, 2.5), ('the swallow', 'creature', 'swallow', 0, .6),
        ('seven, near, C1', 'creature', 'blue_in_lens', 0, 1.4), ('the breath before the handle', 'breath', 'handle_up2', -.42, .4), ('they breathe in the hole, dodge1', 'breath', 'dodge1', 0, .38), ('teeth', 'hits', 'lunge', 0, .3), ('their lamp looks at us, C4', 'notes', None, chase.EYE4, .4), ('the wall\'s tone, K1', 'creature', 'finds_it', 0, .2), ('the mask, in the crash', 'hits', None, on('M1.2') + .06, .3), ('the tail comes down', 'hits', 'slam', chase.DROP, .24), ('sparks, each one', 'hits', 'light_out', .1, .6), ('its breath, coming, K5', 'creature', 'comes_up', -.4, .5), ('seven at the edge', 'creature', 'comes_up', 0, 1.6), ('they come back, K5', 'creature', 'flinches', .15, .8), ('it goes, K5', 'creature', 'goes_away', .40, .5), ('boots on the roof', 'hits', 'steps_on_roof', 0, .3), ('the last of the four', 'hits', 'steps_on_roof', 1.86, .3),
        ('one window', 'hits', 'window1', 0, .2), ('the other', 'hits', 'windows_out', 0, .2), ('the tone, when it is quiet', 'creature', 'windows_out', .7, 1.0), ('her bell, P1', 'notes', None, on('P1'), .5), ('her lamp, F1', 'notes', None, on('F1'), 1.5), ('his staff', 'hits', 'staff', 0, .3), ('they march', 'hits', None, mind.SHUT + .4, 1.2), ('they stop', 'hits', 'row_stops', 0, .2), ('her two notes', 'notes', 'row_stops', .19, .5), ('the hum, P4', 'notes', None, on('P4'), .5), ('the great lamp turns', 'hits', 'her_handle', .05, .38), ('it stops dead', 'hits', None, mind.AIMED, .25), ('seven, going by, C2', 'creature', 'gone_by', .63, .62), ('she looks at it', 'notes', None, B.found('F7', 20.), .6), ('they answer', 'notes', None, B.found('F9', 28.), 1.6), ('the hum, D6', 'notes', 'looks_down', .1, 1.9),
        ('the breath, D7, at 5 s', 'breath', None, C.at('D7') + 4.5, 1.0), ('short, short', 'notes', 'far_hello', 0, .9), ('and long, on her', 'notes', 'long_lands', 0, .9), ('her bell answers', 'notes', 'eyes_find', 0, 1.1), ('the hello, D8', 'notes', 'keeper_asks', 0, 2.0), ('the empty hook', 'hits', 'keeper_asks', 3.9, 1.0)]
def quiet_room(drop=10., room=28., play=66.):
    """The same film on a small speaker, ten decibels down, in a quiet room. For each thing the story needs: how far its best ear-sized band above 200 Hz stands over the room's own noise and over everything else in the mix. play: dB SPL that -18 LUFS makes at a normal setting; room: the room, dB SPL(A), falling 5 dB an octave"""
    print('\non a small speaker, %.0f dB down, in a quiet room (over the room / over the rest of the mix, dB):' % drop); St = {k: laptop(load(k)) for k in K.STEMS}; off = play - drop + 18. - 10 * np.log10(8192); mid = np.sqrt(ERB[:-1] * ERB[1:]); nr = room - 8 - 5 * np.log2(mid / 1000)
    for n, k, c, d, L in MUST:
        T = (C.cue_T(c) if c else 0) + d; best = (-99, -99)
        for u in np.arange(0, L - .19, .1): b = bands(St[k], T, u, u + .2) + off; r = bands(sum(St[j] for j in K.STEMS if j != k), T, u, u + .2) + off; i = int(np.argmax(np.minimum(b - nr, b - r)[3:])) + 3; best = max(best, (min(b[i] - nr[i], b[i] - r[i]), b[i] - nr[i], b[i] - r[i], mid[i]))
        print('  %-28s %5.1f / %5.1f at %4.0f Hz %s' % (n, best[1], best[2], best[3], '' if best[0] > 3 else '<< lost'))
def masked(need=3.):
    """the breath: is it there? Every quarter of a second in which it is sounding (within 14 dB of the loudest of that breath): its best ear-sized band above 200 Hz over all the rest. Below `need` it is lost"""
    B = load('breath'); R = sum(load(k) for k in K.STEMS if k != 'breath'); sec = {}
    for _, T, q, d in __import__('score').breaths():
        if any(a - .1 < T < b and T + q < b + .3 for a, b in mind.gone()) or q < .9 and T < 20: continue
        W = [(T + u, bands(B, T, u, u + .25), bands(R, T, u, u + .25)) for u in np.arange(0, q - .2, .125)]; top = max(b[3:].max() for _, b, _ in W)
        for t, b, r in W:
            if b[3:].max() > max(top - 14, -75): sec.setdefault(int(t + .125), []).append((b - r)[3:].max())
    bad = [(s, np.mean(np.array(v) < need), np.median(v)) for s, v in sorted(sec.items()) if np.mean(np.array(v) < need) > .3]; per = {}
    for s, v in sec.items(): per.setdefault(C.shot_at(s + .5)[0], []).extend(v)
    print('\nthe breath over everything else, dB, median (worst tenth), by shot:', '  '.join('%s %.0f (%.0f)' % (i, np.median(v), np.percentile(v, 10)) for i, v in sorted(per.items(), key=lambda q: C.uses(q[0])[0][3]))); print('seconds in which it is masked:', ', '.join('%s %.0f (film %d:%02d, %d%% of it, %.0f dB)' % (*C.shot_at(s + 1e-6), s // 60, s % 60, 100 * a, m) for s, a, m in bad) or 'none')
def clicks(x):
    """a click is a jump: energy above 6 kHz in 2 ms, against the 30 ms on either side. At every cut, and anywhere that nothing is cued"""
    h = filt(x, 6000, None, 2); w = N(.002); n = len(h) // w; e = 10 * np.log10((h[:n * w] ** 2).sum(1).reshape(n, w).mean(1) + 1e-12); from scipy.ndimage import median_filter; m = median_filter(e, 31); j = e - m; log = [l['T'] for l in json.loads((OUT / 'log.json').read_text())]; print('\ncuts (jump above 6 kHz, dB):', ' '.join('%s %.0f' % (i, j[max(0, int(a * SR / w) - 6):int(a * SR / w) + 7].max()) for i, a, _ in P[1:])); bad = []
    for i in np.flatnonzero((j > 24) & (e > -72)):
        T = i * w / SR
        if min(abs(T - l) for l in log) > .06 and (not bad or T - bad[-1] > .1): bad.append(T)
    print('sharp and not in the log:', ', '.join('%s %.2f' % C.shot_at(T) for T in bad) or 'nothing')
def picture(x, a, b, title, W=1900, H=620, lo=60., hi=12000., floor=-72., ref=None):
    y = x[int(a * SR):int(b * SR)]; d = b - a; nf = 4096 if d > 30 else 2048; hop = max(64, int(len(y) / W / 2)); hop = min(hop, nf // 2); f, t, Z = signal.stft(y.mean(1), SR, nperseg=nf, noverlap=nf - hop, window='hann'); S = 20 * np.log10(np.abs(Z) + 1e-7); top = ref if ref is not None else S.max(); rows = np.geomspace(hi, lo, H); im = np.stack([np.interp(rows, f, S[:, j]) for j in range(S.shape[1])], 1); im = cv2.resize(np.clip((im - top - floor) / -floor, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA); im = cv2.applyColorMap((im * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    for fr in (100, 200, 500, 1000, 2000, 5000, 10000): yy = int(np.interp(np.log(fr), np.log(rows[::-1]), np.arange(H)[::-1])); cv2.line(im, (0, yy), (W, yy), (70, 70, 70), 1); cv2.putText(im, str(fr), (3, yy - 3), 0, .38, (230, 230, 220), 1, cv2.LINE_AA)
    n = max(1, len(y) // W); e = np.abs(y[:n * W]).max(1).reshape(-1, n).max(1); wf = np.full((110, W, 3), 20, np.uint8)
    for i, v in enumerate(e): q = int(max(0, 1 + 20 * np.log10(v + 1e-6) / 60) * 52); cv2.line(wf, (i, 55 - q), (i, 55 + q), (150, 220, 255), 1)
    T, M = mom(kw(y), .4 if d > 3 else .1, .05 if d < 60 else .2); ll = np.full((120, W, 3), 22, np.uint8)
    for r in (-12, -24, -36, -48, -60): yy = int(np.interp(r, [-66, -6], [118, 2])); cv2.line(ll, (0, yy), (W, yy), (60, 60, 60), 1); cv2.putText(ll, str(r), (3, yy - 2), 0, .34, (170, 170, 160), 1, cv2.LINE_AA)
    if len(T) > 1: cv2.polylines(ll, [np.array([[int(W * u / d), int(np.interp(v, [-66, -6], [118, 2]))] for u, v in zip(T, M)], np.int32)], False, (120, 255, 170), 1, cv2.LINE_AA)
    bar = np.full((34, W, 3), 22, np.uint8)
    for i, u, _ in P:
        if a - .01 <= u < b:
            xx = int(W * (u - a) / d); cv2.line(bar, (xx, 0), (xx, 34), (90, 200, 230), 1); cv2.putText(bar, i, (xx + 3, 12), 0, .40, (255, 255, 255), 1, cv2.LINE_AA)
            for g in (wf, ll, im): cv2.line(g, (xx, 0), (xx, len(g)), (90, 110, 120), 1)
    for k, c in enumerate(C.CUES):
        u = C.cue_T(c)
        if a <= u < b: xx = int(W * (u - a) / d); cv2.line(im, (xx, 0), (xx, 9), (120, 255, 170), 1); cv2.putText(bar, c if d < 40 else '|', (xx, 24 + 8 * (k % 2)), 0, .30, (120, 255, 170), 1, cv2.LINE_AA)
    cap = np.full((20, W, 3), 22, np.uint8); cv2.putText(cap, title, (6, 14), 0, .42, (230, 230, 220), 1, cv2.LINE_AA); return np.vstack([cap, bar, wf, ll, im])
if __name__ == '__main__':
    a = sys.argv[1:]; fresh()
    if not a: numbers()
    elif a[0] == 'sheet': s = a[1] if len(a) > 1 else 'mix'; p = OUT / f'sheet_{s}.png'; x = load(s); cv2.imwrite(str(p), np.vstack([picture(x, k * C.TOTAL / 3, (k + 1) * C.TOTAL / 3, f'{s}, {k + 1} of 3', H=330, ref=-24.) for k in range(3)])); print(p)
    elif a[0] == 'look':
        i = a[1]; s = a[2] if len(a) > 2 else 'mix'; T0, T1 = (on(i.split('..')[0]), off(i.split('..')[1])) if '..' in i else (on(i), off(i))
        if len(a) > 4: T0, T1 = T0 + float(a[3]), T0 + float(a[4])
        p = OUT / f'look_{i.replace("..", "_")}.png'; cv2.imwrite(str(p), picture(load(s), T0, T1, f'{i}  {s}  {T0:.2f} to {T1:.2f}')); print(p)
