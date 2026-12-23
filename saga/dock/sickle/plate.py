"""The five designs on black, side and three-quarter, numbered.   out/dock/slot uv run python saga/dock/sickle/plate.py [n ...]  -> out/dock/wip/sickle/"""
import sys, math, pathlib, time; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / 'saga/dock'), str(ROOT / 'saga/dock/common'), str(ROOT / 'saga')]
import crimson, numpy as np, cv2, burin, sickle
from numba import njit
from burin import Cam, light
RAMP = np.zeros((64, 8), np.int64); NR = np.full(64, 2, np.int64); OWN = np.zeros(64, np.int64)
for m, r in sickle.RAMPS.items(): RAMP[m, :len(r)] = r; NR[m] = len(r)
@njit(fastmath=True)
def ph(x, y, z, nx, ny, nz, m, Q): return sickle.skin(x, y, z, nx, ny, nz, m, Q)[0]
def view(Q, cam, W, H, lights, ss=2, amb=.06, dark=.62):
    w, h = W * ss, H * ss; C = cam.row(); M, T, F, K, Z = burin.trace(sickle.field, ph, w, h, C, Q, np.array(lights, float), 900., amb, .5 / cam.mm * 36 / w); T = np.where((M >= 0) & (M < sickle.TOOTH) & (M != sickle.CORD), T * dark, T).astype(np.float32); return burin.down(burin.engrave(M, T, F, K, RAMP, NR, OWN, 6.5 * ss * W / 1920 * 1.35, .08, burin.LIN) + (M < 0)[..., None] * burin.LIN[0], ss), M
KEY = [light(0, (-.35, -.62, .70), 1.0, -1), light(0, (.75, .25, .35), .28, -1)]
def side(Q, W, H, **k): return view(Q, Cam((0, -430, 0), (0, 0, 0), 36 * 430 / 112.), W, H, KEY, **k)
def three(Q, W, H, **k): return view(Q, Cam((-205, -290, 60), (2, 0, -3), 36 * 360 / 112.), W, H, KEY, **k)
def hang(Q, W, H, **k): return view(Q, Cam((0, -430, 0), (0, 0, 0), 36 * 430 / 178., roll=90), W, H, KEY, **k)
def small(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(float); return np.repeat(np.array([10, 110, 240], np.uint8)[np.digitize((g - 10) / max(g.max() - 10, 1), (.14, .5))][..., None], 3, 2)
if __name__ == '__main__':
    ks = [int(q) for q in sys.argv[1:]] or sorted(sickle.VARIANTS); rows = []; W, H = 800, 450
    for k in ks:
        t0 = time.time(); Q, I = sickle.build(sickle.VARIANTS[k]); t1 = time.time(); a, Ma = side(Q, W, H); t2 = time.time(); b, _ = three(Q, W, H); print(k, 'built %.1f, side %.1f, three %.1f' % (t1 - t0, t2 - t1, time.time() - t2), 'box', I['box'] * 2, 'teeth', len(I['teeth']), 'gaps', len(I['gaps']), flush=True)
        if len(ks) == 1: cv2.imwrite(str(ROOT / 'out/dock/wip/sickle/hang.png'), hang(Q, W, H)[0][..., ::-1])
        s = np.zeros((H, 180, 3), np.uint8); s[:] = 10; s[20:110, 10:170] = small(a); s[130:220, 10:170] = small(b); c = cv2.resize((Ma >= 0).astype(np.float32), (160, 90), interpolation=cv2.INTER_AREA); s[240:330, 10:170] = np.where(c[..., None] > .4, 235, 10); cv2.putText(s, str(k), (60, 420), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (232, 236, 244), 3, cv2.LINE_AA); rows.append(np.hstack([s, a, b]))
    p = ROOT / ('out/dock/wip/sickle/variants.png' if len(ks) > 1 else f'out/dock/wip/sickle/v{ks[0]}.png'); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.vstack(rows)[..., ::-1]); print(p)
