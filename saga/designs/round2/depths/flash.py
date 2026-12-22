"""flash.py N..: reads the finished films. Swings of relative luminance over .10 in each block (1/144 of the frame), and the most changes of direction in any one second.
Three flashes a second is six changes. Loops are read twice round."""
import sys, cv2, numpy as np
for n in sys.argv[1:]:
    v = cv2.VideoCapture(f'out/designs2/depths_{n}.mp4'); L = []; red = []
    while True:
        ok, f = v.read()
        if not ok: break
        x = f[..., ::-1] / 255.; x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); L.append(cv2.resize(x @ [.2126, .7152, .0722], (16, 9), interpolation=cv2.INTER_AREA)); red.append(cv2.resize(np.clip(x[..., 0] - x[..., 1] - x[..., 2], 0, 1), (16, 9), interpolation=cv2.INTER_AREA))
    N = len(L)
    for nm, L in (('light', np.array(L)), ('red  ', np.array(red))):
        M = np.zeros((9, 16), int)
        for j in range(9):
            for i in range(16):
                s = np.concatenate([L[:, j, i]] * 2); way = 0; at = []; lo = hi = s[0]
                for k, q in enumerate(s):
                    if way >= 0:
                        hi = max(hi, q)
                        if hi - q > .10: at.append(k); way = -1; lo = q
                    if way <= 0:
                        lo = min(lo, q)
                        if q - lo > .10: at.append(k); way = 1; hi = q
                at = np.array(at); M[j, i] = max([((at >= a) & (at < a + 24)).sum() for a in at], default=0)
        print(f'depths_{n} {nm}: {N} frames; most changes of direction in one second, any block {M.max()}; blocks with 3 or more {(M >= 3).sum()}, with 5 or more {(M >= 5).sum()}, of 144; whole-frame mean {L.mean((1, 2)).min():.3f} to {L.mean((1, 2)).max():.3f}')
