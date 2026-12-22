"""flash.py [file ..]: reads the finished loop. Swings of relative luminance over .10 in each block (1/144 of the frame), and the most in any one second."""
import sys, cv2, numpy as np
for n in sys.argv[1:] or ['out/designs2/field_loop.mp4']:
    v = cv2.VideoCapture(n); L = []
    while True:
        ok, f = v.read()
        if not ok: break
        x = f[..., ::-1] / 255.; x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4) @ [.2126, .7152, .0722]; L.append(cv2.resize(x, (16, 9), interpolation=cv2.INTER_AREA))
    L = np.array(L); N = len(L); worst = 0; M = np.zeros((9, 16), int)
    for j in range(9):
        for i in range(16):
            s = np.concatenate([L[:, j, i]] * 2); ext = s[0]; way = 0; at = []                    # turning points of swings over .10
            lo = hi = s[0]
            for k, q in enumerate(s):
                if way >= 0:
                    hi = max(hi, q)
                    if hi - q > .10: at.append(k); way = -1; lo = q
                if way <= 0:
                    lo = min(lo, q)
                    if q - lo > .10: at.append(k); way = 1; hi = q
            at = np.array(at); M[j, i] = max([((at >= a) & (at < a + 24)).sum() for a in at], default=0)
    print(f'{n}: {N} frames; most changes of direction in one second, any block: {M.max()} ({(M >= 3).sum()} of 144 blocks have 3 or more); whole-frame luminance {L.mean((1, 2)).min():.3f} to {L.mean((1, 2)).max():.3f}')
    if M.max() > 2: print(M)
