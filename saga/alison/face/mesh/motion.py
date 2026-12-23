import sys, cv2, numpy as np
for p in sys.argv[2:]:
    c = cv2.VideoCapture(p); F = []
    while True:
        ok, f = c.read()
        if not ok: break
        F.append(f)
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 160), interpolation=cv2.INTER_AREA).astype(float) for f in F]; d = [np.abs(a - b).mean() for a, b in zip(g, g[1:])]
    print(p, len(F), F[0].shape, 'biggest steps', sorted([(round(x, 2), i + 1) for i, x in enumerate(d)])[::-1][:6]); s = [cv2.resize(F[i], (320, 320), interpolation=cv2.INTER_AREA) for i in range(16, 40)]
    cv2.imwrite(sys.argv[1] + p.split('/')[-1][:-4] + '_run.png', np.vstack([np.hstack(s[k:k + 6]) for k in range(0, 24, 6)]))
