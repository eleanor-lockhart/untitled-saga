import sys, cv2, numpy as np
a, b = (cv2.imread(p) for p in sys.argv[1:3]); r = lambda i, w: cv2.resize(i, (w, w * i.shape[0] // i.shape[1]), interpolation=cv2.INTER_AREA)
top = np.hstack([r(a, 960)[::-1, ::-1], r(b, 960)[::-1, ::-1]]); s = np.hstack([r(a, 960), r(b, 960)]); cv2.imwrite(sys.argv[3], np.vstack([top, s]))
