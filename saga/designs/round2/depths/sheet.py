"""sheet.py WIDTH SHOT:FRAME ... : frames side by side, two to a row, for looking (out/designs2/wip/depths/sheet.png)"""
import sys; A = sys.argv[1:]; sys.argv = ['x']
from depths import *
f = [frame(int(q.split(':')[0]), int(q.split(':')[1]), int(A[0])) for q in A[1:]]; f += [f[0] * 0] * (len(f) % 2); save(TMP / 'sheet.png', np.vstack([np.hstack(f[i:i + 2]) for i in range(0, len(f), 2)]))
