"""the four tests on one sheet, and each at 200 wide"""
import sys, cv2, numpy as np
from pathlib import Path
O = Path(__file__).resolve().parents[3] / 'out/designs'; suf = '_test' if '--full' not in sys.argv else ''
I = [cv2.imread(str(O / f'yard_{k}{suf}.png')) for k in range(1, 5)]; I = [cv2.resize(i, (960, 540), interpolation=cv2.INTER_AREA) for i in I]
s = np.vstack([np.hstack(I[:2]), np.hstack(I[2:])]); t = np.hstack([cv2.resize(i, (200, 112), interpolation=cv2.INTER_AREA) for i in I]); p = np.zeros((130, 1920, 3), np.uint8); p[9:121, 10:810] = t; cv2.imwrite(str(O / 'yard_sheet.png'), np.vstack([s, p]))
