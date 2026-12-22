"""crop.py k x y w h: a piece of a finished plate, twice as large"""
import sys, cv2
from pathlib import Path
O = Path(__file__).resolve().parents[3] / 'out/designs'; k, x, y, w, h = map(int, sys.argv[1:6]); i = cv2.imread(str(O / f'yard_{k}.png'))[y:y + h, x:x + w]; cv2.imwrite(str(O / f'yard_crop_{k}.png'), cv2.resize(i, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
