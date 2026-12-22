"""look closely: crop.py file x y w h [zoom] -> <tunnel_work>/crop.png"""
import sys, cv2
f, x, y, w, h = sys.argv[1], *map(int, sys.argv[2:6]); z = float(sys.argv[6]) if len(sys.argv) > 6 else 2
D = 'out/designs/wip/'; cv2.imwrite(D + 'crop.png', cv2.resize(cv2.imread(f if '/' in f else D + f)[y:y + h, x:x + w], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC))
