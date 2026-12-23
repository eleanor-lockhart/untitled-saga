"""the six faces in another order at 320 wide each, for a cold reader. Order: absent, smile, decided, rest, afraid, polite"""
import cv2, numpy as np, sys
for w, n in (('young', 'A'), ('older', 'B')):
    a = cv2.imread('out/alison/face/sculpt/six_%s.png' % w); c = [a[i // 3 * 720:i // 3 * 720 + 720, i % 3 * 640:i % 3 * 640 + 640] for i in (4, 1, 5, 0, 3, 2)]
    cv2.imwrite(sys.argv[1] + '/' + n + '.png', cv2.resize(np.vstack([np.hstack(c[:3]), np.hstack(c[3:])]), (960, 720), interpolation=cv2.INTER_AREA))
