"""Register D is a true crimson in this film, as in the last one. Import it first in every film.py:  import crimson"""
import numpy as np, burin
RED = '#d61f3a'
s = np.array([int(RED[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
burin.PAL[13] = RED; burin.SRGB[13] = s
burin.LIN[13] = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
