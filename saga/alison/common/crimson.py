"""This film's one change of ink: register D is a true crimson and not the pink of the first two films. Import it first in every film.py:  import crimson
Set RED to '#e0407a'-like burin.PAL[13] again to go back. Ellie chose crimson hair ("exactly the imagination") and has not yet seen this next to the pink."""
import numpy as np, burin
RED = '#d61f3a'
s = np.array([int(RED[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
burin.PAL[13] = RED; burin.SRGB[13] = s
burin.LIN[13] = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
