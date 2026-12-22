"""The one clock of Two lamps. The page beside it says what all this is for."""
import sys, pathlib
sys.path.append(str(next(p / 'saga/kit' for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/kit/wind.py').exists())))
from wind import wind
SHOTS = [  # id, seconds, folder, what the viewer knows at the end of it
 ('A', 11.0, 'picture', 'evening is going, and the lamp in the tower has not been lit'),
 ('B', 3.4, 'picture', 'somebody lets the shutter down: the lamp was burning behind it all the time'),
]
CUT = [('A', 0., 4.4), ('B', .3, 2.9), ('A', 6.0, 11.0)]          # A is left, and come back to
CUES = {
 'dusk': ('A', .4), 'night': ('A', 4.3),
 'sinks': ('B', .9), 'open': ('B', 2.3),                           # the light grows while the shutter moves: a cause that is over before its effect begins is a coincidence
 'answer1': ('A', 8.4), 'answer2': ('A', 9.1),
}
globals().update(wind(SHOTS, CUT, CUES))
