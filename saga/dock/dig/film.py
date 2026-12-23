"""The memory: P1 to P8. memkit.py is what they share; each has a file of its own."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import crimson
from writing import P4
from wipe import P1
from room import P5, P8
import old; old.use('alison/common')
from passage import P3
from limp import P7
from her import P2, P6
