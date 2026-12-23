"""The dig: what Alison dreams and remembers. D1 D2 D3 D4 D5 D6 D7. digkit.py is what they share; each has a file of its own."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / 'common'), str(HERE)]
import crimson
from spade import D1
from pit import D2
from brush import D3
from bones import D6, D7
from folk import D4, D5
