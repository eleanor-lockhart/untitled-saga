"""The parts of the two earlier films, for this one.     import crimson, old; old.use('alison/common', 'shift/lamps', 'shift/common')
Puts those folders of saga/ at the END of the path, behind ours, and loads OUR clock first, so that an old module that says `from clock import cue, greet` gets ours.
Never import an old film.py (there are twenty, and all have one name): read it, and copy what you need into your own folder. Two modules are called hand: saga/hand.py (the last film's) and saga/shift/common/hand.py (the first's). Whoever is first on the path wins: list 'shift/common' first if you need the first film's people."""
import sys, pathlib, clock
SAGA = pathlib.Path(__file__).resolve().parents[2]
def use(*folders):
    front = [p for p in folders if p.startswith('!')]
    for f in folders:
        p = str(SAGA / f.lstrip('!')); assert pathlib.Path(p).is_dir(), p
        if p in sys.path: sys.path.remove(p)
        if f.startswith('!'): sys.path.insert(1, p)                                  # '!shift/common': at the front, before saga/ itself
        else: sys.path.append(p)
