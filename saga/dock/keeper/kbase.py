"""keeper's folder: what every file here begins with. Our clock and our crimson first, then the lamp room's printer (saga/shift/lamps/glim.py), then a numba cache of our own that notices changes in any of these files."""
import sys, os, math, hashlib, pathlib
ME = pathlib.Path(__file__).resolve().parent
for _p in (ME, ME.parent / 'common', ME.parent):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
import crimson, old
old.use('!shift/common', 'shift/lamps', 'shift/host')
from glim import *
import numba
def jitdir(*files):
    q = [*files, ME / 'kbase.py', SAGA / 'burin.py', SHIFT / 'lamps/glim.py', SHIFT / 'common/hand.py', SHIFT / 'common/props.py', SHIFT / 'lamps/lroom.py']
    h = hashlib.md5(b''.join(pathlib.Path(f).read_bytes() for f in q)).hexdigest()[:10]; d = ME / 'cache/numba' / h; d.mkdir(parents=True, exist_ok=True); numba.config.CACHE_DIR = str(d)
import lroom                                                                                             # (it sets the cache to its own folder; from here on it is ours again)
jitdir(ME / 'kbody.py', ME / 'krib.py')
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)
