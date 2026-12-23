"""Who goes behind her in P3: whose memory this is. From the back, at the left: the figure, the place and the camera of D5's last look (wreck/film.py, D5_ahead), in the memory's registers.
There the passage is the same and so is the back; she is missing. Nothing else says it, and nothing else should. No lamp: hers is the only one."""
import math
import numpy as np
import old; old.use('shift/window', 'shift/common')
import cast
from burin import light
def _ramps():
    c, cold, warm = cast, {}, {}
    for m in (c.CAPM, c.BANDM): cold[m] = [0, 0, 1, 8, 8, 9]; warm[m] = [0, 0, 1, 8, 14, 14]
    for m in (c.CL + c.JACKET, c.CL + c.SLEEVEL, c.CL + c.SLEEVER, c.CL + c.SCARF, c.CL + c.TROUSER): cold[m] = [0, 0, 0, 1, 8, 8]; warm[m] = [0, 0, 0, 1, 14, 14]
    for m in (c.RUBBER, c.BARREL, c.HOSEM, c.CAN, c.CANC, c.ORING, c.PLATE, c.RIMG, c.DARN, c.SKINM, c.LIDM): cold[m] = [0, 0, 1, 8, 8]; warm[m] = [0, 0, 1, 14, 14]
    for k in range(9): cold[c.CL + 10 + k] = warm[c.CL + 10 + k] = [0, 0, 1, 1]
    cold[c.HANDRM] = cold[c.HANDLM] = [0, 0, 1, 8, 9]; warm[c.HANDRM] = warm[c.HANDLM] = [0, 0, 1, 14, 14]
    return {0: cold, 1: warm, 2: warm}
RAMPS = _ramps(); PLACE = np.array((-.72, 1.72, -.24))
def follower(cam, W, H, d, t2, lamp, ss=2):
    """d: how far the camera is from where it will end; they keep in front of it, with a step of their own"""
    b = math.sin(2 * math.pi * 2.1 * t2 + 1.9); s = math.sin(2 * math.pi * 1.05 * t2 + 1.1)
    return cast.person(cam, W, H, pose='STAND', at=PLACE + d + np.array((.018 * s, 0., .016 * b)), yaw=6. + 2.5 * s, look=(4. + 2. * s, -6., 0.), sway=.014 * s, armr=(.0, -.03 - .035 * s, .01), arml=(.0, -.03 + .035 * s, .01), amb=.03, ramps=RAMPS, ss=ss,
                       lights=[light(0, (.74, .64, .22), 1.35, 14), light(1, tuple(cam.eye + np.array([-.62, .30, .10])), .95, -1, 1.7)])
