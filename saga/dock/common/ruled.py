"""The ruled picture in which P8 ends and D5 begins (clock.SCORE), and the passage that P3, P5 and D5 share (clock.PASSAGE).

    from ruled import ruled, passage
    img = ruled(W, H)                      a LINEAR picture at ss=2 -> burin.down(img, 2). Exactly P8's last frames: black, and one bone line after another, rising to the right
    img = ruled(W, H, tone)                tone (H*2, W*2) or one number, 0..1: how thick the lines are; .42 is P8's. Let it go over into your wall's own light, and the lines become the wall
    img = ruled(W, H, tone, regs=(0, 1, 8, 9))      a ramp, as in burin.engrave: with more than two registers the ground between the lines rises too
A line runs through the middle of the picture; the k-th:  y = H/2 + k * gap * H + slope * (x - W/2),  in pixels, y down.

    cam, frames = passage()                burin.Cam at PASSAGE's eye, and its frames, near to far: (y, z of the floor there). The first stands one step ahead of the eye:  y = step * k, k = 1 .. n,  floor z = tan(slope) * y
    corners(y, z)                          its four inner corners: floor left, roof left, roof right, floor right"""
import numpy as np, math, burin, clock
def ruled(W, H, tone=.42, regs=(0, 9), ss=2):
    h, w = H * ss, W * ss; x = np.arange(w) + .5 - w / 2; y = (np.arange(h) + .5 - h / 2)[:, None]; g = clock.SCORE['gap'] * h; f = (y - clock.SCORE['slope'] * x) / g; d = np.abs(f - np.round(f)) * 2            # 0 in the middle of a line, 1 between two
    n = len(regs) - 1; q = np.clip(np.broadcast_to(np.asarray(tone, np.float32), (h, w)), 0, 1) * n; k = np.minimum(q.astype(int), n - 1); on = d < (q - k); R = burin.LIN[np.array(regs)]; a = np.clip((q - k - d) * g / 2 + .5, 0, 1)[..., None]; a = np.where((q - k)[..., None] <= .02, 0, a)
    return (R[k] * (1 - a) + R[k + 1] * a).astype(np.float32)
def passage():
    p = clock.PASSAGE; e = np.array(p['eye'], float); a = math.radians(p['pitch']); return burin.Cam(tuple(e), (e[0], e[1] + math.cos(a), e[2] + math.sin(a)), p['mm']), [(p['step'] * k, math.tan(math.radians(p['slope'])) * p['step'] * k) for k in range(1, p['n'] + 1)]
def corners(y, z):
    p = clock.PASSAGE; return np.array([(-p['floor'], y, z), (-p['top'], y, z + p['high']), (p['top'], y, z + p['high']), (p['floor'], y, z)])
