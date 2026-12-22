"""Plate: THE PASTOR, by water. The same press, a different congregation. East of the waste: cypress, black water, and a man in a boat.
Nothing here is green, because she is not in it. His light is register A; he has no face; the red is what he sees with."""
import sys, math
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import burin, sky as SK, press
from burin import *
COAT, HATP, COLLAR, SLIT, STAFF, TRUNK, MOSS, BOAT, CROWN, BANK = range(10, 20)
TREES = np.array([(-4.9, 9.5, .62, 1), (5.9, 11.0, .70, 2), (-7.8, 15., .8, 3), (8.4, 17., .75, 4), (-3.9, 24., .7, 5), (5.2, 29., .8, 6), (-12., 27., .9, 7), (13.5, 30., .9, 8), (-8., 42., .9, 9), (9.8, 47., .9, 10), (-2.7, 3.4, .16, 11), (2.9, 4.6, .13, 12), (-5.6, 5.2, .12, 13)])
@njit(fastmath=True)
def scene(x, y, z, P):
    d = 1e9; m = -1
    for k in range(TREES.shape[0]):
        tx, ty, r, s = TREES[k]; px, py = x - tx, y - ty; q = math.hypot(px, py)
        b = q - r * 7.5
        if b > .6: d = min(d, b); continue
        a = math.atan2(py, px)
        if r < .3:                                                                  # a knee
            t = max(q - r * (1.15 - z / (r * 6.5)) * (1 + .12 * math.sin(a * 5 + s)), z - r * 6) * .7
            if t < d: d = t; m = TRUNK
            continue
        fl = 1 + (.20 * math.sin(a * 5 + s) + .10 * math.sin(a * 11 + s * 2)) * math.exp(-max(z, 0) / 1.6) + .03 * math.sin(a * 17)
        w = r * (.42 + 1.05 * math.exp(-max(z, 0) / 1.1)) * fl; t = (q - w) * .62
        if t < d: d = t; m = TRUNK
        for j in range(4):                                                          # limbs, and what hangs from them
            aa = s * 2.1 + j * 1.7; h = 5.6 + j * 1.25 + math.sin(s * 3 + j) * .5; L = r * (5.4 - j * .5); ex, ey = math.cos(aa) * L, math.sin(aa) * L
            t = cap(px, py, z, 0., 0., h, ex, ey, h + .7, r * .20, r * .05)
            if t < d: d = t; m = TRUNK
            t2 = clamp((px * ex + py * ey) / (L * L), .15, 1.); qx, qy = px - ex * t2, py - ey * t2; top = h + .7 * t2
            hang = (.5 + 1.3 * h2(math.floor(t2 * 9), s + j)) * (.6 + .4 * math.sin(t2 * 40)); t = max(math.hypot(qx, qy) - .20 * clamp((z - top + hang) / hang, .0, 1.), max(z - top, top - hang - z)) * .5
            if t < d: d = t; m = MOSS
            t = (ell(px - ex * .8, py - ey * .8, z - h - .95, L * .42, L * .42, .34) + .12 * math.sin(px * 5 + s) * math.sin(py * 5) * math.sin(z * 7)) * .6
            if t < d: d = t; m = CROWN
    # the boat
    px, py = x - P[0], y - P[1]; b = ln(px, py, z - 1.2) - 2.6
    if b > .4: return min(d, b), m
    u = clamp(abs(py) / 1.9, 0., 1.); hw = .56 * max(1 - u ** 2.4, .02) ** .7; t = max(max(abs(px) - hw - z * .25, abs(py) - 1.9 - z * .3), max(-z - .2, z - .34 - .22 * u * u)); t = max(t, -max(max(abs(px) - hw + .05 - z * .25, abs(py) - 1.82), .10 - z)) * .7
    if t < d: d = t; m = BOAT
    # the man: a column with a hat on it
    a = math.atan2(px, -py); f = .022 * math.sin(a * 8 + math.sin(z * 2)) * clamp(1.5 - z, 0., 1.)
    t = cap(px, py, z, 0., .02, 1.52, 0., .05, .2, .15, .36) + f; t = smin(t, ell(px, py - .02, z - 1.60, .30, .15, .13), .10); t = smin(t, cap(abs(px), py, z, .27, .0, 1.58, .37, -.03, 1.02, .085, .10), .06) * .8
    if t < d: d = t; m = COAT
    t = ell(px, py + .01, z - 1.93, .098, .115, .16); t = smin(t, cap(px, py, z, 0., 0., 1.70, 0., 0., 1.85, .07, .07), .03)
    if t < d: d = t; m = COAT if z > 1.78 else COAT
    t = max(abs(math.hypot(px, py) - .078) - .012, abs(z - 1.765) - .030)
    if t < d: d = t; m = COLLAR
    t = max(max(abs(math.hypot(px, py) - .135) - .012, abs(z - 1.745) - .085), -(py + .055)) * .8                    # a cowl, so that the white has something to be white against
    if t < d: d = t; m = COAT
    t = cap(px, py, z, .27, .0, 1.56, .50, .02, 1.28, .09, .075); t = smin(t, cap(px, py, z, .50, .02, 1.28, .475, -.10, 1.50, .075, .055), .05); t = min(t, ell(px - .47, py + .10, z - 1.545, .048, .045, .055)) * .8
    if t < d: d = t; m = COAT
    t = box(px, py + .108, z - 1.945, .062, .016, .0075, .004)
    if t < d: d = t; m = SLIT
    r = math.hypot(px, py); zb = 2.03 + .05 * (px / .4) ** 2; t = max(abs(z - zb) - .010, r - .43) * .8; t = min(t, smax(cyl(px, py, z - 2.12, .135, .11, .02), -(ln(px, py * .5, z - 2.27) - .07), .03))
    if t < d: d = t; m = HATP
    sx, sy = px - .47, py + .10; t = min(cyl(sx, sy, z - 1.45, .018, 1.30, .004), min(box(sx, sy, z - 2.90, .028, .02, .34, .004), box(sx, sy, z - 2.99, .19, .02, .028, .004)))
    if t < d: d = t; m = STAFF
    return d, m
@njit(fastmath=True)
def phase(x, y, z, nx, ny, nz, m, P):
    if m == TRUNK: return (math.atan2(nx, -ny) * 9 + .5 * math.sin(z * 2.3) + z * .25)
    if m == MOSS: return x * 40
    if m == CROWN: return z * 14 + math.sin(x * 3) + math.sin(y * 3)
    if m == COAT: return z * 38 + 1.0 * math.sin(math.atan2(x - P[0], P[1] - y) * 8)
    if m == HATP: return math.hypot(x - P[0], y - P[1]) * 120 if abs(nz) > .6 else z * 150
    if m == BOAT: return z * 60 + y * 2
    return z * 150
RAMP = {COAT: [0, 1, 2, 8, 9], HATP: [0, 1, 8, 9], COLLAR: [10, 10], SLIT: [13, 13], STAFF: [13, 13], TRUNK: [0, 1, 2, 3, 8], MOSS: [0, 1, 2, 3], BOAT: [0, 1, 8, 9], CROWN: [0, 1, 2, 3], 0: [0, 1, 2, 3], 1: [0, 1, 2, 3, 8, 9], 2: [9, 9], 3: [1, 11, 12], 4: [10, 10]}
R = np.zeros((32, 8), np.int64); NR = np.full(32, 2, np.int64); OWN = np.zeros(32, np.int64); OWN[[COLLAR, SLIT, STAFF, MOSS, CROWN]] = 1
for k, v in RAMP.items(): R[k, :len(v)] = v; NR[k] = len(v)
HALO = np.array([1.42, 14., 3.62])
def halo(img, Z, C, ss):
    """his searchlight, hung behind his head on purpose: a plain disc, a ring, and ruled rays that thin as they go"""
    h, w = Z.shape; j, i = np.mgrid[:h, :w].astype(np.float32); sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w
    v = C[3:6] * C[12] + sx[..., None] * C[6:9] + sy[..., None] * C[9:12]; t = (HALO[1] - C[1]) / v[..., 1]; x = C[0] + t * v[..., 0] - HALO[0]; z = C[2] + t * v[..., 2] - HALO[2]
    r = np.hypot(x, z); a = np.arctan2(z, x) / (2 * np.pi); seen = Z > t * np.linalg.norm(v, axis=-1); px = t / (C[12] * w)
    f = np.abs((a * 96) % 1 - .5); long = np.where(np.floor(a * 96) % 2 == 0, 5.2, 2.7); wide = np.clip(1 - (r - 2.25) / long, 0, 1) * .30
    ray = np.clip((wide - f) * (2 * np.pi * r / 96) / px + .5, 0, 1) * (r > 2.25) * (wide > 0); disc = np.clip((1.75 - r) / px + .5, 0, 1); ring = np.clip((.035 - np.abs(r - 2.02)) / px + .5, 0, 1)
    k = (np.maximum(np.maximum(ray, disc), ring) * seen)[..., None]; return img * (1 - k) + burin.LIN[10] * k
def view(cam, W, H, L, S, pitch):
    P = np.array([.35, 6.6]); C = cam.row(); M, T, F, K, Z = burin.trace(scene, phase, W, H, C, P, L, 200., .10, .5 / cam.mm * 36 / W)
    SK.sky(M, T, F, K, Z, C, S); return M, Z, halo(burin.engrave(M, T, F, K, R, NR, OWN, pitch, .10, burin.LIN), Z, C, 1), C
def main(W=1920, H=1080, ss=2, out='saga/demos/the_pastor.png'):
    w, h = W * ss, H * ss; mm = 30; eye, look = np.array([-.75, .7, .62]), np.array([.55, 8., 2.0])
    L = np.array([light(0, (-.62, .55, .42), .8, -1), light(1, HALO, 3.4, 10, 8), light(1, (-2.5, 1., 1.0), 1.5, -1, 5)], float)
    S = np.array([12, 15, 17, -14, *press.SUN, .95, -23, -.35, 0, w * mm / 36.], float)
    M, Z, img, C = view(Cam(eye, look, mm), w, h, L, S, 7. * ss)
    M2, Z2, ref, _ = view(Cam(eye * [1, 1, -1], look * [1, 1, -1], mm), w, h, L, S, 7. * ss); ref = ref[::-1]
    # a Cam pointed down from below the water is the mirror; the page is turned over and cut into ripples
    j, i = np.mgrid[:h, :w].astype(np.float32); sy = (h / 2 - j - .5) / w; dz = C[5] * C[12] + C[11] * sy; dy = C[4] * C[12] + C[10] * sy
    tw = np.where(dz < -1e-4, eye[2] / np.maximum(-dz, 1e-4), 1e9); depth = eye[1] + tw * dy; n = np.sqrt(C[12] ** 2 + sy ** 2 + ((i - w / 2) / w) ** 2); water = (dz < -1e-4) & (tw * n < Z)
    X = eye[0] + tw * (C[6] * (i - w / 2) / w + C[3] * C[12]); rip = np.sin(depth * 9 + .8 * np.sin(X * 1.3 + depth)) + .6 * np.sin(depth * 23 + X * .7)
    ring = np.hypot(X - .35, (depth - 6.6) * .6); rip += 1.2 * np.sin(ring * 13) * np.exp(-np.maximum(ring - 1., 0) / 1.2)
    fall = np.clip(1.6 / np.maximum(depth, .3), .04, 1.2); r2 = cv2.remap(ref, i + rip.astype(np.float32) * 9 * ss * fall.astype(np.float32), j + rip.astype(np.float32) * 3 * ss * fall.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    void = (rip > .62 + .25 * np.sin(X * .9 + depth * 2.1)); r2[void] = burin.LIN[0]; img = np.where(water[..., None], r2, img).astype(np.float32)
    Path(out).parent.mkdir(exist_ok=True, parents=True); press.save(out, burin.down(img, ss))
if __name__ == '__main__': main(*((960, 540, 1, '/tmp/claude-1000/s/972350939882/scratchpad/p.png') if '--small' in sys.argv else ()))
