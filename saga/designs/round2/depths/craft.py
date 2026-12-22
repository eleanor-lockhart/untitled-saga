"""The ship and its light. The tug is ../field/tug.py (metres, x forward); here it holds one load. Drawn small: flat registers, a lit edge, a line of dark round it."""
from well import *
from burin import box, cyl
import importlib.util
_p = HERE.parent / 'field/tug.py'; _s = importlib.util.spec_from_file_location('tug', _p); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
tug, LAMP, LOAD = _m.tug, _m.LAMP, _m.LOAD; NM = len(_m.RAMP); BOX = NM; HALF = 14.
REG = np.zeros((NM + 1, 3), np.int64)                                                      # dark, middle, light: what each material is given at this size
for _k, _v in _m.RAMP.items(): REG[_k] = (_v[1], _v[len(_v) // 2], _v[-1]) if len(_v) > 2 else (_v[0],) * 3
REG[_m.HULL] = (1, 8, 9); REG[_m.BULB] = 15; REG[_m.GLASS] = (1, 1, 2); REG[BOX] = (2, 14, 14)
LX, LY, LZ = LOAD
@njit(fastmath=True)
def craft(x, y, z):
    d, m = tug(x, y, z); b = box(x - LX, y, z - LZ, 1.7, 5.5, 1.7, .5)                          # one container, long across, a post at each end
    b = min(b, cyl(x - LX, z - LZ, y, .32, 6.7, .05)); b = max(b, -box(x - LX, abs(y) - 1.9, z - LZ, 2., .12, 2., .05))
    return (b, NM) if b < d else (d, m)
@njit(parallel=True, fastmath=True)
def _hit(C, W, O, R, sc, x0, y0, w, h, sub):
    A = np.zeros((h, w, 4), np.float32); H = C[13]
    for j in prange(h):
        for i in range(w):
            sx, sy = (x0 + (i + .5) / sub - W / 2) / W, (H / 2 - y0 - (j + .5) / sub) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n; ax, ay, az = (C[0] - O[0]) / sc, (C[1] - O[1]) / sc, (C[2] - O[2]) / sc
            ex, ey, ez = R[0, 0] * ax + R[0, 1] * ay + R[0, 2] * az, R[1, 0] * ax + R[1, 1] * ay + R[1, 2] * az, R[2, 0] * ax + R[2, 1] * ay + R[2, 2] * az
            vx, vy, vz = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz, R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz, R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
            t = max(ln(ex, ey, ez) - HALF, 0.); end = t + 2 * HALF; d = 1e9; m = 0
            for _ in range(120):
                d, m = craft(ex + vx * t, ey + vy * t, ez + vz * t)
                if d < .02: break
                t += d * .8
                if t > end: break
            if d >= .06: continue
            x, y, z = ex + vx * t, ey + vy * t, ez + vz * t; e = .03
            nx, ny, nz = craft(x + e, y, z)[0] - craft(x - e, y, z)[0], craft(x, y + e, z)[0] - craft(x, y - e, z)[0], craft(x, y, z + e)[0] - craft(x, y, z - e)[0]; n = ln(nx, ny, nz) + 1e-9; nx /= n; ny /= n; nz /= n
            A[j, i, 0] = m + 1
            for q in range(3): A[j, i, 1 + q] = R[0, q] * nx + R[1, q] * ny + R[2, q] * nz
    return A

def project(cam, p, W, H):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
class Ship:
    """pos of its middle in radii, heading, radii a metre"""
    def __init__(s, pos, fwd, sc, roll=0.):
        f = np.array(fwd, float); f /= np.linalg.norm(f); y = np.cross([0, 0, 1.], f); y /= np.linalg.norm(y); z = np.cross(f, y)
        c, q = math.cos(roll), math.sin(roll); s.R = np.array([f, y * c + z * q, z * c - y * q]); s.pos = np.array(pos, float); s.sc = sc; s.off = np.array([-1.5, 0, 0.])
    def at(s, p): return s.pos + s.sc * (np.array(p, float) @ s.R)
    @property
    def lamp(s): return s.at(LAMP)
    def draw(s, img, cam, key, edge, reg=10, ew=1.6, halo=2.6, dark=0., show=1.):
        """key: where the light is; edge: which side of the silhouette catches it on the page; dark 0..1: how far the flats have gone to black"""
        H, W = img.shape[:2]; cx, cy = project(cam, s.pos, W, H); r = HALF * s.sc * W * cam.mm / 36 / ((s.pos - cam.eye) @ cam.f) * 1.05 + 12 * W / 1920 + 3
        x0, y0 = int(cx - r), int(cy - r); w = h = int(2 * r) + 1; sub = 3; A = _hit(np.concatenate([cam.row(), [H]]), float(W), s.pos, s.R, s.sc, float(x0), float(y0), w * sub, h * sub, sub)
        I = A[..., 0].astype(int); on = I > 0; k = on.astype(np.float32); l = np.array(key, float); l /= np.linalg.norm(l); v = A[..., 1:] @ l - dark * 1.3; lev = (v > -.15).astype(int) + (v > .5)
        col = LIN[REG[np.maximum(I - 1, 0), lev]].copy(); col[on & (v < -.75)] = LIN[0]; col[~on] = LIN[0]
        e = np.array(edge, float); e /= np.linalg.norm(e); q = ew * W / 1920 * sub; sh = cv2.warpAffine(k, np.float32([[1, 0, -e[0] * q], [0, 1, e[1] * q]]), (w * sub, h * sub)); lit = (k * (1 - sh))[..., None]
        col = col * (1 - lit) + LIN[reg] * lit; z = int(halo * W / 1920 * sub); k = cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * z + 1, 2 * z + 1)))
        dn = lambda a: a.reshape(h, sub, w, sub, -1).mean((1, 3)); a = dn(k) * show; col = dn(col * k[..., None]) * show
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H); S_ = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - a[S_]) + col[S_]

def flame(img, x, y, amt=1., r=3.4, rings=2, step=5., fat=1.2):
    """the kept light: a disc, and engraved rings round it that thin as they go (pixels of a 1920 frame)"""
    H, W = img.shape[:2]; k = W / 1920; m = int((r + step * (rings + 1)) * k) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0 or amt <= 0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; d = np.hypot(ii + .5 - x, jj + .5 - y) / k; a = np.clip((r * amt - d) * k + .5, 0, 1)
    for q in range(1, rings + 1): a = np.maximum(a, np.clip((fat * (amt - (q - 1) / rings) / 2 - abs(d - r - q * step)) * k + .5, 0, 1))
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[15] * a[..., None]

@njit(parallel=True, fastmath=True)
def beam(img, Z, C, S0, A, tanh, k, n, reach, lin, near):
    """a beam seen from the side: lines ruled from the lamp, stopped by whatever Z says is there"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S0[0], C[1] - S0[1], C[2] - S0[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i] or u > reach * 14: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; D = (cx * wx + cy * wy + cz * wz) / math.sqrt(den); q = D / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / reach); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[15, h] * a
