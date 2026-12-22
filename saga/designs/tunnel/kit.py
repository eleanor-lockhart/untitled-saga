"""What the four tunnels share: the ship, its lamp and beam, an engraver whose line may widen toward us, the loop.
Camera convention is burin's: x right, y away, z up. Every tunnel is frame(p, W, H) with p = 0..1 round the loop."""
import sys, os, math, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'saga'))
os.environ.setdefault('NUMBA_NUM_THREADS', '14')
import numpy as np, cv2
from numba import njit, prange
import burin
from burin import Cam, ln, clamp, box, cyl, LIN, SRGB, h2, J
OUT = ROOT / 'out/designs'
TAU = 2 * math.pi
def sn(p, k=1, a=0.): return math.sin(TAU * (k * p + a))

# ------------------------------------------------------------------ the engraver (burin.engrave, with a pitch per point)
@njit(parallel=True, fastmath=True)
def cut(M, T, F, K, ramps, nr, P, gap, lin):
    """M material, T tone 0..1, F phase in lines, K register of the last step (-1: its own), P pitch in samples"""
    H, W = M.shape; out = np.zeros((H, W, 3), np.float32)
    for j in prange(H):
        for i in range(W):
            m = M[j, i]
            if m < 0:
                for c in range(3): out[j, i, c] = lin[0, c]
                continue
            n = nr[m]; f = F[j, i]; gx = 1e9; gy = 1e9
            if i > 0 and M[j, i - 1] == m: gx = abs(f - F[j, i - 1])
            if i < W - 1 and M[j, i + 1] == m: gx = min(gx, abs(f - F[j, i + 1]))
            if j > 0 and M[j - 1, i] == m: gy = abs(f - F[j - 1, i])
            if j < H - 1 and M[j + 1, i] == m: gy = min(gy, abs(f - F[j + 1, i]))
            if gx > 1e8: gx = 0.
            if gy > 1e8: gy = 0.
            g = math.sqrt(gx * gx + gy * gy) + 1e-7
            u = clamp(T[j, i], 0., .9999) * (n - 1); k = int(u); u -= k
            u = clamp((u - gap) / (1 - 2 * gap), 0., 1.)
            lo = ramps[m, k]; hi = ramps[m, k + 1]
            if K[j, i] >= 0 and k == n - 2: hi = K[j, i]
            if u <= 0: a = 0.
            elif u >= 1: a = 1.
            else:
                lv = math.log2(g * P[j, i]); o = math.floor(lv); fr = lv - o; s = f / 2.0 ** o * .5
                r = s - math.floor(s); px = g / 2.0 ** o * .5
                wide = min(u * .25 * (1 + fr), .5); thin = u * .25 * (1 - fr)
                a1 = clamp((wide - min(r, 1 - r)) / px + .5, 0., 1.); a2 = clamp((thin - abs(r - .5)) / px + .5, 0., 1.) if thin > .15 * px else 0.
                a = max(a1, a2)
                if px > .45: a = u
            for c in range(3): out[j, i, c] = lin[lo, c] * (1 - a) + lin[hi, c] * a
    return out

# ------------------------------------------------------------------ the ship, in metres: x forward, y across, z up; 112 long
LEN = 112.; LAMP = (53.0, 0., 12.5)
@njit(**J)
def ship(x, y, z):
    d = 1e9
    if x < 38:                                                                 # six bays of eight boxes round the spine, a collar at every joint
        d = cyl(z, y, x + 9, 1.1, 47, .1)
        q = x + 56.; i = min(max(math.floor(q / 15.), 0.), 5.); u = q - i * 15. - 7.5
        b = box(u, y, z, 5.3, 4.6, 4.6, .15)
        if i == 1: b = max(b, -box(u, y - 3.6, z - 4.5, 7., 2., 3., .1))        # somebody has already been paid for these
        if i == 4: b = max(b, -box(u, y, z - 4.4, 7., 6., 3., .1))
        d = min(d, b)
        for k in (0., 15.): d = min(d, max(cyl(z, y, u + 7.5 - k, 4.4, .45, .1), -box(u + 7.5 - k, y, z, 2., 2., 2., .1)))
    c = cyl(z, y, x - 37, 1.6, 5, .1)                                           # the drawbar
    t = box(x - 47, y, z - .5, 8., 6.6, 6., 1.8); t = max(t, (x - 47) * .75 + abs(z - .5) * .66 - 8.4)   # blunt nose
    e = min(box(x - 42, abs(y) - 7.6, z + 1.5, 5.4, 2.0, 2.8, .8), box(x - 44, y, z - 7.6, 3.2, 3.6, 2.2, .4))  # engines, wheelhouse
    m = box(x - 52.4, y, z - 8.5, .5, .5, 4., .1)                               # the lamp's mast
    return min(d, min(c, min(t, min(e, m))))

@njit(parallel=True, fastmath=True)
def _hit(C, W, O, R, sc, x0, y0, w, h, sub):
    """mask and normal of the ship over a window of the picture; R rows: the ship's x, y, z axes in the world; sc world units a metre"""
    A = np.zeros((h, w, 4), np.float32); H = C[13]
    for j in prange(h):
        for i in range(w):
            px, py = x0 + (i + .5) / sub, y0 + (j + .5) / sub; sx, sy = (px - W / 2) / W, (H / 2 - py) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy
            n = ln(dx, dy, dz); dx /= n; dy /= n; dz /= n
            ax, ay, az = (C[0] - O[0]) / sc, (C[1] - O[1]) / sc, (C[2] - O[2]) / sc
            ex, ey, ez = R[0, 0] * ax + R[0, 1] * ay + R[0, 2] * az, R[1, 0] * ax + R[1, 1] * ay + R[1, 2] * az, R[2, 0] * ax + R[2, 1] * ay + R[2, 2] * az
            vx, vy, vz = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz, R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz, R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
            t = max(ln(ex, ey, ez) - 64, 0.); end = t + 130
            for _ in range(90):
                d = ship(ex + vx * t, ey + vy * t, ez + vz * t)
                if d < .04: break
                t += d * .9
                if t > end: break
            if d >= .12: continue
            x, y, z = ex + vx * t, ey + vy * t, ez + vz * t; e = .05
            nx, ny, nz = ship(x + e, y, z) - ship(x - e, y, z), ship(x, y + e, z) - ship(x, y - e, z), ship(x, y, z + e) - ship(x, y, z - e); n = ln(nx, ny, nz) + 1e-9
            A[j, i, 0] = 1 + (min(max(math.floor((x + 56) / 15.), 0.), 5.) if x < 34 and max(abs(y), abs(z)) > 4.4 else 6.); nx /= n; ny /= n; nz /= n
            for q in range(3): A[j, i, 1 + q] = R[0, q] * nx + R[1, q] * ny + R[2, q] * nz
    return A

def project(cam, p, W, H):
    v = np.array(p, float) - cam.eye; d = v @ cam.f; f = W * cam.mm / 36; return W / 2 + f * (v @ cam.r) / d, H / 2 - f * (v @ cam.u) / d
class Ship:
    """pos of its middle, heading, and world units a metre"""
    def __init__(s, pos, fwd, sc, roll=0., up=(0, 0, 1)):
        f = np.array(fwd, float); f /= np.linalg.norm(f); y = np.cross(np.array(up, float), f); y /= np.linalg.norm(y); z = np.cross(f, y)
        c, q = math.cos(roll), math.sin(roll); s.R = np.array([f, y * c + z * q, z * c - y * q]); s.pos = np.array(pos, float); s.sc = sc
    def at(s, p): return s.pos + s.sc * (np.array(p, float) @ s.R)
    @property
    def lamp(s): return s.at(LAMP)
    def draw(s, img, cam, edge=(-.6, .8), ew=1.6, reg=10, key=None, faces=(8, 14, 8, 9, 14, 8, 8), body=0, thr=.55, halo=0., fill=None, dim=2):
        """edge: which side of the silhouette is lit, on the page (x right, y up); ew its width in pixels of a 1920 frame"""
        H, W = img.shape[:2]; c = [project(cam, s.at((a, b, d)), W, H) for a in (-57, 57) for b in (-9, 9) for d in (-7, 13)]
        xs, ys = [q[0] for q in c], [q[1] for q in c]; m = 12 * W // 1920 + 4; x0, y0 = int(min(xs)) - m, int(min(ys)) - m; w, h = int(max(xs)) + m - x0, int(max(ys)) + m - y0
        sub = 3; C = np.concatenate([cam.row(), [H]]); A = _hit(C, float(W), s.pos, s.R, s.sc, float(x0), float(y0), w * sub, h * sub, sub)
        I = A[..., 0]; k = (I > 0).astype(np.float32); e = np.array(edge, float); e /= np.linalg.norm(e); q = ew * W / 1920 * sub
        sh = cv2.warpAffine(k, np.float32([[1, 0, -e[0] * q], [0, 1, e[1] * q]]), (w * sub, h * sub)); lit = k * (1 - sh)
        col = np.zeros((h * sub, w * sub, 3), np.float32) + LIN[body]
        if key is not None:
            l = np.array(key, float); l /= np.linalg.norm(l); f = (A[..., 1:] @ l > thr) & (k > 0); col[f] = LIN[np.array(faces)[I[f].astype(int) - 1]]
        if fill is not None:                                                     # what the dark side is given so that it is still there
            l = np.array(fill, float); l /= np.linalg.norm(l); col[(A[..., 1:] @ l > .5) & (k > 0) & ~f] = LIN[dim]
        col = col * (1 - lit[..., None]) + LIN[reg] * lit[..., None]
        if halo:                                                                 # a line of dark left round it, as an engraver would
            r = int(halo * W / 1920 * sub); q = cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))); col[k == 0] = LIN[0]; k = q
        dn = lambda a: a.reshape(h, sub, w, sub, -1).mean((1, 3)); a = dn(k); col = dn(col * k[..., None])
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if X1 > X0 and Y1 > Y0:
            S = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - a[S]) + col[S]
        return max(xs) - min(xs)

def lamp(img, x, y, r=3.4, rings=3, step=6., fat=1.5, reg=15):
    """the kept light: a disc, and engraved rings round it that thin as they go (sizes in pixels of a 1920 frame)"""
    H, W = img.shape[:2]; k = W / 1920; m = int((r + step * (rings + 1)) * k) + 2; x0, x1, y0, y1 = max(int(x) - m, 0), min(int(x) + m, W), max(int(y) - m, 0), min(int(y) + m, H)
    if x1 <= x0 or y1 <= y0: return
    jj, ii = np.mgrid[y0:y1, x0:x1]; d = np.hypot(ii + .5 - x, jj + .5 - y) / k; a = np.clip((r - d) * k + .5, 0, 1)
    for q in range(1, rings + 1): a = np.maximum(a, np.clip((fat * (1 - (q - 1) / rings) / 2 - abs(d - r - q * step)) * k + .5, 0, 1))
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + LIN[reg] * a[..., None]

@njit(parallel=True, fastmath=True)
def beam(img, Z, C, S, A, tanh, k, n, reach, lin, reg, near, H0):
    """burin.shaft with its own reach: a beam seen from the side, lines ruled from the lamp, stopped by whatever Z says is there"""
    H, W = Z.shape
    for j in prange(H):
        for i in range(W):
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W; vx, vy, vz = C[3] * C[12] + C[6] * sx + C[9] * sy, C[4] * C[12] + C[7] * sx + C[10] * sy, C[5] * C[12] + C[8] * sx + C[11] * sy
            q = ln(vx, vy, vz); dx, dy, dz = vx / q, vy / q, vz / q; wx, wy, wz = C[0] - S[0], C[1] - S[1], C[2] - S[2]
            b = dx * A[0] + dy * A[1] + dz * A[2]; d0 = dx * wx + dy * wy + dz * wz; e = A[0] * wx + A[1] * wy + A[2] * wz; den = 1 - b * b
            if den < 1e-6: continue
            t = (b * e - d0) / den; u = (e - b * d0) / den
            if u <= near or t <= 0 or t > Z[j, i] or u > reach * 6: continue
            cx, cy, cz = dy * A[2] - dz * A[1], dz * A[0] - dx * A[2], dx * A[1] - dy * A[0]; D = (cx * wx + cy * wy + cz * wz) / math.sqrt(den); q = D / (u * tanh)
            if abs(q) >= 1: continue
            c = k * math.sqrt(1 - q * q) * math.exp(-u / reach); f = (math.asin(q) / math.pi + .5) * n; r = abs(f - math.floor(f) - .5); px = n * (t / (C[12] * W)) / (u * tanh * 3.14) + 1e-9
            a = clamp((c * .5 - r) / px + .5, 0., 1.) if px < .5 else c
            for h in range(3): img[j, i, h] = img[j, i, h] * (1 - a) + lin[reg, h] * a

def shine(img, Z, cam, s, aim, half=5., k=.5, n=9, reach=1., near=0.):
    a = np.array(aim, float); a /= np.linalg.norm(a); beam(img, Z, cam.row(), s.lamp, a, math.tan(math.radians(half)), k, n, reach, LIN, 15, near, 0.)

# ------------------------------------------------------------------ the loop
def finish(img, ss): return burin.down(img, ss)
def save(path, img): cv2.imwrite(str(path), img[..., ::-1])
def main(frame, name, N, best, crf=20):
    """still | loop | look p [w] | strip a b n [w] : see NOTES.md"""
    a = sys.argv[1:] or ['still']; tmp = pathlib.Path(os.environ.get('TUN_TMP', 'out/designs/wip')); tmp.mkdir(parents=True, exist_ok=True)
    if a[0] == 'still': save(OUT / f'{name}.png', finish(frame(best / N, 3840, 2160), 2))
    elif a[0] == 'look':
        w = int(a[2]) if len(a) > 2 else 1280; im = finish(frame(float(a[1]) / N, w * 2, w * 9 // 8), 2); save(tmp / f'{name}_look.png', im); th = cv2.resize(im, (200, 112), interpolation=cv2.INTER_AREA); save(tmp / f'{name}_200.png', cv2.resize(th, (800, 448), interpolation=cv2.INTER_NEAREST))
    elif a[0] == 'strip':                                                        # frames a, a+b, ... n of them
        s, b, n = int(a[1]), int(a[2]), int(a[3]); w = int(a[4]) if len(a) > 4 else 640; c = 3
        fr = [finish(frame(((s + b * i) % N) / N, w * 2, w * 9 // 8), 2) for i in range(n)]
        while len(fr) % c: fr.append(fr[-1] * 0)
        save(tmp / f'{name}_strip.png', np.vstack([np.hstack(fr[i:i + c]) for i in range(0, len(fr), c)]))
    elif a[0] == 'loop':
        out = OUT / f'{name}.mp4'
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', '24', '-i', '-', '-an', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'veryslow', '-tune', 'animation',
                              '-crf', str(a[1] if len(a) > 1 else crf), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
        prev = first = None; ds = []; lum = []
        for i in range(N):
            im = finish(frame(i / N, 2560, 1440), 2); p.stdin.write(im.tobytes()); g = im.astype(np.int16); lum.append(cv2.resize(im, (16, 9), interpolation=cv2.INTER_AREA).mean(2))
            if prev is not None: ds.append(float(abs(g - prev).mean()))
            else: first = g
            prev = g
        p.stdin.close(); p.wait(); seam = float(abs(first - prev).mean()); lum = np.array(lum)
        print(f'{name}: {N} frames, {out.stat().st_size / 1e6:.2f} MB, step mean {np.mean(ds):.2f} max {np.max(ds):.2f}, seam {seam:.2f}, largest half-second change of a 1/144 block {max(abs(lum[(i + 12) % N] - lum[i]).max() for i in range(N)):.0f}/255')
