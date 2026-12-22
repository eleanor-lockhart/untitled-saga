"""the figure in plain grey from four sides, no engraving: is the cloth right?   look.py NAME"""
import importlib
from people import *
if __name__ == '__main__':
    mod, name = sys.argv[1].split(':'); v = getattr(importlib.import_module(mod), name); P, m, _ = assemble(v); P = fit(v, P, m); P[OPT + 1] = 1; mesh = pack([m]); ims = []; W, H = 400, 640; azs = [float(a) for a in sys.argv[2:]] or [30, -40, 90, 180]
    for az in azs:
        at = V(*v.get('at', (0, 0, .945))); cam = Cam(eye(V(at[0], at[1], .95), az, 7.5, 0), at, .9 * H / W * 7.5 / v.get('high', 1.9) * 36); M, L, F, Z, N = panel(v, P, mesh, cam, W, H, 2, az, (-.6, -.7, .6), (.9, .2, 0), raw=True, n=(8, 4))
        g = np.clip((L[..., 0] * .25 + L[..., 1] * .75 + L[..., 2] * .15) * L[..., 4], 0, 1) ** .7; c = np.stack([g, g, g], -1); c[M == CLO + SLEEVEL] *= (.3, .7, 1); c[(M >= 50) & (M < 60)] *= (1, .6, .5); c[M < 0] = .25; ims.append(cv2.resize((c * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(ROOT / 'out/designs2/wip/anarchist/look.png'), np.hstack(ims))
