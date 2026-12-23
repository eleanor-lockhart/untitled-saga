"""bore.look (saga/shift/tunnel/bore.py) copied on 23 December 2026, with one line more: where HID is true nothing is computed, because something else stands there. It halves the time of S0 and D0. See `view` in outside.py. Do not edit: change it there and copy it again."""
import math
import numpy as np
from numba import njit, prange
from burin import ln, clamp, h2, vn, LIN, J
from bore import N, RIN, S, TAU, TH, block, edge, hoop_hit, rn, step, wound
@njit(parallel=True, fastmath=True, cache=True)
def look(H, W, C, R, V, Lt, Hp, Sc, HID):
    """every ray: the nearest of the rings of the wall, the hoops and the black. V: 0 depth at the eye, 1 depth gained a radius, 2 the black's distance (0: none), 3 its radius, 4-5 its middle, 6 rings a frame, 7 turn of the light,
    8 the least of it that gets everywhere, 9 lines, 10-11 how the burning falls off and its strength, 12 haze, 13 the deepest colour that can be seen, 14 odd, 15 calm, 16 bright, 17 where the light comes from (angle)"""
    M = np.full((H, W), -1, np.int16); T = np.zeros((H, W), np.float32); F = np.zeros((H, W), np.float32); K = np.zeros((H, W), np.float32); G = np.full((H, W), 15, np.int16); Z = np.full((H, W), 1e9, np.float32)
    P = np.ones((H, W), np.float32); D = np.zeros((H, W), np.float32); Q = np.zeros((H, W), np.float32); B = np.zeros((H, W), np.float32)
    n = R.shape[0]; nh = Hp.shape[0]; ns = Sc.shape[0]; foc = C[12] * W; i0 = 0
    while i0 < n - 1 and R[i0, 0] + R[i0, 14] < C[1]: i0 += 1
    for j in prange(H):
        for i in range(W):
            if HID[j, i]: continue
            sx, sy = (i + .5 - W / 2) / W, (H / 2 - j - .5) / W
            dx = C[3] * C[12] + C[6] * sx + C[9] * sy; dy = C[4] * C[12] + C[7] * sx + C[10] * sy; dz = C[5] * C[12] + C[8] * sx + C[11] * sy; g = ln(dx, dy, dz); dx /= g; dy /= g; dz /= g; zc = 1 / g * C[12]   # zc: how much of a step goes straight ahead
            # ---- hoops first: whatever they leave is the wall's
            th_ = 1e9; hk = -1; hf = -1; ha = 0.; hl = 0.
            for k in range(nh):
                t, fc, a, al = hoop_hit(Hp, k, C[0], C[1], C[2], dx, dy, dz, th_)
                if fc >= 0 and t < th_: th_ = t; hk = k; hf = fc; ha = a; hl = al
            # ---- the wall
            tb = 1e9
            if V[2] > 0 and dy > 1e-6:
                t = (V[2] - C[1]) / dy; u, v = C[0] + dx * t - V[4], C[2] + dz * t - V[5]
                if t > 0 and u * u + v * v < V[3] ** 2: tb = t
            tw = 1e9; wk = -1; face = 0; th = 0.; w = 0.; up = 0.; rho = 1.; b = 0; f = 0.; up1 = dy >= 0; k = i0 if up1 else min(i0 + 1, n - 1); q2 = dx * dx + dz * dz
            while 0 <= k < n:
                tx, tz = R[k, 3], R[k, 4]; den = dy - tx * dx - tz * dz
                if abs(den) < 1e-7: den = 1e-7 if up1 else -1e-7
                e0 = (R[k, 0] + tx * (C[0] - R[k, 1]) + tz * (C[2] - R[k, 2]) - C[1]) / den; e1 = e0 + R[k, 14] / den; ta, tz_ = min(e0, e1), max(e0, e1)
                if ta > tb or ta > th_: break
                if tz_ <= 0: k += 1 if up1 else -1; continue
                pu, pv = C[0] - R[k, 1], C[2] - R[k, 2]; t0 = max(ta, 0.); u, v = pu + dx * t0, pv + dz * t0; r2 = u * u + v * v; up = 0.
                if ta > 0 and r2 > RIN * RIN:                                                       # the face
                    rho = math.sqrt(r2); th = math.atan2(v, u); e, b, f = edge(th, R, k); w = rho - e; d = V[0] + V[1] * ta + R[k, 6]
                    if w < 0 and R[k, 9] > 0 and w > -R[k, 9] * 1.1: up = R[k, 9] * block(f, b, R[k, 7], d)
                    if w + up >= 0: tw = ta; wk = k; face = 0; break
                if q2 > 1e-12:                                                                      # the edge turned to the middle
                    bb = pu * dx + pv * dz; e = 1.; t = 0.
                    for _ in range(3):
                        cc = pu * pu + pv * pv - e * e; q = bb * bb - q2 * cc
                        if q < 0: q = 0.
                        t = (-bb + math.sqrt(q)) / q2; u, v = pu + dx * t, pv + dz * t; th = math.atan2(v, u); e, b, f = edge(th, R, k)
                    if t <= tz_ and t > 1e-4: tw = max(t, t0); wk = k; face = 1; rho = e; w = clamp((tw - e0) / (e1 - e0), 0., 1.); break
                k += 1 if up1 else -1
            if tb < tw and tb < th_: M[j, i] = -2; Z[j, i] = tb; continue
            if wk < 0 and hk < 0: continue
            hoopy = th_ < tw; t = th_ if hoopy else tw; x, y, z = C[0] + dx * t, C[1] + dy * t, C[2] + dz * t; px = t / foc / zc if zc > 0 else t / foc
            far_ = abs(y - C[1]) if not hoopy else t
            if hoopy:
                # the light is the place's own: take it from the nearest ring of the wall
                m = min(max(int((y - R[0, 0]) / S), 0), n - 1); th = math.atan2(z - R[m, 2], x - R[m, 1]); d = V[0] + V[1] * t + Hp[hk, 17]
            else: d = V[0] + V[1] * (t if hoopy else max(far_, t * .8)) + R[wk, 6]
            far = step(d, .62, .98); arm = .5 + .5 * math.cos(th - V[17] + V[7] + (.55 + .35 * far) * far_); arm = V[8] + (1 - V[8]) * arm
            glow = math.exp(-max(V[2] - y, 0.) * V[10]) * V[11] if V[2] > 0 else math.exp(-max(6. - t, 0.) * V[10]) * V[11]; fog = math.exp(-max(t - 1.4, 0.) * V[12])
            spw = V[6] * S * math.sqrt(max(1 - dy * dy, 0.)) / t * C[12]                               # how far the wall moves on the page in one frame, in widths of the picture
            litf = (1.35 - .06 * step(d, .15, .4) - 1.0 * step(d, .55, 1.)) * (.40 - .34 * far + (.66 + .20 * far) * arm) * fog + .20 * glow * arm
            liti = (.20 + .22 * step(d, .1, .5) + .30 * step(d, .5, 1.)) * ((.45 + .6 * (1 - arm)) * (1 - far) + (.04 + .92 * arm) * far) * (fog * .8 + .2) + glow * ((.36 + .46 * arm) * (1 - far) + (.03 + .85 * arm) * far)
            nx = ny = nz = 0.; bent = 1.
            if hoopy:
                sd = Hp[hk, 15]; ro = Hp[hk, 13] if hf == 2 else Hp[hk, 12]; nb = Hp[hk, 19]; a = (ha - Hp[hk, 16]) / TAU * nb; b = math.floor(a); f = a - b - .5; b = int(b % nb); cu, cv = math.cos(ha), math.sin(ha)
                ex, ey, ez = cu * Hp[hk, 6] + cv * Hp[hk, 9], cu * Hp[hk, 7] + cv * Hp[hk, 10], cu * Hp[hk, 8] + cv * Hp[hk, 11]
                if hf == 0:
                    qx, qy, qz = x - Hp[hk, 0], y - Hp[hk, 1], z - Hp[hk, 2]; rho = ln(qx, qy, qz); nx, ny, nz = hl * Hp[hk, 3], hl * Hp[hk, 4], hl * Hp[hk, 5]; w = abs(rho - Hp[hk, 12]); tone = litf * (.06 + math.exp(-w / (S * .6))); ph = rho * V[9]; arc = rho
                    if Hp[hk, 12] <= 0: tone = litf * .8
                else:
                    sg = 1. if hf == 2 else -1.; nx, ny, nz = sg * ex, sg * ey, sg * ez; w = .5 + .5 * hl; ph = w * TH * V[9] * Hp[hk, 14] * 2 / TH; arc = ro
                    m = min(max(int((y - R[0, 0]) / S), 0), n - 1); qx, qz = R[m, 1] - x, R[m, 2] - z; q = math.sqrt(qx * qx + qz * qz) + 1e-9; fac = clamp((nx * qx + nz * qz) / q, 0., 1.); tone = liti * (.35 + .75 * fac) * (.80 + .3 * w)
                    if hf == 2: tone += litf * .35 * max(-ny * (1. if dy >= 0 else -1.), 0.)
                if hf == 0 and Hp[hk, 24] > 0: tone *= Hp[hk, 24]
                tone = (tone * (1 - Hp[hk, 22]) + Hp[hk, 22]) * Hp[hk, 18] * (1. + .07 * (h2(b // 12, sd + 23) - .5) + .30 * (rn(ha, 5., sd) * .6 + rn(ha, 17., sd) * .4 - .5))
                if Hp[hk, 21] > 0: tone *= 1 - Hp[hk, 21]
                M[j, i] = (int(sd) % 4000) * 4 + (0 if hf == 0 else 2)
            else:
                sd = R[wk, 7]; arc = rho
                if face == 0:
                    tone = litf * (.06 + 1.0 * math.exp(-max(w, 0.) / (S * (.60 + .25 * step(d, .2, .45))))); ph = (rho - 1 + (up if w < 0 else 0.)) * V[9] + 1.5 * h2(b // 12, sd + 5) * step(d, .1, .6); ny = -1. if dy >= 0 else 1.
                    if w < 0: q = step(d, .2, .5); tone *= 1 - q * (.10 + .34 * h2(b, sd + 41)); ph = rho * V[9]
                else: tone = liti * (.80 + .3 * w) if R[wk, 14] < TH * 1.5 else min(liti * (.80 + .3 * w) + .80 * litf * math.exp(-w * R[wk, 14] / .085), .79); ph = w * R[wk, 14] * V[9]; nx, nz = -math.cos(th), -math.sin(th)
                tone *= R[wk, 10] * (1. + .07 * (h2(b // 12, sd + 23) - .5) + (.10 + .30 * step(d, .15, .5) - .22 * step(d, .75, 1.)) * (rn(th, 5., sd) * .6 + rn(th, 17., sd) * .4 - .5))
                if R[wk, 14] > TH * 1.5 and face == 1: tone = min(tone, .76)
                if R[wk, 12] < 4: a = th - R[wk, 13]; a -= TAU * math.floor(a / TAU + .5); tone *= step(R[wk, 12] - abs(a), 0., .55)
                if V[14] > 0 and face == 1: Q[j, i] = V[14] * step(d, .50, .58) * step(-d, -.84, -.74) * (.25 + .75 * arm)
                M[j, i] = (int(sd) % 4000) * 4 + face
            tone *= V[16]
            # ---- old wounds: the wall's own lines are drawn toward the cuts, and what has healed stands a little proud
            mark = 0.; hx = 0.; hy = 0.; jt = 1e9; drawn = 0.
            if face == 1 and not hoopy: jt = w * R[wk, 14] - R[wk, 15] if R[wk, 15] > 0 else 1e9
            if ns > 0 and not hoopy:
                for k in range(ns):
                    rs = Sc[k, 2]; a0 = (y - Sc[k, 0]) / rs; b0 = th - Sc[k, 1]; b0 -= TAU * math.floor(b0 / TAU + .5); b0 *= rho / rs
                    if a0 * a0 + b0 * b0 > 3.2 or (face == 0 and w > .05): continue
                    e = max(.02, px / rs); h0, a, mark, drawn = wound(a0, b0, Sc, k, px / rs + 1e-9); h1, a1, q, u = wound(a0 + e, b0, Sc, k, 1.); h2_, a2, q, u = wound(a0, b0 + e, Sc, k, 1.); drawn *= rs; hx = (h1 - h0) / e; hy = (h2_ - h0) / e
                    ph += V[9] * rs * (h0 - a); jt += rs * (h0 - a); q = math.sqrt((1 + hx - (a1 - a) / e) ** 2 + .5 * (hy - (a2 - a) / e) ** 2); bent = clamp(q, .4, 2.5)
                    tone = min(tone * clamp(1 + .5 * hx, .5, 1.4), max(tone, .77)) * (1 - .5 * mark); break
            # ---- the joint between two blocks: some are tight, some have opened
            if jt < 1e8 and jt > 0: b = (b + 77) % N; ph += .5
            q = h2(b, sd + 31); gap = (.5 - f) * TAU / N * (arc if not hoopy else 1.) + drawn; wide = .0010 + .012 * max(q - .85, 0.) if q > .72 else -1.; seam = (gap < wide and gap > -.004 and TAU / N / px > 9) or abs(jt) < .0036
            if seam: tone *= .3
            # ---- the lights that people and other things carry
            for k in range(Lt.shape[0]):
                if Lt[k, 8] <= 0: continue
                lx, ly, lz = Lt[k, 0] - x, Lt[k, 1] - y, Lt[k, 2] - z; q = ln(lx, ly, lz) + 1e-9; lx /= q; ly /= q; lz /= q
                if Lt[k, 12] > 0:                                                                            # a spot that lies along the wall: 3-5 its middle, 6 its reach along the way, 7 round it, 13 the angle it is at
                    cu, cv = math.cos(Lt[k, 13]), math.sin(Lt[k, 13]); e = -(lx * cu + lz * cv)
                    if e < .02: continue
                    e = ((Lt[k, 3] - Lt[k, 0]) * cu + (Lt[k, 5] - Lt[k, 2]) * cv) / e; a = (Lt[k, 1] - ly * e - Lt[k, 4]) / Lt[k, 6]; e = ((Lt[k, 2] - lz * e - Lt[k, 5]) * cu - (Lt[k, 0] - lx * e - Lt[k, 3]) * cv) / Lt[k, 7]; a = 1 - step(math.sqrt(a * a + e * e), .25, 1.)
                else: co = -(lx * Lt[k, 3] + ly * Lt[k, 4] + lz * Lt[k, 5]); a = step(co, Lt[k, 6], Lt[k, 7]) if Lt[k, 6] > -1 else 1.
                if a <= 0: continue
                nl = nx * lx + ny * ly + nz * lz
                if not hoopy and face == 0 and w > .004:                                                    # deep in the gap between two rings the nearer one stands in the way
                    m = wk - 1 if Lt[k, 1] < y else wk + 1
                    if 0 <= m < n:
                        a = R[m, 0] + (R[m, 14] if Lt[k, 1] < y else 0.)
                        if (a - y) * (a - Lt[k, 1]) < 0:
                            a = (a - y) / (Lt[k, 1] - y); u, v = x + a * (Lt[k, 0] - x) - R[m, 1], z + a * (Lt[k, 2] - z) - R[m, 2]
                            if u * u + v * v > 1.: continue
                if nl <= 0 and Lt[k, 11] + Lt[k, 12] > 0: continue
                lam = Lt[k, 8] * a / (1 + (q / Lt[k, 9]) ** 2) * (1 - Lt[k, 11] + Lt[k, 11] * max(nl, 0.))
                if Lt[k, 12] > 0:                                                                            # what of it a surface takes depends on how it leans
                    e = -math.sin(th) * lx + math.cos(th) * lz; e = -(hx * ly + hy * e) / (math.sqrt(ly * ly + e * e) + .12) if not hoopy else 0.
                    lam = a * clamp(.78 * Lt[k, 8] + Lt[k, 12] * e * (1. if e > 0 else 1.6), 0., 1.) * (1. if face == 1 or hoopy else step(nl, .08, .5))
                    if mark > 0: tone *= 1 - mark * min(lam * 2 + a, 1.)
                if lam < .04: continue
                hid = False
                for m in range(nh):
                    if m == hk and hoopy: continue
                    if hoop_hit(Hp, m, x, y, z, lx, ly, lz, q - .004)[1] >= 0: hid = True; break
                if hid: continue
                if seam: lam *= .3
                lam *= 1 - mark
                if lam > K[j, i]: K[j, i] = min(lam, 1.); G[j, i] = int(Lt[k, 10]) + (100 if Lt[k, 12] > 0 else 0)
            T[j, i] = max(tone, 0.); F[j, i] = ph; Z[j, i] = t; D[j, i] = min(d, V[13]); P[j, i] = (1 + .35 * spw * 1280 + .8 * math.exp(-((t - .9) / .9) ** 2)) / bent; B[j, i] = step(spw * V[15] * .5, .0026, .0050)
    return M, T, F, K, G, Z, P, D, Q, B

