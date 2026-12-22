"""how far each arm stays from the body along its length, and the elbow that keeps it furthest: cloth between an arm and a body needs room"""
from versions import *
def room(P, s, e, w):
    o = []
    for a, b, r0, r1 in ((s, e, .048, .037), (e, w, .038, .026)):
        for t in np.linspace(.35 if a == s else 0, 1, 12): q = P[a:a + 3] * (1 - t) + P[b:b + 3] * t; o.append(min(trunk(*q, P, 0.), hips(*q, P, .014)) - (r0 + (r1 - r0) * t))
    return min(o), int(np.argmin(o))
if __name__ == '__main__':
    for name, d in (('STAND', STAND), ('HOLD', HOLD), ('VIB2', VIB2), ('BOLD', BOLD), ('COATP', COATP)):
        for k, s, e, w in (('poler', SHR, ELR, WRR), ('polel', SHL, ELL, WRL)):
            P = bones(**d); print(name, k, 'now %.3f at %d' % room(P, s, e, w), 'elbow', P[e:e + 3].round(2), end='  best: '); best = []
            for q in dome(200): P = bones(**{**d, k: tuple(q)}); best.append((room(P, s, e, w)[0], tuple(q.round(2)), P[e:e + 3].round(2)))
            best.sort(key=lambda b: -b[0]); print('%.3f' % best[0][0], best[0][1], best[0][2])
