"""R2: close, the same moment as the end of R1. A big glove finds a small hand and shuts on it; the other small hand lets the hood down over the lamp, and there is only white."""
from rk import *
from clock import cue, FPS
import r1_set as S1, hnd as HD
SETR = {S1.WALL: ([0, 1, 2, 8, 9, 10], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 15]), S1.RIB: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15]), S1.RAIL: ([0, 0, 1, 8, 10], [0, 0, 1, 14], [0, 0, 1, 15]), S1.FLOOR: ([0, 0, 1, 2, 8, 9], [0, 0, 1, 2, 14], [0, 0, 1, 2, 14]), S1.DOOR: ([0, 1, 2, 3, 3], [0, 1, 2, 3, 14, 14], [0, 1, 2, 14, 15]), S1.PIPE: ([0, 0, 1, 2, 8], [0, 0, 1, 2, 14], [0, 0, 1, 2, 15])}
GLOVE, BARE, PALM = 160, 165, 170
CLOTHR = ([0, 0, 1, 2, 2, 8, 9], [0, 0, 1, 2, 14, 14], [0, 0, 1, 2, 14, 15]); GLOVER = {GLOVE + k: CLOTHR for k in range(5)}; GLOVER[GLOVE + HD.HN.CREASE] = HD.DARKR            # a glove: cloth all over, no nails
CAM = Cam((.31, -3.9, .98), (.31, 0, .955), 36 * 2.65 / .92)
DIR = np.array([.198, -1., .07]); DIR = DIR / np.linalg.norm(DIR)
THUMB = np.array([[98, 2, 44, 4, 2], [84, 58, 14, 6, 6], [34, 56, 14, 26, 30]], float)                    # out above the sleeve; forward, clear of it; down across the small hand
def thumb(u): return THUMB[0] * (1 - 2 * u) + THUMB[1] * 2 * u if u < .5 else THUMB[1] * (2 - 2 * u) + THUMB[2] * (2 * u - 1)
def R2(t, W, H):
    t2 = two(t); cam = CAM; tk, hd = cue('takes_hand'), cue('hooded'); G = once(('r2', W, H), lambda: stage(W, H, cam, S1.trace_r1, [0.], (-4.2, -1.0, -.01), (4.2, 1.6, 3.6))).copy()
    near, meet = sm(tk - .62, tk + .02, t2), sm(tk - .30, tk + .06, t2); shut = [sm(tk - .02 + .05 * (3 - i), tk + .28 + .05 * (3 - i), t2) for i in range(4)] + [sm(tk + .02, tk + .42, t2)]
    q = .0062 * math.sin(math.pi * min(max((t - .04) / .48, 0.), 1.)) ** .7; sh = np.array([q * math.sin(2 * math.pi * 4.4 * t), 0, .8 * q * math.sin(2 * math.pi * 4.4 * t + 1)]); lift = sm(tk + .25, tk + .9, t2)      # one shiver, twice to and fro: more in a second is over the flash limit
    c = np.array([.115, -1.25, .905]) + sh + (0, 0, .012 * lift); fs = np.array([-.86, .05, -.50]); fs = fs / np.linalg.norm(fs); ns = np.array([.10, 1., .0]); wr = c - fs * .066
    K = HD.clasp(c + (0, -.004, 0), -fs, (.06, -1, .10), 1.42); K['at'] = K['at'] + np.array([-.17, 0, .20]) * (1 - near) + (0, .10 * (1 - meet), 0); shape = HD.fingers(HD.WIDE, HD.CLASP, shut); shape['thumb'] = thumb(shut[4]); wb = K['at']
    hood = sm(hd - .55, hd + .02, t2); lamp = np.array([.600, -1.44, .800]); zc = .132 - .132 * hood; hl = lamp + (.0, .0, zc + .02); G2 = HD.HN.on_bar(hl, (0, 0, 1), (-.80, .60, 0), r=.0865, right=False)
    b = man(CR.BROAD, (-.50, -1.02, 0), 186, n=1, lamp=1, hl=(-.3, .1, .8)); s = man(CR.SHORT, (.66, -1.10, 0), 172, n=2, lamp=0, hr=(.2, .1, .8)); sleeve = wr - fs * .058
    big = lambda p: man(CR.BROAD, (-.50, -1.02, 0), 186, n=1, lamp=1, hr=(.32, .24, .74), hl=tuple(b.inv(p)), el=(-.7, -.8, 0), look=(20, -8)); e = big(wb); e = e.w(e.P[19:22]) - wb; b = big(wb + e / np.linalg.norm(e) * .052)      # the sleeve runs in the middle of the glove's cuff
    s = man(CR.SHORT, (.66, -1.10, 0), 172, n=2, lamp=0, hr=tuple(s.inv(sleeve)), hl=tuple(s.inv(G2['at']) + (0, 0, .03)), er=(.7, -.7, -.3), el=(-.9, -.4, -.4), look=(-8, 4)); B = [b, s]
    page(G, cam, B); G.M[(G.M == 56) & np.kron(G.O == 2, np.ones((2, 2), bool))] = 52; put_lamp(G, cam, lamp, 1.1, hood, owner=60)      # 56: the plain mitten of the outline. There is a real hand here, so the mitten is only the end of the sleeve (52)
    HD.put_hand(G, cam, GLOVE, 1, cuff=.070, **{**K, 'shape': shape}, wrap=1., thick=1.28, fore=b.w(b.P[19:22]) - wb, forelen=.055); G.M[(G.M >= GLOVE) & (G.M < GLOVE + 5)] = GLOVE + HD.HN.CLOTH
    HD.put_hand(G, cam, BARE, 3, cuff=.043, at=wr, f=fs, n=ns, right=True, scale=.95, shape=HD.HN.blend(HD.SMALL, HD.HELD, lift), fore=s.w(s.P[16:19]) - wr, forelen=.12)
    HD.put_hand(G, cam, PALM, 4, **G2, scale=1., fore=s.w(s.P[19:22]) - G2['at'], forelen=.12)
    lamps = [flame(lamp, 1.25, .52, hood=hood), flame(b.lamp, .6, .4), wash(hl + (-.30, -.42, .30), .62, .46, only=4, wrap=.0), wash(hl + (-.10, -.30, -.34), .55 * (1 - hood), .36, E_, only=4, wrap=.0)]
    caps = np.array([q for x in B for q in x.caps], float); hands = [[*K['at'], *(K['at'] + np.asarray(K['f']) * .11 * 1.42), .055, .050, 1], [*wr, *(wr + fs * .10), .030, .028, 3]]
    def over(L): S1.bars(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, DIR, 0.43, .62, 1.05, np.vstack([caps, np.array(hands, float)]), L, 0)
    return finish(G, cam, B, lamps, {**SETR, **HD.ramps(GLOVE), **GLOVER, **HD.ramps(BARE), **HD.ramps(PALM)}, amb=.09, rimk=1.2, over=over, caps=hands, blur=.5, core=.86)
R2.on = 1
