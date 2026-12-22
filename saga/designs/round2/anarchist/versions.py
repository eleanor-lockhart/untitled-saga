"""Four versions of one person. versions.py 1 [--small] [--body|--head]"""
from people import *
STAND = dict(pc=(-.075, -.045, .966), pel=(14, -10, -12), che=(-8, 15, 10), neck=(0, 27, -4), look=(18, 1, -6), footr=(-.050, .03, .105), footl=(.205, -.11, .105), toer=-8, toel=36, kneer=(-.15, -1, 0), kneel=(.5, -1, 0),
             wr=(-.350, -.07, .915), wl=(.165, -.075, 1.015), poler=(-.6, .8, 0), polel=(.9, .75, .1), handr=dict(f=(.05, -.2, -.95), n=(1, .2, 0)), handl=dict(f=(-.30, -.28, -.91), n=(-1, .1, 0)), pocket=1., side=1)
MIDP = blend(EASY, STAND, .5); MIDP.update(wl=(.42, -.10, 1.0))
ONE = dict(poses=[EASY, MIDP, STAND], wear=[('trousers', dict(inseam=.87, h=.013)), ('jacket', dict(length=.572, sleeve=.555, cuff=.225, h=.013))], late=[('cowl', dict(circ=.66, tall=.56, up=.080, tilt=0., folds=5, drop=.13, bend=.12, lean=20))], sim=dict(sub=600, move=.9, settle=.9, h=.0105), finish=dict(smooth=12, plane=2), len={TROUSER: 89 * .013, JACKET: 44 * .013, SLEEVER: 43 * .013, SLEEVEL: 43 * .013, SCARF: 41 * .0135}, paint=sew,
           ramps={**BASE, CLO + TROUSER: DARKR, CLO + JACKET: CLOTHR, CLO + SLEEVER: CLOTHR, CLO + SLEEVEL: ORANGER, CLO + SCARF: PALER, CLO + 20 + TROUSER: CLOTHR, **{CLO + 10 + k: INR for k in range(8)}}, expo={CLO + JACKET: .85, CLO + SLEEVER: .85, CLO + TROUSER: .9}, mend=1, headexpo={CLO + JACKET: .74, CLO + SLEEVER: .74})

INNER = {CLO + 10 + k: INR for k in range(9)}
# 2. the softest: the round mask, a scarf with a tail, a long pale smock; the free hand holds the other arm
HOLD = {**STAND, 'wr': (.040, -.275, 1.130), 'shr': (.02, -.045, 0), 'poler': (-.9, -.42, -.1), 'polel': (.95, .1, 0), 'handr': dict(f=(.78, .50, .16), n=(-.1, .95, .15), curl=(.45, .55, .35), step=.03, thumb=(.8, .45, .5)), 'look': (14, -5, -9), 'neck': (0, 30, -5), 'che': (-6, 17, 8)}
VIA2 = {**blend(EASY, HOLD, .5), 'wr': (-.36, -.34, 1.10), 'wl': (.42, -.10, 1.0), 'poler': (-.8, .1, -.4)}; VIB2 = {**blend(EASY, HOLD, .8), 'wr': (-.12, -.40, 1.13), 'poler': (-.9, -.35, -.1)}
TWO = dict(poses=[EASY, VIA2, VIB2, HOLD], wear=[('trousers', dict(inseam=.87, h=.013)), ('jacket', dict(length=.78, half=.31, sh=.255, hemh=.33, arm=.27, sleeve=.575, bicep=.50, cuff=.25, h=.013))], late=[('cowl', dict(circ=.72, tall=.64, up=.082, tilt=0., folds=5, drop=.155, bend=.14, lean=24))],
           sim=dict(sub=600, move=2.0, settle=.9, h=.0105), finish=dict(smooth=12, plane=2), len={TROUSER: 89 * .013, JACKET: 60 * .013, SLEEVER: 44 * .013, SLEEVEL: 44 * .013}, paint=sew, mask=dict(kind=1, open=.082), mend=0, pocket=1,
           ramps={**BASE, CLO + TROUSER: DARKR, CLO + JACKET: PALER, CLO + SLEEVER: PALER, CLO + SLEEVEL: PALER, CLO + SCARF: ORANGER, GLOVE: CLOTHR, **INNER, CLO + 10 + SCARF: ([0, 0, 2, 14],)}, expo={CLO + JACKET: .85, CLO + SLEEVER: .85, CLO + SLEEVEL: .85, CLO + TROUSER: .9}, headexpo={CLO + JACKET: .72, CLO + SLEEVER: .72, CLO + SLEEVEL: .72})
# 3. the most defiant: a jacket peeled off and tied round the waist by its sleeves, bare arms, chin up
BOLD = {**STAND, 'pc': (-.085, -.055, .955), 'pel': (16, -12, -13), 'che': (-14, 8, 11), 'neck': (0, 16, -5), 'look': (20, 11, -8), 'footl': (.27, -.10, .105), 'toel': 42, 'wr': (-.285, -.075, 1.055), 'poler': (-1., .55, 0), 'handr': dict(f=(.45, -.62, -.62), n=(.75, .35, -.4), curl=(.3, .4, .3), thumb=(.6, .3, .7)), 'wl': (.165, -.075, 1.005)}
VIA3 = {**blend(EASY, BOLD, .5), 'wr': (-.42, -.12, 1.08), 'wl': (.42, -.10, 1.0)}
THREE = dict(poses=[EASY, VIA3, BOLD], wear=[('trousers', dict(inseam=.87, h=.013)), ('jacket', dict(length=.60, half=.275, sh=.24, hemh=.26, arm=.235, sleeve=.20, bicep=.40, cuff=.38, h=.013, scoop=.09)), ('tied', dict(wrap=.54, knot=(-.040, -.150), strips=((-.055, .22), (.075, .29)), wide=.98))], late=[('cowl', dict(circ=.71, tall=.56, up=.060, tilt=0., folds=5, drop=.13, bend=.12, lean=14))],
             sim=dict(sub=600, move=.9, settle=1.0, h=.0105), finish=dict(smooth=12, plane=2), len={TROUSER: 89 * .013, JACKET: 46 * .013, SLEEVER: 16 * .013, SLEEVEL: 16 * .013, BLANKET: 40 * .014}, paint=sew, mend=1, show=dict(skin=2, roll=1, handl=1),
             ramps={**BASE, CLO + TROUSER: DARKR, CLO + 20 + TROUSER: CLOTHR, CLO + JACKET: CLOTHR, CLO + SLEEVER: CLOTHR, CLO + SLEEVEL: CLOTHR, CLO + SCARF: DARKR, CLO + BLANKET: ORANGER, CLO + KNOT: ORANGER, SKIN: ([0, 1, 2, 2, 3, 3, 14], [0, 1, 2, 3], [0, 2, 14, 14, 15]), **INNER, CLO + 10 + BLANKET: ([0, 1, 2, 8],)}, expo={CLO + JACKET: .85, CLO + TROUSER: .9, CLO + SLEEVER: .85}, headexpo={CLO + JACKET: .74, CLO + SLEEVER: .74})
# 4. a coat that was somebody else's first
COATP = {**STAND, 'wl': (.195, -.110, 1.000), 'look': (17, -2, -6), 'wr': (-.345, -.07, .915)}
VIA4 = {**blend(EASY, COATP, .5), 'wl': (.44, -.13, 1.02)}
def hoses(P, sg, p): return p[:2] + [on_head(P, sg * .66, -.10, -1.25), P[C7:C7 + 3] + V(sg * .05, .0, -.02), P[C7:C7 + 3] + V(sg * .05, .02, -.10)]                              # under the scarf and down inside the coat
FOUR = dict(hosepath=hoses, poses=[EASY, VIA4, COATP], wear=[('trousers', dict(inseam=.87, h=.013)), ('jacket', dict(part=VEST, drop=.03, sleeves=(0, 0), length=.60, half=.215, sh=.165, hemh=.22, h=.013)), ('jacket', dict(length=.98, half=.335, sh=.27, hemh=.37, arm=.29, sleeve=.60, bicep=.54, cuff=.36, h=.0145, gap=.17, drop=-.005, hang=True, neck=.078, fric=.8, turn=.085, bend=1.6))], late=[('cowl', dict(circ=.66, tall=.56, up=.080, tilt=0., folds=5, drop=.13, bend=.12, lean=20))],
            sim=dict(sub=600, move=1.0, settle=1.0, h=.0115), finish=dict(smooth=12, plane=2), len={TROUSER: 89 * .013, JACKET: 68 * .0145, SLEEVER: 41 * .0145, SLEEVEL: 41 * .0145}, paint=sew, mend=0, pocket=1,
            ramps={**BASE, CLO + TROUSER: DARKR, CLO + JACKET: ORANGER, CLO + SLEEVER: ORANGER, CLO + SLEEVEL: ORANGER, CLO + SCARF: CLOTHR, CLO + VEST: DARKR, **INNER, CLO + 20 + JACKET: PALER, CLO + 20 + SLEEVER: PALER, CLO + 20 + SLEEVEL: PALER}, band=1, expo={CLO + TROUSER: .9, CLO + JACKET: .92, CLO + SLEEVER: .92}, headexpo={CLO + JACKET: .74, CLO + SLEEVER: .74, CLO + SLEEVEL: .8})
ALL = {'1': ONE, '2': TWO, '3': THREE, '4': FOUR}
if __name__ == '__main__':
    for n in [a for a in sys.argv[1:] if a in ALL] or ALL: cli(ALL[n], n)
