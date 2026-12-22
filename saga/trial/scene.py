"""The trial scene: six frames that will never be a film. Geometry and cameras are fixed; only light may change between arms.
Each has a line it must say (sealed before any light was improved) and `base`, an honest first go at lighting it.

    uv run python saga/trial/scene.py            out/trial/base_<n>.png"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from press import *; from coven import pose
import burin
OUT = Path(__file__).parents[2] / 'out/trial'
MOON = light(0, (-.62, .55, .42), .85, -1)
def lamp(p, r=1.3, s=1.): return light(1, (0, -.70, .535 - .02 * (1 - s)), p * s, 15, r, skip=17, near=.24)
LINES = {
    1: 'She has the only light for miles, and it is not enough.',
    2: 'She has been awake all night with this.',
    3: 'She is about to do something she cannot take back.',
    4: 'It is dark, and she is the one who can see.',
    5: 'Something out there has a light too.',
    6: 'What is behind her is worse than what is in front of her.'}
GEO = {   # camera and pose: identical in every arm
    1: dict(cam=Cam((-9.5, -8.5, .55), (1.2, 2.2, 2.1), 28), P=pose(yaw=184, open=.3)),
    2: dict(cam=Cam((.36, -.82, 1.02), (-.02, -.02, 1.13), 58), P=pose(yaw=172, open=.26, pitch=14, gz=-8)),
    3: dict(cam=Cam((.95, -1.65, .98), (-.02, -.60, .70), 46), P=pose(yaw=184, hand=1, hax=0, hay=-.755, haz=.86, curl=.4, open=.3, gz=-14)),
    4: dict(cam=Cam((-.55, -.70, 1.06), (-.02, -.02, 1.12), 60), P=pose(yaw=196, shut=0, open=.55)),
    5: dict(cam=Cam((.75, 2.6, 1.75), (-.35, -6., .95), 32), P=pose(yaw=180, open=.4)),
    6: dict(cam=Cam((-1.0, -2.9, .62), (.35, 1.0, 1.55), 30), P=pose(yaw=176, open=.45, gx=-22))}
BASE = {
    1: dict(lights=[MOON, lamp(2.0, 1.8)], glow=.5, sky=dict(az=20, alt=11)),
    2: dict(lights=[MOON, lamp(1.5)], eyes=.9, glow=.3, sky=dict(az=-30)),
    3: dict(lights=[MOON, lamp(1.4)], glow=.45, sky=dict(az=-20)),
    4: dict(lights=[MOON, lamp(1., s=0)], eyes=.9, sky=dict(az=40)),
    5: dict(lights=[MOON, lamp(1.6, 1.5)], glow=.5, sky=dict(az=200, alt=12), sparks=[((-95, -600, 3), 3.2, 15)]),
    6: dict(lights=[MOON, lamp(1.6)], glow=.4, eyes=.5, sky=dict(az=14, alt=15))}
def render(n, light_kw, W=1920, H=1080):
    """light_kw, all an arm may touch:
      lights  list of light(kind, pos, power, cls, reach, aim, cone, skip, near). kind 0: far away, pos is the direction toward it (x right, y away from the witch's front
              camera, z up). kind 1: a lamp or, with aim and cone=(inner, outer) degrees, a spot. cls: the register its brightest step takes (15 tended lamp, 10 searchlight, 14 ember,
              13 alarm), -1 for none. reach: metres over which it falls away. The lantern is lamp(power, reach, s); s=0 is hooded: use power 0 with it.
      amb     .05: light with no direction. 0 is black shadow.
      sky     dict(az, alt, r: the planet's place and radius in degrees (15 is usual); tilt; sun=(x,y,z) which side of it is lit (x right, y up, z toward us: z negative is its
              night side); rim: px of cold lit edge on the side its sun is, 0 none; haze 0..1 at the horizon; baz, lean: the ladder; rails 0..1 its brightness; stars 0..1 share kept)
      eyes    0..1: how much her eyes light themselves.   glow 0..1: bloom of the lantern glass.
      shaft   dict(src, to, half degrees, k strength, n lines, lamp px): a beam seen from the side
      sparks  [((x, y, z), radius px at 1920, register)]: far points of light
    Geometry, pose and camera are fixed. The witch sits at the origin facing -y; the lantern stands at (0, -.70, .535)."""
    k = dict(light_kw); sp = k.pop('sparks', []); im = shot(W=W, H=H, ss=1, **GEO[n], **k)
    for p, r, reg in sp: dot(im, *project(GEO[n]['cam'], p, W, H), r * W / 1920, reg)
    return im
if __name__ == '__main__':
    import board
    OUT.mkdir(parents=True, exist_ok=True)
    for n in GEO: save(OUT / f'grey_{n}.png', np.repeat(board.ask(dict(GEO[n]))['grey'][..., None], 3, 2))
    for n in GEO: save(OUT / f'base_{n}.png', render(n, BASE[n], 1280, 720))
