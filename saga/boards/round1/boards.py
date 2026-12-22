"""Round 1's boards, from our own renders and requests.json (what was asked of each generator, word for word).   python saga/boards/round1/boards.py"""
import json
from pathlib import Path
H = Path(__file__).parent; W = H.parents[1] / 'wall'; R = {r['file']: r for r in json.loads((H / 'requests.json').read_text())}
def ours(src, name, idea, alt, **k): return dict(src=f'out/designs/{src}', name=name, maker=f'Ours, in code. {idea}', alt=alt, made='code', **k)
def gen(f, name, idea, alt, clip=None):
    r = R[f]; d = dict(src=f'saga/boards/round1/gen/{f}', name=name, maker=idea, alt=alt, made='generated', model=r['model'], prompt=r['prompt'], date=r['date'])
    if clip: d['clip'] = f'saga/boards/round1/gen/{clip}'
    return d
def board(f, title, ask, note, pics): (W / f).write_text(json.dumps(dict(title=title, ask=ask, note=note, pics=pics), indent=1, ensure_ascii=False) + '\n')

board('04-the-anarchist.json', 'The Anarchist, masked', 'Which of these is somebody you want to know?',
  'Eleven answers to "a mask they wear for work". Judge the person, the mask and the stance, not how finished the drawing is. Stealing one part (a mask, a sleeve, a way of standing) is as useful as keeping a whole one.', [
  ours('pilot_1.png', 'The Lamp-Talker', 'Sound does not carry out there, so dockers talk in light: a blank plate with a shuttered lamp for a mouth. Weakest: the hood leans towards monk.', 'A tall figure in a long coat and pointed hood; a blank pale face plate with a small lit grille where the mouth would be'),
  ours('pilot_2.png', 'The Grain Hand', 'Grain dust burns the lungs and explodes: a wrapped cowl, one fat filter, bare eyes, a scoop. Weakest: the wrap reads as a desert headscarf before it reads as dust gear.', 'A figure in a pale wrapped cowl with a one-sided respirator, tired eyes showing, one orange trouser leg'),
  ours('pilot_3.png', 'The Slit', 'Raw sunlight: a beaten eye shield with a single slot, in hazard paint. Weakest: the closest of ours to stock cyberpunk.', 'A figure with long hair to one side, a hazard-striped visor with one slot and a very high collar'),
  ours('pilot_4.png', 'The Welder', 'A welding mask a size too big, cargo straps crossed on the chest, chalk tallies on the apron. Weakest: the bar makes them a knight.', 'A figure in a tall pale welding mask with a small dark window, crossed straps, a long bar in one hand'),
  gen('pilot_gp2.png', 'The one-slot face', 'Asked for a work mask that is not for breathing, one a child could draw. The mask is its own idea.', 'A figure in a smooth white mask with a single upright orange slit'),
  gen('pilot_sd2.png', 'The lantern on the forehead', 'The same request as the one-slot face, to another maker. The mask is its own idea.', 'A figure in a black mask with blue lenses and a small lit square, in an orange apron'),
  gen('pilot_sd.png', 'The gas mask', 'Asked with no idea supplied. All four makers answered with a gas mask, a hose and an orange strap; this stands for the four.', 'A figure in a white face mask with an orange breathing muzzle'),
  gen('pilot_mirror.png', 'The mirror', 'The idea was Claude\'s: a sun shade that shows only you and the horizon.', 'A hooded figure whose whole face is a curved mirror reflecting a crane and a golden plain'),
  gen('pilot_dish.png', 'The listener', 'The idea was Claude\'s: a dish pressed to a hull to hear what is wrong inside.', 'A figure with cropped hair whose face is hidden by a shallow round wooden dish, an orange cloth across the body'),
  gen('pilot_dazzle.jpg', 'Dazzle paint', 'The idea was Claude\'s: every docker paints their own, so a crane driver can tell them apart.', 'A figure in a folded flat mask painted in crooked white, black and orange stripes, rope over one shoulder'),
  gen('pilot_veil.jpg', 'The grain veil', 'The idea was Claude\'s: between a beekeeper, a mourner and somebody who will not be photographed.', 'A hooded figure whose face shows faintly through a panel of dark mesh')])

board('03-the-yard.json', 'What flies out of the yard', 'Which one would this yard have kept running for forty years?',
  'Nine ships over one prairie planet. The ship is the question, but if a planet, a crane or a pier is right, pin it.', [
  ours('yard_1.png', 'The Elevator', 'A prairie grain elevator, 176 metres tall, that happens to leave. Weakest: a building first and a ship second.', 'A tall pale grain elevator with lit windows standing on nothing at the end of a pier in orbit'),
  ours('yard_2.png', 'The Train', 'Forty-four collars of containers behind an old tug, coming round a bend. Weakest: the tug looks like a toy.', 'A long curving train of containers in space, led by a blunt white tug with two orange windows'),
  ours('yard_3.png', 'The Shuttle', 'A weaver\'s shuttle, 244 metres long. Weakest: it is a canoe unless you weave.', 'A slim pointed white hull, open along the top, full of containers'),
  ours('yard_4.png', 'The Lamp-Bearer', 'A hull hung in three hoops with its lamp held out in front. Weakest: the hoops can be taken for wheels.', 'A blocky ship inside three great hoops, holding a glowing lamp out ahead on an arm'),
  gen('yard_caterpillar.png', 'The Caterpillar', 'The idea was Claude\'s: jointed, to follow the bends of a tunnel.', 'A very long jointed ship curving out of a container yard above orange grassland'),
  gen('yard_raft.png', 'The Raft', 'The idea was Claude\'s: old hulls lashed together, three generations deep.', 'Several old hulls lashed side by side with containers, nets, an awning and a ship\'s wheelhouse on top'),
  gen('yard_wheel.jpg', 'The Wheel', 'The idea was Claude\'s: it rolls along the tunnel wall and the house at the axle stays level.', 'A gigantic spoked wheel with containers round its rim and a small house at the axle'),
  gen('yard_gp.png', 'The Brute', 'Asked with no idea supplied. Three makers of four answered with a long box; this stands for them.', 'A long heavy boxy freighter lying alongside a pier'),
  gen('yard_sd.png', 'The Runabout', 'Asked with no idea supplied; the only one of the four that was not a long box.', 'A compact winged cargo ship climbing away from a yard')])


def loop(n, *a): return ours(f'tunnel_{n}.png', *a, clip=f'out/designs/tunnel_{n}.mp4')
board('02-subspace.json', 'Inside a subspace tunnel', 'What is it like in there?',
  'Eleven pictures; the ones marked "moves" play when you open them. These need not compete: several can be parts of one network, so if you keep more than one, say in its note whether it belongs near the edge or deep in.', [
  loop(1, 'The Gullet', 'A ringed throat that passes the ship along; a squeeze comes through the rings. Weakest: the blue seams are the nearest of ours to a theme-park tunnel.', 'A violet ringed tunnel with thin blue seams and rows of holes, a tiny ship with a lamp inside it'),
  loop(2, 'The Rose', 'Tier on tier of hooded ringed things, all facing a black disc. After Doré\'s rose of angels. Weakest: the disc is a black hole to anybody who has seen a film.', 'Rings of small hooded shapes, violet and pink, facing a black disc with a burning edge; a ship heading for it'),
  loop(3, 'The Drop-Off', 'Open water: a surface overhead, a wall going down for ever, and a length of something far below. Weakest: the least like faster-than-light travel.', 'A small ship shines a lamp on a huge ribbed wall above black depths; something long and ringed lies below'),
  loop(4, 'The Warp', 'Two ring systems beating against each other while the colours cycle. Weakest: a pattern before it is a place.', 'Two black holes in bands of every colour, a tiny ship between them'),
  gen('tunnel_nave.png', 'The Nave', 'The idea of the hanging threads, one of them cut, was Claude\'s. The visit was nobody\'s: the video maker (Veo 3.1) was told to fly the ship past the threads and did this instead.', 'A small black ship among gigantic hanging twisted threads, one of them cut', 'tunnel_nave.mp4'),
  gen('tunnel_blacksun.png', 'The Black Sun', 'The idea was Claude\'s: a 1960s op art print that ends in a black sun. Set moving by Veo 3.1.', 'Black, cream, violet and red bands sinking towards a black sun with a burning rim, a small ship above it', 'tunnel_blacksun.mp4'),
  gen('tunnel_maelstrom.png', 'The Maelstrom', 'The idea was Claude\'s: a whirlpool the size of a country, seen from its rim. Set moving by Veo 3.1.', 'A vast violet and blue funnel with a small ship creeping round its inside slope', 'tunnel_maelstrom.mp4'),
  gen('tunnel_honeycomb.jpg', 'The Comb', 'The idea was Claude\'s: sealed cells above and below, a few of them open.', 'A small ship between two endless surfaces of six-sided cells, passing over an open one'),
  gen('tunnel_sea.jpg', 'The Wrong Reflection', 'The idea was Claude\'s: a still black sea, and something else where the ship\'s reflection should be.', 'A ship on black water inside a ribbed vault, a long ringed creature underneath it'),
  gen('tunnel_gp.png', 'The Bone', 'Asked with no idea supplied. All four makers answered with the inside of an animal; this stands for them.', 'A small ship inside an enormous blue and violet structure like porous bone'),
  dict(src='saga/boards/round1/gen/print/dore_paradiso31.jpg', name='The Rose of Heaven', maker='Gustave Doré, for Dante\'s Paradiso, canto 31, 1868. A print, from Wikimedia Commons. Two small people looking into the end of everything.', alt='Two small figures on a cloud before an immense whirl of angels round a bright centre', made='print')])
