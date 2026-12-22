"""Round 2's boards: versions of one thing each, from our own renders and requests.json.   python saga/boards/round2/boards.py"""
import json
from pathlib import Path
H = Path(__file__).parent; W = H.parents[1] / 'wall'; R = {r['file']: r for r in json.loads((H / 'requests.json').read_text())}
def ours(src, name, idea, alt, clip=False): return dict(src=f'out/designs2/{src}.png', name=name, maker=f'Ours, in code. {idea}', alt=alt, made='code', **({'clip': f'out/designs2/{src}.mp4'} if clip else {}))
def gen(f, name, idea, alt, clip=None, r=None):
    r = r or R[f]; d = dict(src=f'saga/boards/round2/gen/{f}', name=name, maker=idea, alt=alt, made='generated', model=r['model'], prompt=r['prompt'], date=r['date'])
    if clip: d['clip'] = f'saga/boards/round2/gen/{clip}'
    return d
def board(f, title, ask, note, pics): (W / f).write_text(json.dumps(dict(title=title, ask=ask, note=note, pics=pics), indent=1, ensure_ascii=False) + '\n')

board('07-the-anarchist-again.json', 'The Anarchist, second pass', 'Is one of these them?',
  'Eight versions of the gas mask you picked, all slimmer, in work clothes, with eyes behind the lenses. Mix freely: "this mask, that coat" is a complete answer.', [
  ours('anarchist_1', 'The straight answer', 'Your pick, rounder and with the armour gone: patched trousers, one orange sleeve, eyes that show where the light gets in. Weakest: the orange grille can read as gritted teeth.', 'A slim figure in loose grey work clothes with one orange sleeve; a white-browed respirator with round lenses, one eye lit behind the glass'),
  ours('anarchist_2', 'The gentlest', 'One smooth shell and one wide window, so both eyes show at once. Weakest: nearly a helmet, and the scarf sinks into the smock like a bib.', 'A slim figure with an orange scarf; a smooth pale mask with a single wide window and both eyes showing'),
  ours('anarchist_3', 'The defiant one', 'Hands on hips, sleeves off, jacket tied round the waist: told to move, and not moving. Weakest: the tied jacket hangs like a loincloth.', 'A slim figure with hands on hips and an orange jacket tied at the waist, chin up, in a round-lensed respirator'),
  ours('anarchist_4', 'The big coat', 'A coat made for somebody larger, in the one loud colour the yard owns. Weakest: the free hand is a lump.', 'A slim figure in an oversized open orange coat and a round-lensed respirator'),
  ours('anarchist_5', 'Alone at the window', 'The acting test: can they be sad with their face covered? The same person and coat, with nobody looking. Weakest: the folded hands have no fingers.', 'A figure in an orange coat curled up in a huge round window, looking out at a few stars'),
  gen('a_slim.png', 'The stitched brow', 'Made from two of your picks: the gas mask, and the clothes from the one-slot face.', 'A figure in a knitted cap and stitched pale mask with brown eyes behind round lenses, one orange sleeve'),
  gen('a_scarf.jpg', 'The scarf', 'Your gas mask, asked for in a long coat, with hair showing and clear lenses.', 'A figure with untidy dark hair, a white mask with large clear lenses, a grey coat and a big orange scarf'),
  gen('a_window.png', 'A hand on the glass', 'The same acting test, from the same two picks.', 'A masked figure seen from the side at a large dark window, one bare hand on the glass, stars outside')])

board('06-the-cargo-field.json', 'The cargo field and the tug', 'Is this where the family works?',
  'Eight pictures of cargo left floating in open space and the tug that goes and gets it. If you like the tug in one and the containers in another, steal both.', [
  ours('field_loop', 'The rounds', 'Going down a lane in the dark and reading each container by lamplight. Weakest: the containers passing behind muddy the tug\'s lower edge.', 'A dark tug with two lit windows sweeps its lamp from one floating container to the next', clip=True),
  ours('field_1', 'The rows', 'Every row is an orbit: things left on the same orbit stay where you put them. Weakest: the planet came out violet, not dry gold.', 'Long rows of floating containers going over the edge of a dim planet, one small tug shining a lamp on one of them'),
  ours('field_2', 'The taking', 'Every container has a grip at each end, so what is between them can be any shape. Weakest: in full sun the lamp hardly matters.', 'A stubby tug with two orange windows holds an orange container by both ends'),
  ours('field_3', 'The making-up', 'A train being put together by beams that clamp round it and stand on nothing. Weakest: the tail is a thicket.', 'A slanting train of containers behind a blunt cab, with two orange lattice beams clamped round it at different angles'),
  ours('field_4', 'Where a tug sleeps', 'In the row, in the gap left by the one it took, with its lamp left on. Weakest: on its side, the tug takes a moment to read.', 'A tug floating on its side in a row of containers, arms adrift, its lamp shining on the next one'),
  gen('f_field.png', 'The herd', 'Asked for a small family\'s field of several hundred, no two shapes alike.', 'Hundreds of faceted containers receding into black, one tug with a lamp lighting an orange drum'),
  gen('f_tug.jpg', 'The patched tug', 'Asked for a tug that is patient and likeable, with plates off other ships.', 'A boxy patched tug with two orange windows and jointed arms gripping an eight-sided container'),
  gen('f_yard.png', 'Three arms and no floor', 'Asked for a yard nobody could stand up in. It hung a container from a crane hook anyway.', 'Three truss arms reaching in different directions from a small lit hub, with a train of containers moored between them')])

BS = {r['file']: r for r in json.loads((H.parent / 'round1' / 'requests.json').read_text())}['tunnel_blacksun.png']
board('05-one-tunnel-three-depths.json', 'One tunnel, three depths', 'Is it one place, and does it get worse as you go in?',
  'Colour is how deep you are: pale near the way in, then violet, then red. They all move when you open them. Start with picture 3, which goes through all three in one shot. These need not compete, so keep as many depths as work.', [
  ours('depths_4', 'The Fall', 'All three depths in one shot, from the lamp coming on to the lamp going out. Weakest: the tug hangs still and only the place moves.', 'A small tug with a lamp falls through pale rings, then violet, then red, towards a black disc', clip=True),
  ours('depths_1', 'Near the edge', 'Pale, worn and orderly, going down round a bend. Weakest: only the tug tells you how big it is.', 'Pale grey and indigo rings curving down into the dark, a small tug lighting the wall', clip=True),
  ours('depths_2', 'Halfway', 'The rings have lost their common middle and some turn against the others. Weakest: the upright rows can look like gear teeth.', 'Violet rings with broken rows of upright shapes, no longer sharing one centre, a small tug lighting the wall', clip=True),
  ours('depths_3', 'Deep in', 'Watch the lamplight on the wall: it moves before the lamp does. If that looks like a mistake and not a warning, say so. Weakest: the red is really a pink.', 'Red and orange arcs spiralling out of darkness round a flat black disc with a thin burning edge', clip=True),
  gen('d_pale.png', 'Bone and slate', 'Made from the Black Sun: the same place, much nearer the way in. Veo 3.1 was told to let the rings sink; it slid pieces of wall over each other.', 'Wide cream, grey and indigo rings curving down to a soft dark middle, a small tug casting light on one', 'd_pale.mp4'),
  gen('d_violet.png', 'The loose ring', 'Made from the Black Sun and the Maelstrom: halfway in. Veo 3.1 was told to turn the rings; one lifted out of the wall and drifted away. Nobody asked for that.', 'Engraved violet and black rings with blue at the edges and dull red far below, a small tug lighting the wall', 'd_violet.mp4'),
  dict(src='saga/boards/round1/gen/tunnel_blacksun.png', clip='saga/boards/round1/gen/tunnel_blacksun.mp4', name='The Black Sun again', maker='Your pick from round 1, hung here as the deep end of the other two.', alt='Black, cream, violet and red bands sinking towards a black sun with a burning rim', made='generated', model=BS['model'], prompt=BS['prompt'], date=BS['date'])])
