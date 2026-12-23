"""The one clock. PAGE.md says what all this is for. Times are the director's; numbers that two folders must agree on are at the end."""
import sys, pathlib
sys.path.append(str(next(p / 'saga/kit' for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/kit/wind.py').exists())))
from wind import wind
SHOTS = [
 # I. the dock, before the morning
 ('K1', 5.5, 'keeper', 'the keeper of the lamps says hello to a hook with no lamp on it, and nobody answers; she keeps its place clean'),
 ('K2', 6.0, 'orbit', 'they live in a thing that turns, over a dark planet: turning is what gives them weight'),
 ('K3', 6.5, 'keeper', 'from her great window all the stars turn, but for one, which stands still and grows'),
 ('K4', 4.5, 'keeper', 'it is a white sun with rays; it is mirrored in her blank face, and her own light goes small'),
 ('Y1', 6.0, 'orbit', 'a warship like a second sun drowns the dawn, and its white light comes down the rows of cargo'),
 ('K5', 6.0, 'keeper', 'there is one empty place in the rows: her empty hook hangs exactly in it. She puts her hand over it'),
 # II. the battleship
 ('B1', 4.5, 'admiral', 'inside, the warship is a church: ranks of blank helmets, all alike, and one who commands'),
 ('B2', 4.0, 'admiral', 'the admiral: a hard woman of sixty with a red cross over one eye. She looks down at something'),
 ('B3', 5.5, 'things', 'on her table: one box is wanted, among rows and rows of boxes. She sends her pieces out to look'),
 ('B4', 3.5, 'fleet', 'soldiers take the lamps out of their own chests and light their fighters with them'),
 ('Y2', 5.0, 'fleet', 'the rays of the sun are those fighters: it lets them go'),
 # III. the Aurora, and two more of its crew
 ('S0', 3.5, 'orbit', 'outside: a freighter in a violet tunnel, three heads in her lit window; close below her lies a pale wreck, and on it, very small, somebody has a lamp'),
 ('A1', 5.5, 'figure', 'the red-haired girl is about to shoot two people in the back; the engine stops, everything floats, and a door opens behind her'),
 ('F1', 5.0, 'faces', 'two more of the crew: a man with half a face of mended porcelain, and somebody young. The man has seen the gun'),
 ('F2', 4.5, 'faces', 'she puts on a smile for them; and she knows that he saw'),
 ('A2', 6.0, 'figure', 'the young one admires her, brings her tea, and stands the way she stands'),
 ('F3', 5.5, 'faces', 'the man tells the captain what he saw, and is not believed'),
 # IV. the search
 ('Y3', 6.0, 'fleet', 'the fighters go through the cargo box by box: not this one, not this one'),
 ('Y4', 6.5, 'orbit', 'a dock worker, caught in a beam, says hello to it. It does not answer'),
 ('R1', 6.5, 'raid', 'the morning shift comes for its lamps; the white light finds the windows, and they stand still, afraid'),
 ('R2', 3.5, 'raid', 'a big hand takes a small one, and a lamp is hooded'),
 # V. the wreck
 ('D0', 2.5, 'orbit', 'the wreck from outside, under the same ship: the small lamp goes into a fold of it'),
 ('D1', 6.0, 'wreck', 'far away, the masked one walks alone through the wreck, with one lamp'),
 ('D2', 5.0, 'wreck', 'when the light comes along the wall there is writing on it'),
 ('D3', 4.5, 'wreck', 'they have seen that writing before'),
 ('P1', .5, 'dig', 'it was in another place, underground, by orange light'),
 ('P2', .9, 'dig', 'the red-haired girl was there, and went down first'),
 ('P3', .8, 'dig', 'down a passage'),
 ('D4', 4.0, 'wreck', 'they walk faster, to get away from it'),
 ('P4', .7, 'dig', 'the writing ran with blood'),
 ('P5', .9, 'dig', 'there was a room, and something in the middle of it which has been scratched out'),
 ('P6', .7, 'dig', 'the girl looked at it, and was only curious'),
 ('P7', .7, 'dig', 'a hand, hanging'),
 ('P8', 1.2, 'dig', 'they scratch it all out'),
 ('D5', 6.5, 'wreck', 'they come to with a hand on a wall, in a passage just like that one, and do not know how they got there'),
 ('D6', 5.0, 'wreck', 'at its end the lamp finds something which nothing else in here has: a curve'),
 ('D7', 7.0, 'sickle', 'a ship is hidden there: very old, bent like a sickle, with teeth of stone'),
 # VI. the bridge of the Aurora
 ('F4', 4.0, 'faces', 'he has found her inhaler, and now the captain has to look'),
 ('A3', 5.0, 'figure', 'the captain goes over to her with it, in front of everybody'),
 ('F5', 6.0, 'faces', 'she says it was the dead woman\'s; the shadow of what she says shows the dead woman going out into the tunnel'),
 ('F6', 3.5, 'admiral', 'the captain has the shadow in the palm of a hand, and can read it'),
 ('A4', 3.0, 'figure', 'the captain has her by the collar, and has a gun'),
 ('F7', 2.0, 'faces', 'she stops pretending; the world goes slow'),
 ('A5', 6.0, 'figure', 'she bends back under the shot, and we have time to walk round it'),
 ('A6', 3.5, 'figure', 'her hand goes up the captain\'s arm, ring by ring'),
 ('A7', 2.0, 'figure', 'and breaks it'),
 ('A8', 3.5, 'figure', 'she is up in the air and into the wall before anybody has moved'),
 ('W1', 3.5, 'things', 'her hiding place: past the tag her dead friend gave her, to the rifle'),
 ('W2', 3.5, 'things', 'the rifle opens'),
 # VII. not found
 ('Y5', 4.0, 'fleet', 'the fighters have found nothing: one after another they put out their lamps'),
 ('B5', 3.5, 'things', 'the table goes dark; what is wanted is not there'),
 ('K6', 5.5, 'keeper', 'then every lamp out there comes on again, and they are all looking at her'),
 ('F8', 5.0, 'admiral', 'the admiral passes sentence, without a word'),
 ('B6', 4.5, 'things', 'heavier pieces; and this time they go for the station'),
 ('Y6', 6.0, 'fleet', 'the troop ships are blank white helmets as big as houses, and black crosses with red eyes fly beside them'),
 # VIII. the wreck
 ('D8', 7.0, 'sickle', 'the masked one goes along the old ship: somebody mended it once, the way their own mask is mended'),
 ('D9', 5.0, 'sickle', 'and puts a lamp and a head in at its door'),
 # IX. the Aurora
 ('X1', 4.0, 'faces', 'in the dark of the wall, an eye at a sight; she is at peace'),
 ('X2', 5.0, 'bullet', 'through the sight: four people, and a blank tag of light for each'),
 ('X3', 4.5, 'bullet', 'she fires; the shot is slow enough to look at from every side'),
 ('X4', 5.0, 'bullet', 'the engineer: tea and blood hang in the air together'),
 ('X5', 5.0, 'bullet', 'the captain: the shot goes through the drifting rings like a thread through needles'),
 ('X6', 5.0, 'bullet', 'the man with the porcelain face knew; his smile comes off in pieces'),
 ('X7', 4.0, 'faces', 'the young one sees her come, is glad, and holds out a hand'),
 ('X8', 6.0, 'bullet', 'time runs again: she walks through what is left of them, and it makes way for her'),
 ('F9', 8.0, 'faces', 'she smiles, and there is nobody to see it; she tries on the half smile that is floating there'),
 # X. the dock
 ('R3', 4.5, 'raid', 'a door opens on a row of white lamps; a worker lifts a lamp to say hello, and is cut down'),
 ('R4', 5.5, 'raid', 'they set charges round the great bearing that everything turns on, like a halo'),
 ('Y7', 4.0, 'orbit', 'it goes off, and the station stops turning'),
 ('R5', 6.0, 'lamproom', 'the lamps swing, and then come off their hooks: nothing weighs anything any more'),
 ('R6', 8.0, 'raid', 'the soldiers have magnets in their boots and climb in step; the workers float, and are killed like that'),
 ('R7', 6.0, 'raid', 'the keeper watches it come nearer, window by window'),
 ('R8', 5.0, 'lamproom', 'one of them comes in among her lamps, with a red cross for a face'),
 ('R9', 6.5, 'lamproom', 'he shows her the sign of the lost box, beside the empty hook: where is it? She knows whose hook that is'),
 ('R10', 5.0, 'lamproom', 'she says hello, short, short; and does not get to the end of it'),
 # XI. quiet
 ('K7', 8.0, 'lamproom', 'she floats before her window, and the dawn is on her'),
 ('K8', 7.0, 'orbit', 'the planet: almost peaceful'),
 # XII. the tunnel
 ('S1', 5.0, 'orbit', 'the lost box hangs in the tunnel, whole'),
 ('A9', 5.5, 'bullet', 'the girl, alone on the bridge now, has found it'),
 ('A10', 5.5, 'things', 'she puts on a mask and takes an empty hook, and goes to fetch it'),
 # XIII. the ship
 ('D10', 8.0, 'sickle', 'the masked one goes on board'),
 ('D11', 6.0, 'sickle', 'and says the dock\'s hello to it: short, short, long. Nobody else is left who knows it'),
 ('D12', 9.0, 'sickle', 'the ship answers'),
 ('END', 3.0, 'end', 'the end'),
]
CUT = []
for s in SHOTS:                                                                         # everything whole and in order, but for the two shots the memory breaks into
    if s[0] == 'D3': CUT += [('D3', None, 3.0)]
    elif s[0] == 'P2': CUT += [('D3', 3.0, None), ('P2', None, None)]
    elif s[0] == 'D4': CUT += [('D4', None, 2.25)]
    elif s[0] == 'F8': CUT += [('F8', None, 4.2)]                                      # a stranger found these two long
    elif s[0] == 'K8': CUT += [('K8', None, 6.0)]
    elif s[0] == 'Y3': CUT += [('Y3', None, 4.3)]                                      # three boxes are a pattern; two strangers found the fourth one too many
    elif s[0] == 'P5': CUT += [('D4', 2.25, None), ('P5', None, None)]
    else: CUT += [(s[0], None, None)]
CUES = {
 'hello_hook': ('K1', .5), 'wipes': ('K1', 3.1), 'swings': ('K1', 4.3), 'arm_passes': ('K2', 2.6), 'one_stands': ('K3', 1.5), 'grows': ('K3', 3.0), 'rays_out': ('K3', 5.2), 'sun_on_her': ('K4', .8), 'shutter_down': ('K4', 3.0),
 'white_comes': ('Y1', 1.0), 'dawn_drowned': ('Y1', 4.2), 'gaps_meet': ('K5', 3.2), 'covers': ('K5', 4.5),
 'heads_turn': ('B1', 2.6), 'eyes_out': ('B2', 1.0), 'looks_down': ('B2', 2.4), 'pawn': ('B3', 1.6), 'sends': ('B3', 3.4), 'lamp_out_of_chest': ('B4', .6), 'lamp_set': ('B4', 1.5), 'nose_lit': ('B4', 2.1), 'rays_go': ('Y2', 1.2), 'rays_gone': ('Y2', 4.0),
 'three_heads': ('S0', .3), 'lamp_below': ('S0', 1.6), 'goes_into_fold': ('D0', 1.3), 'engine_stops': ('A1', .7), 'lifts': ('A1', 1.2), 'door_opens': ('A1', 3.2), 'gun_sleeps': ('A1', 4.4), 'glint': ('F1', 1.8), 'sees_it': ('F1', 2.3), 'smile_on': ('F2', .9), 'to_him': ('F2', 2.7), 'gives_cup': ('A2', 1.3), 'copies': ('A2', 3.4), 'notices': ('A2', 4.8), 'tells': ('F3', .8), 'waved_off': ('F3', 3.6),
 'beam1': ('Y3', .8), 'beam2': ('Y3', 2.0), 'beam3': ('Y3', 3.2), 'beam4': ('Y3', 4.4), 'held': ('Y4', 1.0), 'hello_worker': ('Y4', 2.3), 'moves_on': ('Y4', 5.5), 'stripe1': ('R1', 1.6), 'stripe2': ('R1', 3.3), 'stripe_stays': ('R1', 4.7), 'takes_hand': ('R2', .8), 'hooded': ('R2', 2.2),
 'looks_up': ('D1', 4.2), 'marks_appear': ('D2', 1.2), 'hand_near': ('D2', 3.5), 'eye_knows': ('D3', 2.0), 'starts_back': ('D3', 3.05), 'faster': ('D4', .8), 'stumbles': ('D4', 3.2), 'runs_red': ('P4', .15), 'scored': ('P5', .2), 'score_all': ('P8', .1), 'comes_to': ('D5', 1.4), 'looks_back': ('D5', 3.0), 'hallway': ('D5', 4.6),
 'lamp_up': ('D6', .8), 'arc_runs': ('D6', 1.8), 'arc_done': ('D6', 4.0), 'ship_seen': ('D7', 1.0), 'gaps_seen': ('D7', 4.6),
 'holds_up': ('F4', .6), 'takes_it': ('F4', 2.7), 'shadow_reaches': ('A3', 1.6), 'shows_it': ('A3', 3.4), 'argues': ('F5', .9), 'shadow_tells': ('F5', 3.2), 'reads': ('F6', 1.0), 'knows': ('F6', 2.3), 'grabs': ('A4', .5), 'pistol_up': ('A4', 1.4), 'captain_fires': ('A4', 2.75), 'slow': ('F7', .5),
 'passes_over': ('A5', 3.4), 'runs_again': ('A5', 5.4), 'ring1': ('A6', .5), 'ring2': ('A6', .9), 'ring3': ('A6', 1.3), 'ring4': ('A6', 1.7), 'ring5': ('A6', 2.1), 'holds_arm': ('A6', 2.8), 'break': ('A7', .35), 'grille_off': ('A8', .7), 'into_vent': ('A8', 1.8), 'grille_home': ('A8', 2.8),
 'plate_open': ('W1', .4), 'tag_spins': ('W1', 1.7), 'takes_rifle': ('W1', 2.4), 'click1': ('W2', .6), 'click2': ('W2', 1.2), 'click3': ('W2', 1.8), 'click4': ('W2', 2.6),
 'out1': ('Y5', .8), 'out2': ('Y5', 1.4), 'out3': ('Y5', 2.0), 'out4': ('Y5', 2.7), 'rows_dark': ('B5', .4), 'fist': ('B5', 2.5), 'all_turn': ('K6', 2.2), 'steps_back': ('K6', 3.8), 'eyes_covered': ('F8', 2.4), 'domes_go': ('B6', 1.6), 'closed_in': ('B6', 3.6), 'domes_pass': ('Y6', 2.0), 'slits': ('Y6', 3.6),
 'ship_seam': ('D8', 3.4), 'own_seam': ('D8', 4.8), 'lamp_in': ('D9', 1.2), 'looks_in': ('D9', 2.6),
 'breath_held': ('X1', 2.4), 'tag_1': ('X2', 1.0), 'tag_2': ('X2', 1.8), 'tag_3': ('X2', 2.6), 'tag_4': ('X2', 4.0), 'shot1': ('X3', .7), 'through_flask': ('X4', .8), 'through_rings': ('X5', .8), 'through_throat': ('X5', 3.0), 'at_porcelain': ('X6', 1.0), 'smile_leaves': ('X6', 2.4), 'glad': ('X7', 1.0), 'hand_out': ('X7', 2.2),
 'runs_on': ('X8', .3), 'makes_way': ('X8', 2.4), 'smile_nobody': ('F9', 1.2), 'smile_ends': ('F9', 3.0), 'takes_half': ('F9', 4.2), 'wears_half': ('F9', 6.0),
 'lock_opens': ('R3', .5), 'lifts_lamp': ('R3', 2.0), 'cut_down': ('R3', 2.75), 'charge1': ('R4', .8), 'halo': ('R4', 4.2), 'blast': ('Y7', 1.0), 'stopped': ('Y7', 1.9), 'jolt': ('R5', .8), 'weight_gone': ('R5', 2.0), 'line1': ('R6', 1.4), 'line2': ('R6', 2.6), 'line3': ('R6', 4.0), 'hands_part': ('R6', 5.6), 'line4': ('R6', 5.5),
 'window1': ('R7', 1.0), 'window2': ('R7', 2.2), 'window3': ('R7', 3.4), 'window4': ('R7', 4.6), 'comes_in': ('R8', 1.0), 'cross_seen': ('R8', 3.4), 'sign_shown': ('R9', 1.4), 'she_looks': ('R9', 3.0), 'she_turns': ('R9', 5.0), 'hello_end': ('R10', 1.6), 'last_line': ('R10', 2.8333),
 'dawn_on_her': ('K7', 3.0), 'scanned': ('S1', 3.2), 'found': ('A9', 1.6), 'wipes_bead': ('A9', 3.7), 'mask_on': ('A10', 1.0), 'hook_up': ('A10', 2.6), 'goes': ('A10', 4.4),
 'steps_in': ('D10', 1.6), 'seat': ('D10', 6.0), 'hello_ship': ('D11', 1.6), 'answers': ('D12', 1.4),
}
globals().update(wind(SHOTS, CUT, CUES))
# ------------------------------------------------------------------ the yard's hello, in light and in sound: short, short, long. 2.1 seconds
GREET = ((0., .26), (.50, .76), (1.02, 2.0))
def greet(t, n=3):
    """0..1 at second t of it; n=2: only the two short ones"""
    v = 0.
    for a, b in GREET[:n]: v = max(v, min(1., max(0., (t - a) / .05 + .5)) * min(1., max(0., (b - t) / .05 + .5)))
    return v
# ------------------------------------------------------------------ what two folders must agree on. Places on the screen are fractions of W and of H, from the upper left
TURN = 4.0                                      # degrees a second the station turns: clockwise on the screen from outside (K2) and so do the stars from inside (K3, K5, K6). At `blast` it stops for good: K7, R7 and K8 stand still
AXIS = (.60, .30)                               # K3: the point of the sky that does not turn. The new star stands there
MEET = (.585, .56)                              # K5: where the reflection of the empty hook comes to rest in the empty place of the rows
SUN = (.50, .36, .17)                           # Y2: the white disc (centre; radius as a share of W), as behind the Pastor's head in the first film
PASSAGE = dict(mm=26, eye=(.0, .0, 1.50), pitch=-7., floor=1.25, top=.95, high=2.65, step=1.7, n=10, slope=-8.)   # P3, P5 (dig) and D5 (wreck): one passage. metres: half its width at the floor and at the roof, its height, from frame to frame, how many; it goes down slope degrees. The camera is at eye and looks along it
SCORE = dict(slope=-.055, gap=.0185)            # P8's last frame and D5's first are the same ruled picture: how much a line rises to the right, how far apart they are (share of H)
# the bridge of the Aurora, in the metres of saga/alison/deck/film.py (x across, y to the window, z up)
DOOR = (1.9, -4.4)                              # in the back wall, 1.1 wide, 2.1 high; warm light behind it
VENT = (3.72, .4, 2.68)                         # the grille, in the slanting panel between the right wall and the ceiling: .74 wide (along y), .52 high; it looks down to the left. She fires from here
PLACE = dict(engineer=(-1.6, 2.3, 0), captain=(-.45, .9, 0), steward=(1.7, -2.4, 0), apprentice=(.6, -.4, 0))     # where the four are from A8 to X7
if __name__ == '__main__':
    for i, a, b, x, n in SEGS: print('%-5s %7.2f  %5.2f  %-9s %s' % (n, x, b - a, OWNER[i], KNOWS[i]))
    print('total %.2f s, %d:%05.2f, %d frames, %d pieces, %d shots' % (TOTAL, TOTAL // 60, TOTAL % 60, round(TOTAL * FPS), len(SEGS), len(ID)))
