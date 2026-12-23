"""The one clock. PAGE.md says what all this is for. Times are the director's; numbers that two folders must agree on are at the end."""
import sys, pathlib
sys.path.append(str(next(p / 'saga/kit' for p in pathlib.Path(__file__).resolve().parents if (p / 'saga/kit/wind.py').exists())))
from wind import wind
SHOTS = [
 # I. the dock, before the morning
 ('K1', 5.5, 'keeper', 'the keeper of the lamps says hello to a hook with no lamp on it, and nobody answers; she keeps its place clean'),
 ('K2', 6.0, 'orbit', 'they live in a thing that turns, over a dark planet: turning is what gives them weight'),
 ('K3', 6.0, 'keeper', 'from her great window all the stars turn, but for one, which stands still and grows; and round it something black takes the stars away: it has a body'),
 ('K4', 4.5, 'keeper', 'it is mirrored in her blank face: a hard white lamp, and the black flank of a ship that goes on and on; and her own light goes small'),
 ('Y1', 8.0, 'dig', 'a warship, an iron church with a blade for a prow, slides in over our heads and over the dock, which is tiny; its lamp finds the dock, and its body covers the dawn'),
 ('K5', 6.0, 'keeper', 'there is one empty place in the rows: her empty hook hangs exactly in it. She puts her hand over it'),
 # II. the battleship
 ('B1', 4.0, 'admiral', 'inside, the warship is a church: ranks of blank helmets, all alike, and one who commands: when their lamps turn to her we see her'),
 ('B2', 4.0, 'admiral', 'the admiral: a hard woman of sixty with a red cross over one eye. She looks down at something'),
 ('B3', 5.5, 'things', 'on her table: one box is wanted, among rows and rows of boxes. She sends her pieces out to look'),
 ('B4', 4.5, 'fleet', 'in the belly of the warship its fighters hang in a row; soldiers take the lamps out of their own chests and light them with them'),
 ('Y2', 6.5, 'fleet', 'they drop out of the belly of the ship by the dozen, black, each with one white eye; and the ship they come from has no end'),
 # III. the Aurora, and two more of its crew
 ('S2', 3.0, 'wreck', 'somewhere else: a round hole in the stars, and deep in it one warm window'),
 ('S0', 4.5, 'wreck', 'outside: a freighter in a violet tunnel, three heads in her lit window; close below her lies a pale folded wreck, and on it somebody in a mask, alone, with a lamp and one orange sleeve'),
 ('A1', 5.5, 'figure', 'the red-haired girl is about to shoot two people in the back; the engine stops, everything floats, and a door opens behind her'),
 ('F1', 5.0, 'faces', 'two more of the crew: a man with half a face of mended porcelain, and somebody young. The man has seen the gun'),
 ('F2', 3.5, 'faces', 'she puts on a smile for them; and she knows that he saw'),
 ('A2', 5.0, 'figure', 'the young one admires her, brings her tea, and stands the way she stands'),
 ('F3', 5.5, 'faces', 'the man tells the captain what he saw, and is not believed'),
 ('W3', 3.7, 'things', 'the ship has filmed what she did; she wipes that picture out of the row with one finger'),
 # IV. the search
 ('Y3', 4.3, 'fleet', 'the fighters hang over the cargo like knives and go through it box by box: not this one, not this one'),
 ('Y4', 6.5, 'orbit', 'a dock worker, caught in a beam, says hello to it. It does not answer'),
 ('R1', 6.5, 'raid', 'the morning shift comes for its lamps; the white light finds the windows, and they stand still, afraid'),
 ('R2', 3.5, 'raid', 'a big hand takes a small one, and a lamp is hooded'),
 # V. the wreck
 ('D0', 3.5, 'wreck', 'that lamp is under the same ship: from the three heads in the window straight down to the masked one, who goes into a fold of the wreck'),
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
 ('F4', 5.0, 'things', 'the captain looks at what the ship saw: a woman, a piece that is gone, and nobody; and in the empty place stands the reflection of the red-haired girl'),
 ('A3', 5.0, 'figure', 'the captain takes the recording across to her, in front of everybody, and holds out the hole in it'),
 ('F5', 6.6, 'faces', 'she says that the woman only walked by; the shadow of what she says falls into the hole, and it is the missing picture'),
 ('F6', 3.5, 'admiral', 'the captain has seen it, and knows'),
 ('A4', 3.0, 'figure', 'the captain has her by the collar, and has a gun'),
 ('F7', 2.0, 'faces', 'she stops pretending; the world goes slow'),
 ('A5', 5.6, 'figure', 'she bends back under the shot, and we have time to walk round it; and then it hits the wall, and it was a real one'),
 ('A6', 2.4, 'figure', 'her hand goes up the captain\'s arm, ring by ring'),
 ('A7', 2.2, 'figure', 'and breaks it'),
 ('A11', 1.0, 'figure', 'she comes straight up at us through the rings'),
 ('A8', 3.3, 'figure', 'she is up in the air and into the wall before anybody has moved'),
 ('W1', 3.5, 'things', 'her hiding place: past the tag her dead friend gave her, to the rifle'),
 ('W2', 2.6, 'things', 'the rifle opens'),
 # VII. not found
 ('B5', 3.2, 'things', 'the table goes dark; what is wanted is not there'),
 ('D8', 5.5, 'sickle', 'the masked one goes along the old ship: somebody mended it once, the way their own mask is mended'),
 ('D9', 5.0, 'sickle', 'and puts a lamp and a head in at its door'),
 ('K6', 7.0, 'keeper', 'out there one lamp after another goes out, and for a moment she hopes; then all of them come on at once, and they are all looking at her'),
 ('F8', 6.6, 'admiral', 'the admiral passes sentence, without a word: with her thumb she draws the red cross on a blank helmet'),
 ('B6', 4.5, 'things', 'heavier pieces; and this time they go for the station'),
 ('Y6', 5.5, 'fleet', 'troop ships like steel coffins drop out of the warship in rows, and black swords fly beside them, with a red slit in the shape of a cross'),
 ('Y8', 4.5, 'fleet', 'somebody tries to get away in a little tug with a warm lamp; one of the swords turns, and there is no tug any more'),
 ('Y9', 4.0, 'dig', 'the warship stands over the dock, from end to end of the sky, and the coffins go down its light'),
 # VIII. the wreck
 # IX. the Aurora
 ('X1', 3.0, 'faces', 'in the dark of the wall, an eye at a sight; she is at peace'),
 ('X2', 5.0, 'bullet', 'through the sight: four people, and a blank tag of light for each'),
 ('X3', 4.5, 'bullet', 'she fires; the shot is slow enough to look at from every side'),
 ('X4', 5.0, 'bullet', 'the engineer: tea and blood hang in the air together'),
 ('X5', 5.0, 'bullet', 'the captain: the shot goes through the drifting rings like a thread through needles'),
 ('X6', 5.0, 'bullet', 'the man with the porcelain face knew; his smile comes off in pieces'),
 ('X7', 4.2, 'faces', 'the young one sees her come, is glad, and holds out a hand; and a line of cyan climbs over her face'),
 ('X8', 6.0, 'bullet', 'time runs again: she walks through what is left of them, and it makes way for her'),
 ('F9', 8.0, 'faces', 'she smiles, and there is nobody to see it; she tries on the half smile that is floating there'),
 ('F11', 2.2, 'bullet', 'what her smile finds: the young one, dead, who still stands the way she stands'),
 # X. the dock
 ('R3', 4.5, 'raid', 'a door opens on a row of white lamps; a worker lifts a lamp to say hello, and is cut down'),
 ('R11', 3.4, 'raid', 'a black glove sets a charge over the seam of the great bearing that everything turns on, and it begins to count'),
 ('R4', 3.2, 'raid', 'they do it all round the bearing, in step: a halo of charges'),
 ('R12', 1.4, 'raid', 'the last tick'),
 ('Y7', 2.2, 'orbit', 'it goes off: the heart of the dock is blown open'),
 ('R13', 2.2, 'raid', 'those who did it stand before the fire in a row and do not move'),
 ('Y10', 4.0, 'orbit', 'steel grinds on steel, an arm breaks, the windows go out; the station stops turning, and there is a hole where its heart was'),
 ('R5', 6.0, 'lamproom', 'the lamps swing, and then come off their hooks: nothing weighs anything any more'),
 ('R6', 8.0, 'raid', 'the soldiers have magnets in their boots and climb in step; the workers float, and are killed like that'),
 ('R7', 6.0, 'raid', 'the keeper watches it come nearer, window by window'),
 ('R8', 5.0, 'lamproom', 'one of them comes in among her lamps, with a red cross for a face'),
 ('R9', 6.5, 'lamproom', 'he shows her the sign of the lost box: where is it? She only looks at the empty hook, and her own light gives her away'),
 ('R10', 5.0, 'lamproom', 'she says hello, short, short; and does not get to the end of it'),
 # XI. quiet
 ('K7', 8.0, 'lamproom', 'she floats before her window, and the dawn is on her'),
 ('K8', 4.2, 'orbit', 'the planet: almost peaceful; the dead station is a speck before it, and the warship goes'),
 # XII. the tunnel
 ('S1', 4.2, 'wreck', 'the lost box hangs in the tunnel, whole; a line of cyan goes over it, and goes on'),
 ('A12', 5.2, 'bullet', 'the bridge of the dead: only the light of her search goes round it, like a lighthouse, and she stands at the screen with her back to us'),
 ('A9', 5.6, 'bullet', 'she goes through what is out there, one after the other: not this one, not this one'),
 ('F10', 5.2, 'admiral', 'she is patient, and all alone; and then her eyes have seen something'),
 # XIII. the ship
 ('D10', 8.0, 'sickle', 'the masked one goes on board'),
 ('D11', 6.0, 'sickle', 'and says the dock\'s hello to it: short, short, long. Nobody else is left who knows it'),
 ('D12', 9.0, 'sickle', 'the ship answers'),
 ('D13', 4.5, 'sickle', 'inside the old ship there is an old hook, and the lamp is hung on it'),
 ('END', 3.0, 'end', 'the end'),
]
CUT = []
for s in SHOTS:                                                                         # everything whole and in order, but for these
    if s[0] == 'D3': CUT += [('D3', None, 3.0)]                                        # the memory breaks into D3 and D4
    elif s[0] == 'P2': CUT += [('D3', 3.0, None), ('P2', None, None)]
    elif s[0] == 'D4': CUT += [('D4', None, 2.25)]
    elif s[0] == 'P5': CUT += [('D4', 2.25, None), ('P5', None, None)]
    elif s[0] == 'F9': CUT += [('F9', None, 2.125)]                                    # in the middle of her smile: what it finds
    elif s[0] == 'F11': CUT += [('F11', None, None), ('F9', 2.125, None)]
    elif s[0] == 'R5': CUT += [('R5', 16 / 24, None)]                                  # the dock has already stopped when we get there: two drawings of rest, and the jolt
    elif s[0] == 'R6': CUT += [('R6', .5, 7.25)]                                       # a critic found it long
    else: CUT += [(s[0], None, None)]
CUES = {
 'hello_hook': ('K1', .5), 'wipes': ('K1', 3.1), 'swings': ('K1', 4.3), 'arm_passes': ('K2', 2.6), 'one_stands': ('K3', 1.2), 'grows': ('K3', 2.4), 'rays_out': ('K3', 4.6), 'sun_on_her': ('K4', .8), 'shutter_down': ('K4', 2.4),
 'white_comes': ('Y1', 2.6), 'dawn_drowned': ('Y1', 6.0), 'gaps_meet': ('K5', 3.2), 'covers': ('K5', 4.5),
 'heads_turn': ('B1', 1.6), 'eyes_out': ('B2', 1.0), 'looks_down': ('B2', 2.4), 'pawn': ('B3', 1.6), 'sends': ('B3', 3.4), 'lamp_out_of_chest': ('B4', 1.2), 'lamp_set': ('B4', 2.2), 'nose_lit': ('B4', 2.7), 'rays_go': ('Y2', 0.8), 'rays_gone': ('Y2', 5.4),
 'three_heads': ('S0', 0.3), 'lamp_below': ('S0', 1.6), 'goes_into_fold': ('D0', 2.5), 'engine_stops': ('A1', .7), 'lifts': ('A1', 1.2), 'door_opens': ('A1', 3.2), 'gun_sleeps': ('A1', 4.4), 'glint': ('F1', 1.8), 'sees_it': ('F1', 2.3), 'smile_on': ('F2', 0.8), 'to_him': ('F2', 2.0), 'gives_cup': ('A2', 1.1), 'copies': ('A2', 2.7), 'notices': ('A2', 3.9), 'tells': ('F3', .8), 'waved_off': ('F3', 3.6),
 'beam1': ('Y3', .8), 'beam2': ('Y3', 2.0), 'beam3': ('Y3', 3.2), 'held': ('Y4', 1.0), 'hello_worker': ('Y4', 2.3), 'moves_on': ('Y4', 5.5), 'stripe1': ('R1', 1.6), 'stripe2': ('R1', 3.3), 'stripe_stays': ('R1', 4.7), 'takes_hand': ('R2', .8), 'hooded': ('R2', 2.2),
 'looks_up': ('D1', 4.2), 'marks_appear': ('D2', 1.2), 'hand_near': ('D2', 3.5), 'eye_knows': ('D3', 2.0), 'starts_back': ('D3', 3.05), 'faster': ('D4', .8), 'stumbles': ('D4', 3.2), 'runs_red': ('P4', .15), 'scored': ('P5', .2), 'score_all': ('P8', .1), 'comes_to': ('D5', 1.4), 'looks_back': ('D5', 3.0), 'hallway': ('D5', 4.6),
 'lamp_up': ('D6', .8), 'arc_runs': ('D6', 1.8), 'arc_done': ('D6', 4.0), 'ship_seen': ('D7', 1.0), 'gaps_seen': ('D7', 4.6),
 'shadow_reaches': ('A3', 1.6), 'shows_it': ('A3', 3.4), 'argues': ('F5', 0.8), 'shadow_tells': ('F5', 2.9), 'reads': ('F6', 1.0), 'knows': ('F6', 2.3), 'grabs': ('A4', .5), 'pistol_up': ('A4', 1.4), 'captain_fires': ('A4', 2.75), 'slow': ('F7', .5),
 'passes_over': ('A5', 2.9), 'runs_again': ('A5', 4.3), 'ring1': ('A6', 0.4), 'ring2': ('A6', 0.8), 'ring3': ('A6', 1.2), 'holds_arm': ('A6', 1.7), 'break': ('A7', .3), 'grille_off': ('A8', 0.5), 'into_vent': ('A8', 1.5), 'grille_home': ('A8', 2.5),
 'plate_open': ('W1', .4), 'tag_spins': ('W1', 1.7), 'takes_rifle': ('W1', 2.4), 'click1': ('W2', 0.4), 'click2': ('W2', 0.85), 'click3': ('W2', 1.3), 'click4': ('W2', 1.8),
 'rows_dark': ('B5', 0.3), 'fist': ('B5', 2.2), 'all_turn': ('K6', 3.7), 'steps_back': ('K6', 5.3), 'eyes_covered': ('F8', 2.4), 'domes_go': ('B6', 1.6), 'closed_in': ('B6', 3.6), 'domes_pass': ('Y6', 2.0), 'slits': ('Y6', 3.6),
 'ship_seam': ('D8', 2.2), 'own_seam': ('D8', 3.6), 'lamp_in': ('D9', 1.2), 'looks_in': ('D9', 2.6),
 'breath_held': ('X1', 1.6), 'tag_1': ('X2', 1.0), 'tag_2': ('X2', 1.8), 'tag_3': ('X2', 2.6), 'tag_4': ('X2', 4.0), 'shot1': ('X3', .7), 'through_flask': ('X4', .8), 'through_rings': ('X5', .8), 'through_throat': ('X5', 3.0), 'at_porcelain': ('X6', 1.0), 'smile_leaves': ('X6', 2.4), 'glad': ('X7', 1.0), 'hand_out': ('X7', 2.2),
 'runs_on': ('X8', .3), 'makes_way': ('X8', 2.4), 'smile_nobody': ('F9', 1.2), 'smile_ends': ('F9', 3.0), 'takes_half': ('F9', 4.2), 'wears_half': ('F9', 6.0),
 'lock_opens': ('R3', .5), 'lifts_lamp': ('R3', 2.0), 'cut_down': ('R3', 2.75), 'halo': ('R4', 1.6), 'blast': ('Y7', 0.5), 'stopped': ('Y10', 1.7), 'jolt': ('R5', .8), 'weight_gone': ('R5', 2.0), 'line1': ('R6', 1.4), 'line2': ('R6', 2.6), 'line3': ('R6', 4.0), 'hands_part': ('R6', 5.6), 'line4': ('R6', 5.5),
 'window1': ('R7', 1.0), 'window2': ('R7', 2.2), 'window3': ('R7', 3.4), 'window4': ('R7', 4.6), 'comes_in': ('R8', 1.0), 'cross_seen': ('R8', 3.4), 'sign_shown': ('R9', 1.2), 'she_looks': ('R9', 2.8), 'she_turns': ('R9', 5.1), 'hello_end': ('R10', 1.6), 'last_line': ('R10', 2.8333),
 'dawn_on_her': ('K7', 3.0), 'scanned': ('S1', 2.0), 'wipes_bead': ('A9', 3.4),
 'steps_in': ('D10', 1.6), 'seat': ('D10', 6.0), 'hello_ship': ('D11', 1.6), 'answers': ('D12', 1.4), 'mass_seen': ('K3', 3.2), 'flank': ('K4', 2.8),
 'prow_in': ('Y1', 0.5), 'let_go': ('B4', 3.8), 'crosses_lens': ('Y2', 2.6), 'comes_round': ('Y2', 3.4), 'somebody': ('S0', 3.4),
 'finger_on': ('W3', 0.9), 'wiped': ('W3', 1.9), 'whose': ('W3', 2.15),
 'finger_runs': ('F4', 0.5), 'at_the_hole': ('F4', 1.9), 'sees_her': ('F4', 3.0), 'plate_out': ('F4', 4.3), 'shadow_wipes': ('F5', 5.0),
 'rings_go': ('A7', 0.75),
 'leaps': ('A11', 0.1),
 'lamp1_out': ('K6', 0.6), 'lamp2_out': ('K6', 1.2), 'lamp3_out': ('K6', 1.8), 'leans': ('K6', 2.4), 'helmet_in': ('F8', 3.4), 'stroke1': ('F8', 4.2), 'stroke2': ('F8', 5.1),
 'lids_drop': ('Y6', 0.8),
 'runs': ('Y8', 0.3), 'turns_to_it': ('Y8', 1.5), 'white_line': ('Y8', 2.4), 'tug_bursts': ('Y8', 2.5),
 'down_the_light': ('Y9', 1.0),
 'cyan_climbs': ('X7', 3.45),
 'finds_her': ('F11', 0.2),
 'charge_set': ('R11', .84), 'claws': ('R11', 1.04), 'key': ('R11', 1.44), 'ticks_lit': ('R11', 1.74), 'first_tick': ('R11', 2.8),
 'ring_a': ('R4', 0.5), 'ring_b': ('R4', 1.3), 'step_back': ('R4', 2.3),
 'last_tick': ('R12', 0.4), 'tick_gone': ('R12', 1.167),
 'fire_comes': ('R13', 0.25), 'seven_turn': ('R13', 1.4), 'cross_turns': ('R9', 3.8),
 'cross_passes': ('K8', 1.4),
 'sweep1': ('A12', 0.8), 'sweep2': ('A12', 3.2),
 'return1': ('A9', 0.4), 'flick1': ('A9', 1.2), 'flick2': ('A9', 2.1), 'flick3': ('A9', 4.8),
 'hand_on_her': ('F10', 1.1), 'moves_it': ('F10', 2.5), 'eyes_follow': ('F10', 4.41),
 'hung': ('D13', 1.5), 'lets_go': ('D13', 2.1),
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
