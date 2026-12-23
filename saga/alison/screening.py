"""What the screening page says."""
PREFIX = 'aurora2'
TITLE = 'Aurora Sunset (working title), draft 2'
INTRO = '''<p>Five minutes, almost no words, with sound. The hiding place, the guns and the fight are new; the rest is as you saw it, except where the list below says so. Play it once straight through before you stop it anywhere.</p><p>After that, press <b>Note here</b> whenever something is wrong, or right. I can read your notes, each with the second it belongs to.</p>'''
REELS = [('D1', 'F2', 0), ('O2', 'F6', 0), ('H1', 'F16', 0), ('W2', 'H3', 0), ('G2', 'D7', 0), ('S2', 'F11', 0), ('G5', 'G7', 0), ('S3', 'M3', 0), ('S4', 'A1', 0)]
SCENES = [('The dream', 'D1'), ('She wakes', 'F1'), ('The crew', 'S1'), ('The hiding place', 'H1'), ('The engine', 'G2'), ('The dig', 'F8'), ('Caught', 'S2'), ('The fight', 'G5'), ('The burn', 'S3'), ('On deck', 'M2'), ('The wreck', 'S4')]
POSTER = ('F16', 2.9)
ASKED = [
 ('Walking to a hiding place, finding it', 'H1', 0, 'A dead passage. She looks back, somebody goes by, and her fingers find the one plate with her mark.'),
 ('More time in the weapon scene', 'W1', 0, 'From 14 seconds to 44, with the hiding place around it. The ion pistol comes apart in the air and closes round her hand.'),
 ('Guns: less ray gun', 'W2', .5, 'All redesigned: closed plates that part, with the light inside. The same guns are in every shot.'),
 ('The fight again', 'G5', 0, 'Four shots with four cameras in place of one, and a reason why the navigator wins.'),
]
IDEAS = [
 ('kick', 'G9', .9, 'The kick', 'The navigator wins because she knocks the magnet off. Alison has no floor, and she still has one.', 'She is simply the stronger of the two.'),
 ('hand', 'G10', 4.2, 'The open hand', 'She does not follow. She holds out her hand, and that is what Alison shoots.', 'Alison shoots while the navigator is still a danger to her.'),
 ('lips', 'F17', 1.3, 'She nearly takes it', 'The inhaler at her lips, and the breath that does not come.', 'We see only the one dose that is left.'),
 ('left', 'W3', 1.9, 'The gift in the hiding place', 'She leaves the blank tag with her weapons, and shuts it in.', 'The tag is not seen again.'),
 ('home', 'F16', 2.9, 'Her face at rest', 'From inside the hole, looking at her weapons: the only time all day that she is not acting.', 'Straight from the open plate to the checks.'),
 ('wakes', 'M4', 2.6, 'The pistol, not the baton', 'The baton left the ship in the fight. It was a mistake of mine in draft 1 that she had it on deck.', 'A second baton.'),
]
CREDITS = '''<h2>Who made what</h2><p>By Ellie Lockhart: story, characters, choice of every design. Images, animation and sound made in code written by <b>Claude</b>, an AI model, under her direction. Setting developed with Gemini, an AI model.</p><p>The looks of Alison and of the navigator began as pictures by image generators, which Ellie picked from a wall of designs. They were rebuilt in code. No generated picture appears in the film.</p>'''
