"""What the screening page of Two lamps says. Plain words, and nothing that explains the film before it has been seen."""
PREFIX = 'draft1'                                                       # a new one for every draft
TITLE = 'Two lamps'
INTRO = '''<p>Twelve seconds, no words, with sound. Play it once straight through before you stop it anywhere.</p><p>After that, press <b>Note here</b> whenever something is wrong, or right. I can read your notes, each with the second it belongs to.</p>'''
REELS = [('A.1', 'B', 0), ('A.2', 'A.2', 0)]                            # from, to, how much more the encoder may drop
SCENES = [('Evening', 'A.1'), ('The shutter', 'B'), ('The answer', 'A.2')]     # what stands under the picture
POSTER = ('A', 1.0)
ASKED = []                                                              # what she asked for last time: (in five words, shot, second, what was done about it)
IDEAS = [                                                               # what was added without her asking: (id, shot, second, name, what it does, what the film does without it)
 ('twice', 'A', 8.5, 'It answers twice', 'The far lamp comes on, goes out, and comes on again.', 'Without the first, short one, it is only a lamp that happens to be lit.'),
]
CREDITS = '''<h2>Who made what</h2><p>Every picture and every sound was made by code written by <b>Claude</b>, an AI model, as an example for this kit. No image or video generator was used.</p>'''
