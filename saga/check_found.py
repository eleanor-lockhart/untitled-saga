"""Measurements for FOUND: events in picture and sound, one-frame accidents, camera speed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); from backlot import sync
O = Path(__file__).parents[1] / 'out/found'; F = O / 'frames'
P = [(7., 'cut: her'), (8., 'the beam'), (10.5, 'cut: the face'), (11.5, 'eyes open'), (12.75, 'she looks'), (14., 'cut: the lamp'), (15., 'iron, once'), (15.5, 'iron, twice'), (16.5, 'dark'), (18., 'the beam arrives'), (20., 'she looks at it'), (21.25, 'she decides'), (22., 'the light dies'), (23., 'cut: the waste'), (25., 'it lands'), (26.5, 'the lamp opens')] + [(28 + k / 2, f'answer {k + 1}') for k in range(5)]
try: P2 = P; r = sync.check(P2, str(F), str(O / 'found.wav'), fps=24, out_jpg=str(O / 'sync.jpg'))
except Exception: P2 = [(b, a) for a, b in P]; r = sync.check(P2, str(F), str(O / 'found.wav'), fps=24, out_jpg=str(O / 'sync.jpg'))
print('pops', sync.pops(P2, str(F), fps=24)); print('travel', sync.travel(str(F)))
