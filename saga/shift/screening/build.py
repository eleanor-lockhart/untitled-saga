"""The screening page: uv run python saga/shift/screening/build.py [--w 1920] [--crf 22] -> out/shift/screening/ (index.html, the reels, the thumbnails)
The film is cut into reels because one file of the page may be at most 32 MB. The joins are in the dark or in silence. --page: keep the reels that are there and make only the page."""
import sys, json, subprocess, shutil, pathlib, base64
HERE = pathlib.Path(__file__).resolve().parent; SH = HERE.parent; ROOT = SH.parents[1]; sys.path[:0] = [str(SH / 'common')]
import clock, cv2
OUT = ROOT / 'out/shift/screening'; a = sys.argv[1:]
def opt(n, d): return a[a.index(n) + 1] if n in a else d
W, CRF, PRESET = opt('--w', '1920'), opt('--crf', '22'), opt('--preset', 'slow'); LEAD = 2.5
REELS = [('W1', 'L3', 0), ('Y1', 'Y5', 0), ('T1', 'V3', 0), ('H1', 'H6', 4), ('H7', 'K4', 2), ('K5', 'D6', 0), ('D7', 'END', 0)]       # from, to, how much more the encoder may drop: the hunt is so dense that it needs it. The joins are in the dark or in silence
SCENES = [('The window', 'W1'), ('The lamp room', 'L1'), ('The yard', 'Y1'), ('The tunnel', 'T1'), ('Asleep', 'V1'), ('The hunt', 'H1'), ('The chase', 'C1'), ('The crash', 'K1'), ('The wreck', 'D3'), ('The vision', 'P1'), ('The hello', 'D6.5'), ('Home', 'D8')]
TITLE = 'The shift, second draft'
INTRO = '''<p>Four minutes and twenty seconds, no words, with sound. Play it once straight through before you stop it anywhere.</p><p>After that, press <b>Note here</b> whenever something is wrong, or right. I can read your notes, each with the second it belongs to.</p>'''
CREDITS = '''<h2>Who made what</h2><p><b>Ellie Lockhart</b> wrote the story, and chose what the person, their mother, the tug, the field and the tunnels look like. The setting was developed with Gemini and Claude, AI models.</p>
<p>Every picture and every sound was made by code written by <b>Claude</b>, an AI model. No generated picture is in the film.</p><p>The person's design began as a picture made by an image generator (GPT Image 2.6) that Ellie picked. It was written down as a paragraph and built again from the words.</p>'''
ASKED = [                                                             # what, the shot and second to start from, how it was done
 ('No photograph. Flash-cuts.', 'W2', 1.2, 'They carry nothing now. At the window the past breaks in five times: their mother putting a mask on us, a black glove on her shoulder, the same moment again with him behind her, the three of them, and the army.'),
 ('The vision on the wreck is Found', 'D6', 3.0, 'In cuts, with the Pastor as the one who hunts her. One beat of it is out: the thing that falls burning from the sky. With their mother at the light, it looked as if she had died in it.'),
 ('The tug runs, and crashes', 'C1', 0., 'They switch the light back on and flee through broken rings. The thing gets one engine, not them. They come down on the wreck in sparks, and slide, and hit.'),
 ('The witch in the tunnel', 'V1', 0., 'You had not seen her there: the old page could skip the end of a reel when the connection dropped, and she was the end of one. That is fixed. She is a five-second glimpse here now, and her story comes at the end.'),
]
IDEAS = [
 ('glove', 'L3', 2.3, 'The glove stops the hello', 'They begin to answer the keeper, and the black glove cuts in. That is why they cannot finish it.', 'Without it, they simply lose heart.'),
 ('light', 'C1', 1.4, 'Light on, and run', 'The thing comes back for them, so they push up the same handle they had pulled down to hide. It is the first thing they choose.', 'Without it, they are chased because they are found, not because they decide.'),
 ('afraid', 'K5', 2.83, 'It will not come near the wreck', 'It lives on light, and so does the wreck: when it leans in, its lights are drawn out of it, one by one. It pulls back, tries once more, loses all seven, and leaves dark.', 'Without it, we need another reason why it does not finish them.'),
 ('soldiers', 'P3', 1.0, 'The soldiers pass the witch', 'Seven white lamps go by her exactly as the seven blue lights went by the tug.', 'Without it, the army is only in the memory, and never does anything.'),
 ('mother', 'P4', 1.1, 'Their mother aims the light', 'For a second we see whose hand turns the searchlight down, and then it finds the witch.', 'Without it, they learn that the Pastor hunts her, but not that their mother helps.'),
 ('oh', 'V4', .4, 'Somebody sees the hello', 'The last flash of their lamp lands on the witch, on her own world, and she looks up.', 'Without it, the hello goes nowhere, as in the first draft.'),
]
def main():
    page = '--page' in a; reels = []
    if not page: shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    segs = {n: (i, x, b - a_) for i, a_, b, x, n in clock.SEGS}; begins = lambda n: next(x for i, a_, b, x, m in clock.SEGS if n in (i, m)); ends = lambda n: [x + b - a_ for i, a_, b, x, m in clock.SEGS if n in (i, m)][-1]
    for k, (p, q, more) in enumerate(REELS, 1):
        if not page: subprocess.run([sys.executable, str(SH / 'cut.py'), f'reel{k}', '--w', W, '--from', p, '--to', q, '--crf', str(int(CRF) + more), '--preset', PRESET], check=True)
        f = OUT / f'd2-{k}.mp4'; page or shutil.copy(ROOT / f'out/shift/cuts/reel{k}.mp4', f); n = f.stat().st_size; reels.append(dict(f=f.name, at=round(begins(p), 4), len=round(ends(q) - begins(p), 4), bytes=n, mb=round(n / 1048576, 2)))
        if n >= 32 * 1048576: print('TOO BIG', f, n / 1048576)
    assert all(abs(p['at'] + p['len'] - q['at']) < 1e-3 for p, q in zip(reels, reels[1:])) and abs(reels[-1]['at'] + reels[-1]['len'] - clock.TOTAL) < 1e-3, 'the reels do not meet'
    def thumb(name, i, t, w):
        r = [x for x in reels if x['at'] <= clock.T(i, t) + 1e-6][-1]; T = clock.T(i, t) - r['at'] + .02
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{T:.3f}', '-i', str(OUT / r['f']), '-frames:v', '1', '-vf', f'scale={w}:-2', '-q:v', '3', str(OUT / name)], check=True); return name
    ideas = [dict(id=i, name=n, what=w, without=x, t=round(max(clock.T(s, t) - LEAD, 0), 2), img=thumb(f'i_{i}.jpg', s, t, 480)) for i, s, t, n, w, x in IDEAS]; asked = [dict(name=n, what=w, t=round(clock.T(s, t), 2)) for n, s, t, w in ASKED]
    sc = [(n, begins(i)) for n, i in SCENES] + [('', clock.TOTAL)]; scenes = [dict(name=n, at=round(x, 3), len=round(y - x, 3)) for (n, x), (_, y) in zip(sc, sc[1:])]
    D = dict(reels=reels, total=clock.TOTAL, shots=[dict(id=n, at=round(x, 3), len=round(b - a_, 3)) for i, a_, b, x, n in clock.SEGS], scenes=scenes, asked=asked, ideas=ideas, poster=thumb('poster.jpg', 'W1', 2.5, 1280))
    h = (HERE / 'room.html').read_text().replace('__TITLE__', TITLE).replace('__INTRO__', INTRO).replace('__CREDITS__', CREDITS).replace('__DATA__', json.dumps(D).replace('<', '\\u003c')); (OUT / 'index.html').write_text(h)
    print(OUT, 'reels', [r['mb'] for r in reels], 'MB; all', round(sum(f.stat().st_size for f in OUT.iterdir()) / 1048576, 1), 'MB')
if __name__ == '__main__': main()
