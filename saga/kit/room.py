"""The screening room: the page on which the film is watched and marked.   uv run python saga/kit/make.py FILM room [--w 1920] [--crf 22] [--page]
What it says is in FILM/screening.py (see the example's). -> out/FILM/screening/: index.html, the reels, a poster, a picture for every idea. --page: keep the reels that are there and make only the page.

The film goes up in reels, because one file of a page may hold 32 MB and one upload 64. Put the joins in the dark or in silence. The page plays a reel only when every byte of it is here, goes on with a broken download where it stopped, and
waits (and says so) when the next one is late. It was not always so: the first draft of the second film moved to the next reel when the line dropped, and Ellie never saw a character who was in it. So before anybody is given a link:
    node saga/kit/room_test.mjs out/FILM/screening good        every join plays on, Show me works, a note is kept, nothing sticks out at 1400 and at 390 pixels
    node saga/kit/room_test.mjs out/FILM/screening bad         the line drops, is slow, and forgets; not a second of the film may be skipped

To put it up (Claude Code, server claude-artifacts): read its guide, topic pages; publish the files of the folder as ONE private artifact, in calls of at most 64 MB; declare {"db": {}} so that her notes are kept (collections notes, ideas, film: read them with
db_list); then list_files, and compare size and sha256 with what is here. It is private to her until she shares it. Give every draft new file names (PREFIX), or a browser shows her the old one. Without that server: python3 -m http.server in the folder, and Copy my notes at the bottom of the page."""
import sys, json, hashlib, importlib, shutil, subprocess, pathlib
KIT = pathlib.Path(__file__).resolve().parent; MB = 1048576
def main(film, out, w=1920, crf='22', preset='slow', page=False):
    import clock, make
    S = importlib.import_module('screening')
    if S.TITLE == 'Two lamps' and film.name != 'example': raise SystemExit(f'{film / "screening.py"} is still the example\'s: its title, scenes and credits. Write this film\'s first')
    d = out / 'screening'; g = lambda k, x: getattr(S, k, x); N = g('PREFIX', 'reel'); reels = []; first, last = clock.SEGS[0][4], clock.SEGS[-1][4]; R = g('REELS', [(first, last, 0)]); LEAD = 2.5
    if not page: shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True); row = lambda q: [s for s in clock.SEGS if q in (s[0], s[4])]; begins = lambda q: row(q)[0][3]; ends = lambda q: row(q)[-1][3] + row(q)[-1][2] - row(q)[-1][1]
    for q in [x for r in R for x in r[:2]] + [x for _, x in g('SCENES', [])]:
        if not row(q): raise SystemExit(f'screening.py speaks of {q}, which is not in the cut')
    if abs(begins(R[0][0])) > 1e-6 or any(abs(ends(a[1]) - begins(b[0])) > 1e-3 for a, b in zip(R, R[1:])) or abs(ends(R[-1][1]) - clock.TOTAL) > 1e-3: raise SystemExit('REELS do not add up to the film: each has to begin where the last one ended')
    for k, (p, q, more) in enumerate(R, 1):                                                                  # from, to, how much more the encoder may drop (a very dense reel needs it to stay under 32 MB)
        f = d / f'{N}-{k}.mp4'
        if not page: shutil.move(str(make.join(film, out, f'_{N}{k}', w, p, q, crf=str(int(crf) + more), preset=preset)), f)
        n = f.stat().st_size; reels.append(dict(f=f.name, at=round(begins(p), 4), len=round(ends(q) - begins(p), 4), bytes=n)); print(f'{f.name}  {n / MB:.2f} MB  {begins(p):.2f} to {ends(q):.2f} s', '  TOO BIG: a page takes no file over 32 MB' if n >= 32 * MB else '')
    def thumb(name, i, t, width):
        T = clock.T(i, t); r = [x for x in reels if x['at'] <= T + 1e-6][-1]; subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{T - r["at"] + .02:.3f}', '-i', str(d / r['f']), '-frames:v', '1', '-vf', f'scale={width}:-2', '-q:v', '3', str(d / name)], check=True); return name
    ideas = [dict(id=i, name=n, what=a, without=b, t=round(max(clock.T(s, t) - LEAD, 0), 2), img=thumb(f'{N}_{i}.jpg', s, t, 480)) for i, s, t, n, a, b in g('IDEAS', [])]; asked = [dict(name=n, what=a, t=round(clock.T(s, t), 2)) for n, s, t, a in g('ASKED', [])]
    sc = [(n, begins(i)) for n, i in g('SCENES', [(S.TITLE, first)])] + [('', clock.TOTAL)]; scenes = [dict(name=n, at=round(x, 3), len=round(y - x, 3)) for (n, x), (_, y) in zip(sc, sc[1:])]; ps, pt = g('POSTER', (clock.SEGS[0][0], clock.SEGS[0][1] + .5 * (clock.SEGS[0][2] - clock.SEGS[0][1])))
    D = dict(key=f'{film.name}-{N}', reels=reels, total=clock.TOTAL, shots=[dict(id=n, at=round(x, 3), len=round(b - a, 3)) for _, a, b, x, n in clock.SEGS], scenes=scenes, asked=asked, ideas=ideas, poster=thumb(f'{N}_poster.jpg', ps, pt, 1280))
    (d / 'index.html').write_text((KIT / 'room.html').read_text().replace('__TITLE__', S.TITLE).replace('__INTRO__', S.INTRO).replace('__CREDITS__', S.CREDITS).replace('__DATA__', json.dumps(D).replace('<', '\\u003c')))
    (out / 'screening.sha256').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.stat().st_size}  {f.name}\n' for f in sorted(d.iterdir()))); print(d, len(list(d.iterdir())), 'files,', round(sum(f.stat().st_size for f in d.iterdir()) / MB, 1), 'MB; sums in', out / 'screening.sha256')
