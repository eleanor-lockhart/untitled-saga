"""A stranger reads the film.   uv run python saga/kit/make.py FILM read NAME [--fps 4] [--ask questions.txt] [--pack]
The one instrument that measures what a film SAYS: whoever made it cannot see that. out/FILM/cuts/NAME.mp4 goes, as numbered sheets of small frames, to a fresh session of Claude started in a folder that holds nothing else.
It is told nothing. First it narrates; then, in the same conversation, it is asked. It sees stills and hears nothing: it is good for who, what, where and because of what, and it cannot judge pace, beauty or motion.

  1. Write your own verdict first, in out/FILM/reads/NAME/verdict.md: shot by shot, what a stranger will say, and where they will be lost. Nothing starts until it is there. The distance between the two is how far your eye can be trusted.
  2. Run this. -> narration.md, answers.md (as they were given), pack/INTENT.md (what the clock says the viewer should know, for you to score against: landed, half, missed. What it says only when asked is half).
  3. A stranger works once. After the changes take a new one, with the same passage and the same questions: then the difference between two versions is a measurement.

The questions are FILM/questions.txt, one a line, or those below. A question must not tell: not "why does it flee" but "what does it do then, and why, if you can say".
--pack makes the sheets and the prompt and asks nobody: give them to any other model that can look at pictures, or to a person."""
import sys, json, subprocess, pathlib, tempfile, shutil
Q = ['Who or what is this about, and what state are they in at the start? What tells you so?',
     'Every time a light comes on, goes out, moves or changes colour: say when, and what you think caused it.',
     'Which things happened because of which others? For each say how sure you are, and what you saw that makes you say so.',
     'Who else is there, and how do they stand to each other? Did you take anybody for somebody else at any point?',
     'What are the places like, and how does one get from one to the next?',
     'What is different at the end from the beginning? How does the end feel?',
     'Where were you lost? Where did it go on too long?',
     'Which three pictures would you remember tomorrow?']
def main(film, out, name, fps=4, ask=None, pack=False):
    import clock, cv2
    from backlot import reader
    d = out / f'reads/{name}'; d.mkdir(parents=True, exist_ok=True); v = d / 'verdict.md'; cut = out / f'cuts/{name}.mp4'
    if not cut.exists(): raise SystemExit(f'there is no {cut}: make.py {film.name} join {name}')
    if not v.exists() or len(v.read_text().split()) < 25: raise SystemExit(f'First your own verdict, in {v}: what will a stranger say happens, shot by shot, and where will they be lost? Then this.')
    own = pathlib.Path(ask) if ask else film / 'questions.txt'; qs = [q.strip() for q in own.read_text().splitlines() if q.strip()] if own.exists() else Q
    fr = pathlib.Path(tempfile.mkdtemp(prefix='fr_')); c = cv2.VideoCapture(str(cut)); rate = round(c.get(5)); j = k = 0
    while True:
        ok, x = c.read()
        if not ok: break
        if j % (rate // fps) == 0: cv2.imwrite(str(fr / f'f_{k:05d}.png'), cv2.resize(x, (384, 216), interpolation=cv2.INTER_AREA)); k += 1
        j += 1
    base = pathlib.Path(tempfile.mkdtemp(prefix='film_')); p = reader.pack_film(fr, qs, [f'{n} ({x:.0f} s): {clock.KNOWS[i]}' for i, _, _, x, n in clock.SEGS], out_dir=base / 'sheets', fps=fps, cols=5, cell_w=384, per_sheet=20); shutil.rmtree(fr)
    keep = d / 'pack'; shutil.rmtree(keep, ignore_errors=True); shutil.move(p['director'], str(keep)); (d / 'ask.txt').write_text('\n'.join(qs) + '\n')
    text = p['prompt'].replace('they hold every frame of the film in order', f'they hold the film in order, {fps} frames for each second of it').replace('You know nothing about it', 'It has sound, which you will not hear. You know nothing about it'); (keep / 'PROMPT.txt').write_text(text); print(len(p['sheets']), 'sheets in', p['dir'], flush=True)
    if pack: print(f'Give a stranger that folder and {keep / "PROMPT.txt"}. When they have answered, {keep / "QUESTIONS.txt"}.'); return
    def say(text, sid=None):
        r = subprocess.run(['claude', '-p', text, '--allowedTools', 'Read', '--output-format', 'json', '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}'] + (['--resume', sid] if sid else []), cwd=p['dir'], capture_output=True, text=True, timeout=3000)
        if r.returncode: raise SystemExit(r.stderr[-800:] + r.stdout[-800:])
        o = json.loads(r.stdout); return o['result'], o['session_id']
    n, sid = say(text); (d / 'narration.md').write_text(n); a, _ = say((keep / 'QUESTIONS.txt').read_text(), sid); (d / 'answers.md').write_text(a); print(d / 'narration.md', len(n), 'letters;', d / 'answers.md', len(a)); print('Score them against', keep / 'INTENT.md')
