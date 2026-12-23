"""Somebody who knows nothing reads the film: uv run python saga/shift/coldread.py CUT.mp4 NAME [--fps 4] [--ask questions.txt]        (--ask: other questions, one a line, when it is only a passage)
A separate process of Claude, started in a folder outside the repository that holds only the sheets. It is told nothing. First it narrates; then, in the same conversation, it is asked. Pictures only: it does not hear.
-> out/shift/reads/NAME/ narration.md, answers.md. Before you open them write your own verdict in verdict.md."""
import sys, json, subprocess, pathlib, tempfile, shutil
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT), str(HERE / 'common')]
import clock, cv2
from backlot import reader
Q = ['Who is the main person, what state are they in at the start, and what tells you so?',
     'Early on, the film keeps leaving the person at the window for a moment. What are those pictures? Who is in them, and how do they stand to each other? What do they do to the person at the window?',
     'In the room with the lamps: what does the one with the pale plate for a face do, and what does the main person do back? Why do you think they stop?',
     'What does the handle in the cabin do? Say every time it is used, and why.',
     'There is a woman in a tall hat. Say every time we see her and what happens to her. Who or what is after her? What has she to do with the main person?',
     'What is the thing in the tunnel? What does it want? How does it relate to the tunnel?',
     'How did the main person try to get away from it, step by step?',
     'What happens to their small ship in the end? What is the place it ends up on like, and who might have made it?',
     'Why does the thing in the tunnel not follow them there?',
     'Late in the film the main person lays a hand on a wall. Say in order what comes after that. Was anybody in it whom you had seen before? What do you think they learned?',
     'After that a small light goes on and off. What is that, had you seen anything like it before, and does anybody notice?',
     'What is happening in the last scene before the strip of colours, and how does it feel?',
     'Where were you lost, and where were you bored?',
     'Which three pictures would you remember tomorrow?']
def main():
    a = sys.argv[1:]; cut, name = a[0], a[1]; fps = int(a[a.index('--fps') + 1]) if '--fps' in a else 4; ask_ = [q for q in open(a[a.index('--ask') + 1]).read().splitlines() if q.strip()] if '--ask' in a else Q; out = ROOT / f'out/shift/reads/{name}'; out.mkdir(parents=True, exist_ok=True)
    fr = pathlib.Path(tempfile.mkdtemp(prefix='fr_')); c = cv2.VideoCapture(cut); rate = round(c.get(5)); j = k = 0
    while True:
        ok, x = c.read()
        if not ok: break
        if j % (rate // fps) == 0: cv2.imwrite(str(fr / f'f_{k:05d}.png'), cv2.resize(x, (384, 216), interpolation=cv2.INTER_AREA)); k += 1
        j += 1
    base = pathlib.Path(tempfile.mkdtemp(prefix='film_')); p = reader.pack_film(fr, ask_, [f'{n} ({x:.0f} s): {clock.KNOWS[i]}' for i, a_, b_, x, n in clock.SEGS], out_dir=base / 'sheets', fps=fps, cols=5, cell_w=384, per_sheet=20); shutil.rmtree(fr)
    side = pathlib.Path(p['director']); keep = out / 'pack'; shutil.rmtree(keep, ignore_errors=True); shutil.move(str(side), str(keep))
    print(len(p['sheets']), 'sheets in', p['dir'], flush=True)
    def ask(text, sid=None):
        cmd = ['claude', '-p', text, '--allowedTools', 'Read', '--output-format', 'json', '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}'] + (['--resume', sid] if sid else [])
        r = subprocess.run(cmd, cwd=p['dir'], capture_output=True, text=True, timeout=3000)
        if r.returncode: raise SystemExit(r.stderr[-800:] + r.stdout[-800:])
        d = json.loads(r.stdout); return d['result'], d['session_id']
    text = p['prompt'].replace('they hold every frame of the film in order', f'they hold the film in order, {fps} frames for each second of it').replace('You know nothing about it', 'It has sound, which you will not hear. You know nothing about it')
    n, sid = ask(text); (out / 'narration.md').write_text(n); print('narration', len(n), flush=True)
    b, _ = ask((keep / 'QUESTIONS.txt').read_text(), sid); (out / 'answers.md').write_text(b); print('answers', len(b))
if __name__ == '__main__': main()
