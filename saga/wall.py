"""The wall: draft pictures put up for Ellie to mark, one question to a board.

    uv run python saga/wall.py build            -> out/wall/ (index.html and the pictures, ready to publish as a private page)
    uv run python saga/wall.py read marks.json  -> what she said, as text to paste into saga/TASTE.md

A board is saga/wall/<id>.json: {title, ask, note, pics: [{src, name, maker, alt, made: 'code' | 'generated' | 'print', clip?: a silent looping mp4}]}. The order on the page is
shuffled once from the board's id and the makers stay hidden until she finishes. A generated picture must also carry model, prompt and date, and says
so in what she sees at the end. marks.json is {marks, boards, asks}: each {id: document}, from the page's database or its Copy button.
Pictures from a generator are never committed and never go in a film; a board's json is the record that they were looked at."""
import sys, json, random, shutil, subprocess
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).parents[1]; SRC = ROOT / 'saga/wall'; OUT = ROOT / 'out/wall'

def load():
    """every board, newest first, with its pictures in the shuffled order and numbered p01, p02..."""
    B = []
    for f in sorted(SRC.glob('*.json'), reverse=True):
        b = json.loads(f.read_text()); b['id'] = f.stem; P = b['pics']
        for p in P:
            if p['made'] not in ('code', 'generated', 'print'): raise SystemExit(f'{f.name}: {p["name"]}: made must be code, generated or print')
            if p['made'] == 'generated' and not all(p.get(k) for k in ('model', 'prompt', 'date')): raise SystemExit(f'{f.name}: {p["name"]}: a generated picture needs model, prompt and date')
            if not (ROOT / p['src']).exists(): raise SystemExit(f'{f.name}: no such picture: {p["src"]}')
        random.Random(f.stem).shuffle(P)
        for i, p in enumerate(P, 1): p['id'] = f'p{i:02d}'
        B.append(b)
    return B

def build():
    shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True); D = []
    for b in load():
        Q = []
        for p in b['pics']:
            im = Image.open(ROOT / p['src']).convert('RGB'); k = min(1600 / im.width, 1200 / im.height)
            im = im.resize((im.width * int(k), im.height * int(k)), Image.NEAREST) if k >= 2 else im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS) if k < 1 else im
            f = f"{b['id']}_{p['id']}.jpg"; im.save(OUT / f, quality=90, subsampling=0)
            clip = {}
            if p.get('clip'): clip = {'v': f[:-3] + 'mp4'}; subprocess.run(['ffmpeg', '-v', 'error', '-i', ROOT / p['clip'], '-an', '-map_metadata', '-1', '-vf', 'scale=min(1280\\,iw):-2', '-c:v', 'libx264', '-crf', '23', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT / clip['v']], check=True)
            Q.append(dict(**clip, id=p['id'], f=f, alt=p['alt'], name=p['name'], maker=p['maker'] + (f" Image generator: {p['model']}." if p['made'] == 'generated' else '')))
        D.append(dict(id=b['id'], title=b['title'], ask=b['ask'], note=b['note'], pics=Q))
    (OUT / 'index.html').write_text((SRC / 'wall.html').read_text().replace('__DATA__', json.dumps(D).replace('<', '\\u003c')))
    print(OUT, len(D), 'boards', sum(f.stat().st_size for f in OUT.iterdir()) // 1024, 'KB'); print(*sorted(f.name for f in OUT.iterdir()), sep='\n')

def read(f):
    S = json.loads(Path(f).read_text())
    for b in load():
        st = S.get('boards', {}).get(b['id'], {}); M = {p['id']: S.get('marks', {}).get(f"{b['id']}.{p['id']}", {}) for p in b['pics']}
        if not any(m.get('v') for m in M.values()): continue
        print(f"## {b['title']}: {b['ask']}\n")
        for v, t in (('keep', 'Kept'), ('steal', 'Stole a bit'), ('kill', 'Killed'), (None, 'Not marked')):
            for p in b['pics']:
                m = M[p['id']]
                if (m.get('v') or None) != v: continue
                late = ' (changed after the makers were shown)' if st.get('done') and m.get('at', '') > st['done'] else ''
                print(f"- **{t}**{' THE ONE:' if st.get('best') == p['id'] else ':'} {p['name']} [{p['made']}, `{p['src']}`]{late}. {m.get('note', '')}".rstrip())
                for q in m.get('pins', []): print(f"  - at {q['x']:.2f} across, {q['y']:.2f} down: {q.get('t') or '(no words)'}")
        if st.get('best') == 'none': print('- She would take none of them.')
        if st.get('next'): print(f"\nNext round: {st['next']}")
        print()
    for a in S.get('asks', {}).values(): print('Asked for:', a['t'])

if __name__ == '__main__':
    if sys.argv[1:2] == ['build']: build()
    elif sys.argv[1:2] == ['read'] and len(sys.argv) == 3: read(sys.argv[2])
    else: sys.exit(__doc__)
