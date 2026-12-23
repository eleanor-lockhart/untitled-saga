"""The whole film as ONE file, on a page from which a phone can save it.   uv run python saga/kit/onefile.py FILM "Title" [--from CUT]
Ellie asked for this twice: no list of reels, one film, in the hand. -> out/FILM/onefile/: index.html, poster.jpg, a 720p film of less than 32 MB (it plays in the page and is what a phone wants), and a 1080p one in parts of 30 MB which the page puts together again.
Also out/FILM/TITLE.mp4 (the best there is, for a local link). CUT: the joined cut to take, out/FILM/cuts/CUT.mp4 (default: master; make it with  make.join(film, out, 'master', 1920, crf='15', preset='slow')  or  make.py FILM join master --w 1920 --crf 15).

What a page can hold (claude-artifacts, December 2026): 32 MiB a file, 64 MiB a call, 256 MiB in one version. A browser app on a phone saves up to 200 MiB. So the 1080p one is kept under 190 MB, however long the film is.
What it taught, the first time: she opened the page while the parts were still going up, and her phone froze at 240 MB. Give nobody a link before every file is there, and never offer a button for a file that is not. (The page asks for the last part before it shows the second button.)
Saving needs the capability `downloads` declared on the artifact. A file with more than one hard link is refused; one that begins like a video needs a video's name."""
import sys, json, subprocess, pathlib, math
KIT = pathlib.Path(__file__).resolve().parent; ROOT = KIT.parents[1]; PART, SMALL, BIG = 30_000_000, 31_600_000, 188_000_000
def sh(*a): subprocess.run([str(x) for x in a], check=True)
def length(p): return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)], capture_output=True, text=True, check=True).stdout)
def fit(src, dst, w, size, audio, preset='slower'):
    """two passes, so that it fits and uses all it may"""
    s = length(src); v = int(size * 8 / s * .985 - audio * 1000); log = dst.with_suffix('.pass'); q = ['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-vf', f'scale={w}:-2:flags=lanczos', '-c:v', 'libx264', '-preset', preset, '-tune', 'animation', '-b:v', v, '-maxrate', v * 4, '-bufsize', v * 8, '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-threads', '10', '-passlogfile', log]
    sh(*q, '-pass', 1, '-an', '-f', 'null', '/dev/null'); sh(*q, '-pass', 2, '-c:a', 'aac', '-b:a', f'{audio}k', '-movflags', '+faststart', dst); [p.unlink() for p in dst.parent.glob(log.name + '*')]; n = dst.stat().st_size; print(dst.name, n, 'bytes', '%.0f kb/s' % (n * 8 / s / 1000)); assert n < size * 1.02; return n
def main(film, title, cut='master', poster=None):
    out = ROOT / 'out' / film; src = out / f'cuts/{cut}.mp4'; d = out / 'onefile'; d.mkdir(exist_ok=True); [p.unlink() for p in d.iterdir()]; slug = ''.join(c if c.isalnum() else '-' for c in title.lower()).strip('-'); s = length(src)
    a = d / f'{slug}-720p.mp4'; na = fit(src, a, 1280, SMALL, 96); b = out / f'{slug}-1080p.mp4'; big = min(BIG, src.stat().st_size); nb = fit(src, b, 1920, big, 160); raw = b.read_bytes(); parts = []
    for k in range(math.ceil(nb / PART)): p = d / (f'{slug}-hd{k}.mp4' if k == 0 else f'{slug}-hd{k}.bin'); p.write_bytes(raw[k * PART:(k + 1) * PART]); parts.append(p.name)
    sh('ffmpeg', '-y', '-loglevel', 'error', '-ss', poster if poster is not None else s * .4, '-i', src, '-frames:v', 1, '-vf', 'scale=1280:-2', '-q:v', 3, d / 'poster.jpg')
    long_ = f'{int(s // 60)} minutes' + (f' {round(s % 60)} seconds' if s % 60 >= 1 else ''); F = dict(small=dict(name=f'{title} 720p.mp4', total=na, parts=[a.name]), big=dict(name=f'{title} 1080p.mp4', total=nb, parts=parts))
    h = (KIT / 'onefile.html').read_text()
    for k, v in dict(TITLE=title, LONG=long_, SMALL=a.name, SAYS=f'The whole film, {long_}. Watch it here, or save it as one MP4.', SMB=round(na / 1e6), BMB=round(nb / 1e6), FILES=json.dumps(F), PART=PART, LAST=parts[-1]).items(): h = h.replace(f'__{k}__', str(v))
    assert '__' not in h.replace('__proto__', ''), 'something was not filled in'; (d / 'index.html').write_text(h); print(d, len(list(d.iterdir())), 'files,', round(sum(p.stat().st_size for p in d.iterdir()) / 1048576, 1), 'MiB'); return d
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; o = dict(zip(sys.argv[1:], sys.argv[2:])); main(a[0], a[1], o.get('--from', 'master'), float(o['--poster']) if '--poster' in o else None)
