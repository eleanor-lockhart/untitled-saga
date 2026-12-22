"""The public gallery: index.html, and one page per work with a preview card, so any piece can be shared by its own link.

    uv run python saga/gallery.py        then commit and push; GitHub Pages rebuilds in about a minute

To add something: put the file in saga/demos/ and a row in WORKS. A row whose file does not exist yet is left out."""
import html
from pathlib import Path
import cv2
from burin import PAL
ROOT = Path(__file__).parents[1]; URL = 'https://eleanor-lockhart.github.io/untitled-saga/'
# slug, file, poster (for a film), title, one line, alt text
WORKS = [
    ('found', 'found.mp4', 'found.png', 'Found', 'A light is kept. A light comes looking. Thirty-two seconds, with sound.', 'A witch in a searchlight, her eyes lit in the shadow of her hat'),
    ('the-keeper', 'the_keeper.png', None, 'The Keeper', 'By the light of her own lamp.', 'Close view of a green-skinned witch in a wide hat, lit from below by a lamp, with a banded planet behind her'),
    ('the-pastor', 'the_pastor.png', None, 'The Pastor', 'His halo is a searchlight.', 'A faceless preacher in a wide hat stands in a boat in a cypress swamp, holding a red cross, a searchlight blazing behind his head'),
    ('found-still', 'found.png', None, 'Found, a frame', 'She lets it.', 'A witch in a hard white searchlight, only her eyes visible in the shadow of her hat'),
    ('turnaround', 'turnaround.png', None, 'Turnaround', 'One model, four sides.', 'The same witch seen from the front, three-quarter, side and back'),
]
CSS = ':root{' + ''.join(f'--r{i:X}:{c};' for i, c in enumerate(PAL)) + '''}
*{box-sizing:border-box}body{margin:0;background:var(--r0);color:var(--rA);font:17px/1.55 Georgia,"Iowan Old Style","Palatino Linotype",serif}
main{max-width:1240px;margin:0 auto;padding:clamp(28px,6vw,72px) clamp(16px,4vw,40px) 64px}
h1{font-weight:400;font-size:clamp(2.4rem,7vw,4.6rem);line-height:1.02;letter-spacing:-.02em;margin:0 0 .35em}h1 a{color:inherit;text-decoration:none}
h2{font-weight:400;font-size:1.35rem;margin:.7em 0 0}p{margin:.25em 0;max-width:62ch;color:var(--r9)}a{color:var(--rF);text-underline-offset:3px}a:focus-visible{outline:2px solid var(--rF);outline-offset:4px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:44px 28px;margin:52px 0 64px}figure{margin:0}figure:first-child,figure.wide{grid-column:1/-1}
img,video{display:block;width:100%;height:auto;background:var(--r1)}figure h2 a{color:var(--rA);text-decoration:none}figure h2 a:hover{color:var(--rF)}
footer{border-top:1px solid var(--r2);padding-top:22px;font-size:.95rem}.strip{display:flex;gap:4px;margin-top:28px}.strip i{width:14px;height:9px}
@media(max-width:720px){.grid{grid-template-columns:minmax(0,1fr)}}'''
STRIP = '<div class="strip" aria-hidden="true">' + ''.join(f'<i style="background:var(--r{i:X})"></i>' for i in range(16)) + '</div>'
e = html.escape
def jpg(name, w):
    """a web copy of a plate: site/saga/<name>_<w>.jpg"""
    out = ROOT / f'site/saga/{Path(name).stem}_{w}.jpg'; out.parent.mkdir(parents=True, exist_ok=True); im = cv2.imread(str(ROOT / 'saga/demos' / name))
    if im.shape[1] > w: im = cv2.resize(im, (w, round(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); return out.relative_to(ROOT).as_posix(), im.shape[1], im.shape[0]
CREDIT = 'By Ellie Lockhart. Pictures, motion and sound are made by code that Claude, an AI model, writes for her, in sixteen colours. The setting, Kaledathela, was developed with Gemini, another. No image or video generator was used.'
def page(title, desc, body, url, card, alt, base='', video=None):
    pic, w, h = card; v = f'<meta property="og:video" content="{URL}{video}"><meta property="og:video:type" content="video/mp4">' if video else ''
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)}</title>
<meta name="description" content="{e(desc)}"><meta property="og:type" content="website"><meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(desc)}"><meta property="og:url" content="{url}">
<meta property="og:image" content="{URL}{pic}"><meta property="og:image:width" content="{w}"><meta property="og:image:height" content="{h}"><meta property="og:image:alt" content="{e(alt)}">{v}<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="{PAL[0]}"><link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' fill='%230a0a12'/%3E%3Crect x='5' y='4' width='6' height='8' fill='%23ffd870'/%3E%3C/svg%3E">
<style>{CSS}</style></head><body><main>{body}</main></body></html>'''
def media(f, poster, alt, base='', big=False):
    if poster: return f'<video controls playsinline preload="metadata" width="1920" height="1080" poster="{base}{jpg(poster, 1600)[0]}" aria-label="{e(alt)}" src="{base}saga/demos/{f}"></video>'
    p, w, h = jpg(f, 1920 if big else 1600); return f'<img src="{base}{p}" width="{w}" height="{h}" alt="{e(alt)}">'
def main():
    works = [w for w in WORKS if (ROOT / 'saga/demos' / w[1]).exists()]; figs = []
    for slug, f, poster, title, line, alt in works:
        m = media(f, poster, alt); m = m if poster else f'<a href="w/{slug}.html">{m}</a>'
        figs.append(f'<figure{" class=wide" if slug == "turnaround" else ""}>{m}<h2><a href="w/{slug}.html">{e(title)}</a></h2><p>{e(line)}</p></figure>')
        (ROOT / 'w').mkdir(exist_ok=True)
        body = f'<p><a href="../">Untitled Saga</a></p><figure style="margin-top:20px">{media(f, poster, alt, "../", True)}</figure><h1 style="margin-top:.5em">{e(title)}</h1><p>{e(line)}</p><p><a href="../saga/demos/{f}">Full-size file</a></p><footer><p>{CREDIT}</p>{STRIP}</footer>'
        (ROOT / f'w/{slug}.html').write_text(page(f'{title} · Untitled Saga', line, body, f'{URL}w/{slug}.html', jpg(poster or f, 1200), alt, video=f'saga/demos/{f}' if poster else None))
    desc = 'Low-dialogue animated films about a witch, a lamp, and the people looking for it.'
    body = f'''<h1>Untitled Saga</h1><p>{desc} Work in progress.</p><div class="grid">{''.join(figs)}</div>
<footer><p>{CREDIT}</p>
<p><a href="https://github.com/eleanor-lockhart/untitled-saga">Source and notes</a> · <a href="https://eleanor-lockhart.github.io/fablepaint/hex.html">Earlier films in this style</a></p>{STRIP}</footer>'''
    (ROOT / 'index.html').write_text(page('Untitled Saga', desc, body, URL, jpg('the_pastor.png', 1200), WORKS[2][5])); print(len(works), 'works')
if __name__ == '__main__': main()
