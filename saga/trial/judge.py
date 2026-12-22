"""The blind pairs. C against A and C against B on six frames, and three of them again with the sides swapped, to see how steady the judge is.

    uv run python saga/trial/judge.py make out/trial/final     out/trial/judge/ and the held key PAIRS.json
    uv run python saga/trial/judge.py score '<the text the page gives back>'            wins, steadiness, and what was said"""
import sys, json, random, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from PIL import Image
T = Path(__file__).parents[2] / 'out/trial'

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which one goes in?</title>
<meta name="claude:search" content="A picture judging page. It shows fifteen pairs of dark engraved film frames, one pair at a time, each under the line it is meant to say; the viewer picks one of the two and may note what is wrong with the other. Picks are saved as they are made. Also known as: blind comparison, A/B picture test.">
<style>
*{box-sizing:border-box;min-width:0}
body{margin:0;background:#0a0a12;color:#e8ecf4;font:17px/1.5 Georgia,'Times New Roman',serif;padding:16px max(16px,3vw) 40px;overflow-x:clip}
h1{font-size:clamp(24px,3vw,36px);line-height:1.1;font-weight:400;margin:2px 0 10px;text-wrap:balance}
p{margin:0 0 12px;color:#9aa3b8;max-width:68ch}#say{color:#ffd870;min-height:1.5em;margin:0}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}@media(max-width:760px){.two{grid-template-columns:minmax(0,1fr)}}
figure{margin:0}.look{all:unset;display:block;cursor:zoom-in;outline-offset:3px}.look:focus-visible{outline:2px solid #59d8f0}
img{width:100%;aspect-ratio:16/9;display:block;border:2px solid #2e2a5e;background:#12131f}figure.on img{border-color:#ffd870}
.b{font:inherit;min-height:46px;background:#1a1c3a;color:#e8ecf4;border:1px solid #5a5f72;padding:8px 18px;border-radius:3px;cursor:pointer}.b:hover,.b:focus-visible{border-color:#ffd870;outline:none}
.b[aria-pressed=true]{background:#ffd870;color:#0a0a12;border-color:#ffd870}.b:disabled{opacity:.4;cursor:default}figure .b{width:100%;margin-top:8px}
.row{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 0;align-items:start}
textarea{flex:1 1 300px;font:inherit;background:#12131f;color:inherit;border:1px solid #5a5f72;border-radius:3px;padding:10px;min-height:76px}
#big{position:fixed;inset:0;background:#0a0a12;border:0;padding:0;width:100vw;height:100dvh;max-width:none;max-height:none;cursor:zoom-out}#big[open]{display:grid;place-items:center}#big img{width:auto;max-width:100vw;max-height:100dvh;border:0}
</style></head><body><main id="m"><h1>Loading the pairs</h1></main><p id="say" role="status"></p><dialog id="big"><img alt="Full size"></dialog>
<script>{
const Q=__DATA__,KEY='saga-trial-picks',$=i=>document.getElementById(i),m=$('m'),big=$('big'),say=t=>$('say').textContent=t;
let A={},i=0,db=null,busy={};
try{A=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}};
async function send(id){                                  // one write at a time for each pair; the newest wins
  keep();if(!db)return;if(busy[id]){busy[id]=2;return}busy[id]=1;
  try{await db.doc('picks/'+id).set({...A[id],at:new Date().toISOString()});say('Saved.')}catch(e){say('Could not save online. Your picks are kept in this browser; there is a Copy button at the end.')}
  const again=busy[id]==2;busy[id]=0;if(again)send(id)}
big.onclick=()=>big.close();
function show(){say('');if(i>=Q.length)return done();const q=Q[i],a=A[q.id]||{};
  m.innerHTML=`<p>Pair ${i+1} of ${Q.length}</p><h1>${q.line}</h1><p>The frame has to say that without words. Only the light differs. Which one goes in the film? Tap a picture to see it full size.</p>
  <div class="two">${[1,2].map(s=>`<figure class="${a.pick==s?'on':''}"><button class="look" data-z="${s}" aria-label="Picture ${s}, full size"><img src="${q.id}_${s}.jpg" alt="Picture ${s}"></button><button class="b" data-p="${s}" aria-pressed="${a.pick==s}">Picture ${s} goes in</button></figure>`).join('')}</div>
  <div class="row"><button class="b" data-p="0" aria-pressed="${a.pick==='0'}">No real difference</button><textarea id="why" aria-label="What is wrong with the other one" placeholder="What is wrong with the other one? Optional, a few words."></textarea></div>
  <div class="row"><button class="b" id="back" ${i?'':'disabled'}>Back</button><button class="b" id="next">Next</button></div>`;
  const w=$('why');w.value=a.why||'';let t;
  w.oninput=()=>{A[q.id]={...A[q.id],why:w.value};keep();clearTimeout(t);t=setTimeout(()=>send(q.id),900)};
  m.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>{A[q.id]={pick:b.dataset.p,why:w.value};send(q.id);
    m.querySelectorAll('[data-p]').forEach(c=>c.setAttribute('aria-pressed',c==b));m.querySelectorAll('figure').forEach(f=>f.classList.toggle('on',f.contains(b)))});
  m.querySelectorAll('[data-z]').forEach(b=>b.onclick=()=>{big.firstChild.src=`${q.id}_${b.dataset.z}.jpg`;big.showModal()});
  $('back').onclick=()=>{i--;show()};$('next').onclick=()=>{if(!A[q.id]?.pick){say('Pick one first, or "No real difference".');return}i++;show();scrollTo(0,0)}}
function done(){m.innerHTML=`<h1>That is all of them. Thank you.</h1><p id="end"></p><div class="row"><button class="b" id="back">Back</button><button class="b" id="copy">Copy my picks</button></div>`;
  $('end').textContent=db?'Your picks are saved. Tell Claude you have finished.':'Copy your picks and paste them to Claude.';$('back').onclick=()=>{i=Q.length-1;show()};
  $('copy').onclick=async()=>{try{await navigator.clipboard.writeText(JSON.stringify(A));say('Copied.')}catch(e){say('The browser refused to copy.')}}}
const begin=()=>{i=Q.findIndex(q=>!A[q.id]?.pick);if(i<0)i=Q.length;show()};
begin();
(async()=>{db=await (self.claude?.use?.('db')??null);if(!db){return}
  try{const s=await db.collection('picks').get(),had=Object.keys(A).length;s.docs.forEach(d=>{if(!A[d.id])A[d.id]=d.data()});if(!had&&s.docs.length)begin();
    for(const id of Object.keys(A))if(!s.docs.some(d=>d.id==id))send(id)}catch(e){say('Could not read saved picks; carry on, they are kept in this browser.')}})();
}</script></body></html>"""

def make(src):
    import scene
    R = random.SystemRandom(); key = json.loads((T / 'KEY.json').read_text()); src = Path(src)
    def jpg(arm, n):
        b = io.BytesIO(); Image.open(src / key[arm] / f'{n}.png').convert('RGB').save(b, 'JPEG', quality=93, subsampling=0); return b.getvalue()
    P = []
    for o in 'AB':                                                                       # C is on the left in exactly three of six, against each
        L = [1, 1, 1, 0, 0, 0]; R.shuffle(L); P += [dict(frame=n, other=o, c='1' if L[n - 1] else '2') for n in range(1, 7)]
    R.shuffle(P); again = [dict(p, c='2' if p['c'] == '1' else '1', again=True) for p in R.sample(P[:9], 3)]; tail = P[9:] + again; R.shuffle(tail); P = P[:9] + tail
    for k, p in enumerate(P): p['id'] = f'q{k + 1:02d}'
    U = {(a, n): jpg(a, n) for a in 'ABC' for n in range(1, 7)}
    J = T / 'judge'; J.mkdir(exist_ok=True)
    for p in P:
        for side in '12': (J / f"{p['id']}_{side}.jpg").write_bytes(U['C' if side == p['c'] else p['other'], p['frame']])
    D = [dict(id=p['id'], line=scene.LINES[p['frame']]) for p in P]
    (T / 'PAIRS.json').write_text(json.dumps(P, indent=1)); (J / 'index.html').write_text(PAGE.replace('__DATA__', json.dumps(D))); print(J, sum(f.stat().st_size for f in J.iterdir()) // 1024, 'KB')

def score(txt):
    A = json.loads(txt); P = json.loads((T / 'PAIRS.json').read_text()); first = {}
    for p in P:
        a = A.get(p['id'], {}); v = {'0': 'same', p['c']: 'C'}.get(a.get('pick'), p['other']) if a else '(none)'; p['v'] = v
        if not p.get('again'): first[p['frame'], p['other']] = v
        print(p['id'], 'frame', p['frame'], 'C against', p['other'], '->', v, '(again)' if p.get('again') else '', '|', a.get('why', ''))
    for o in 'AB': print(f'C beats {o} on', sum(first[n, o] == 'C' for n in range(1, 7)), 'of 6; the bar is 5')
    print('steady on', sum(p['v'] == first[p['frame'], p['other']] for p in P if p.get('again')), 'of 3 repeats')

if __name__ == '__main__': dict(make=make, score=score)[sys.argv[1]](sys.argv[2])
