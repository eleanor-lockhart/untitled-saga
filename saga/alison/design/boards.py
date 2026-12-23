"""writes the three boards for the wall, and the record of what was asked of generators (all private)"""
import sys, pathlib as _p; sys.path.insert(0, str(_p.Path(__file__).resolve().parent))
import json,glob,os,hashlib,pathlib,re
R=pathlib.Path(__file__).resolve().parents[3]; G='saga/boards/round3/gen/'; O='out/alison/design/'
H={'al_average.png':'DHrFLV9DFXwMzIRsCfd8','al_uniform.png':'9gBW7DTr90eV8YP7havn','al_wall.png':'QXHdOn1HqjruKyCNgP3Y','al_scars.png':'TO7IwlXzkaRHo18L6sDy','al_away.png':'pwQ7uNUqey42BItERMAV','al_parts.jpg':'2E53Vp6O6a8WTL0GOW2m','cr_average.png':'MPOk5vx6DLbrsaYiRNII','cr_rings.png':'bugm0HxXu2aU01TX21BE','cr_garden.jpg':'mcI6teMsjtLZB1TRjfJ9','cr_tags.png':'5199ftRGSz3sbgmQxoAY','cr_mended.png':'g5j9fG7MvkrojgOMwoks','sh_average.png':'ZfhGSLitaf2y4d1ZVN5R','sh_fan.jpg':'szdmZ4bib4bZAIMCFj4Z','sh_bell.png':'FsEwEV2tB3tOfAvaXmJf','sh_liner.jpg':'2RzrcUf9sJCydars5rtV'}
req=R/'saga/boards/round3/requests.json'
if not req.exists():
    T=max(glob.glob(os.path.expanduser('~/.claude/projects/*/*.jsonl')),key=os.path.getmtime); got={}
    def walk(o):
        if isinstance(o,str):
            if o.startswith('{') and '"historyId"' in o:
                try: walk(json.loads(o))
                except ValueError: pass
        elif isinstance(o,dict):
            if o.get('historyId') and o.get('prompt') and o.get('modelDisplayName'): got[o['historyId']]=(o['modelDisplayName'],o['prompt'])
            for v in o.values(): walk(v)
        elif isinstance(o,list):
            for v in o: walk(v)
    for l in open(T,errors='replace'):
        if 'historyId' in l: walk(json.loads(l))
    req.write_text(json.dumps([dict(file=f,model=got[h][0],date='2026-12-22',openart_history=h,sha256=hashlib.sha256((R/G/f).read_bytes()).hexdigest(),prompt=got[h][1],started_from=[]) for f,h in H.items()],indent=1))
Q={r['file']:r for r in json.loads(req.read_text())}
def gen(f,name,maker,alt): r=Q[f]; return dict(src=G+f,name=name,maker=maker,alt=alt,made='generated',model=r['model'],prompt=r['prompt'],date=r['date'])
def our(f,name,maker,alt): return dict(src=O+f,name=name,maker='Ours, in code. '+maker,alt=alt,made='code')
def board(id,title,ask,note,pics): (R/f'saga/wall/{id}.json').write_text(json.dumps(dict(title=title,ask=ask,note=note,pics=pics),indent=1)); print(id,len(pics))
AL=[gen('al_average.png','The Buckle','The expected answer, hung on purpose.','A woman with a blunt red bob, run black eye make-up and a tall buckled collar'),
 gen('al_uniform.png','Somebody Else’s Uniform','She is aboard on false pretences, so the uniform was made for somebody else. A paler square where a name patch was.','A smiling woman in a white officer’s jacket and cap, red hair escaping'),
 gen('al_wall.png','Wrong Way Up','Magnetic heels, no down.','A red-haired woman walks along the wall of a corridor, hair floating'),
 gen('al_scars.png','Seven Studs','Something was done to her, and she wears it.','A woman with one side of her head shaved, a row of studs behind the ear'),
 gen('al_away.png','Not Here','On the drug. (The doubled outline that was asked for did not come.)','A red-haired woman lies awake in a dark bunk beside an inhaler'),
 gen('al_parts.jpg','Bored','She takes a pistol apart without touching it.','A bored woman at a table with parts of a pistol hanging in the air')]
from alison_ours import OURS; AL+=[our(*o) for o in OURS]
board('08-alison','Alison','Is one of these her?','Take her in parts if you like: "that hair, that jacket, that face" is a complete answer. One thing to decide: until now green has belonged to the witch alone. Should Alison have green eyes all the same?',AL)
board('09-the-crewmate','The friend on the freighter','Which of them would you want to know more about?','One of these is kind to Alison and does not live through the film. Each has something about them that nobody explains. The ones you do not pick can still be the rest of the crew.',[
 gen('cr_average.png','The Flask','The expected answer, hung on purpose.','A broad laughing engineer with goggles holds out a steaming flask'),
 gen('cr_rings.png','Turned on a Lathe','Rings like the ones in the tunnel, all over, and one that was never closed.','A tall bald person covered in fine ring tattoos'),
 gen('cr_garden.jpg','The Garden','The air is fine. They wear it anyway.','A delighted person in a glass helmet full of moss, flowers and a moth'),
 gen('cr_tags.png','Every Ship She Left','One tag from each ship, and one of them burnt.','A laughing older woman with metal tags tied in a cloud of white hair'),
 gen('cr_mended.png','The Kinder Half','Half of him was broken and mended, and that half smiles more.','A tired man, half of whose face is mended white porcelain, with a paper bird'),
 our('crew_1.png','The One Who Draws','She draws everybody. One plate she will not show. Weakest: the drawings are a bit like signs.','An older woman floats among glass plates with glowing sketches, one held against her chest'),
 our('crew_2.png','Two Pairs of Boots','The empty pair comes too. Weakest: his smile is nearer sly than tender.','A tall man in blue with an empty pair of boots walking beside him on a cord')])
board('10-the-aurora-sunset','The Aurora Sunset','Which ship is this?','It coasts with its engine off, everybody inside is weightless, and to slow down it has to turn round and fire forwards.',[
 gen('sh_average.png','Racing Stripe','The expected answer, hung on purpose.','A freighter with a painted sunset stripe and rows of containers'),
 gen('sh_fan.jpg','The Fan','The name is its own heat.','A tiny ship with a glowing fan of radiators inside a vast ringed tunnel'),
 gen('sh_bell.png','Backwards','Seen from the way it is going.','A huge glowing engine bell, with a chapel-like tower far behind it, in a tunnel of rings'),
 gen('sh_liner.jpg','The Liner','It was beautiful once and now it hauls.','A gothic liner with arched windows and cargo pods clamped to it'),
 our('ship_1.png','Half a Sun','Radiators that glow by the engine’s heat; one blade cold and laced up again. Weakest: may read as a shell.','A long ship with a glowing half-sun of radiator blades and bars below it like a reflection'),
 our('ship_2.png','Turning Round','The same ship three times: nose first, turning, and braking. Weakest: may read as three ships.','A ship in a violet tunnel fires its engine in the direction it is going'),
 our('ship_3.png','The Curtain','The way to the engine is an open deck under a wall of heat. Weakest: the crew house is very much a coffin.','A ship with a tall glowing curtain of radiators, a tiny walker on the deck beneath it')])
