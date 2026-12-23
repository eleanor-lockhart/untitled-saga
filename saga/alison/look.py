"""python look.py NAME PER A B C ...: blocks as one sheet, PER pictures a row -> out/alison/look/NAME.png"""
import sys,subprocess,os,pathlib
R=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R/'saga/alison')); import clock
from PIL import Image,ImageDraw
n,P,G=sys.argv[1],int(sys.argv[2]),sys.argv[3:]; w=1280//P; h=w*9//16+2
sh=Image.new('RGB',(P*w,len(G)*h),(60,0,0)); d=ImageDraw.Draw(sh)
for r,i in enumerate(G):
    for k in range(P):
        t=clock.LEN[i]*(k+.5)/P; o=subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',str(R/f'out/alison/block/{i}.mp4'),'-frames:v','1','-vf',f'scale={w-2}:-2','-f','image2pipe','-c:v','png','-'],capture_output=True).stdout
        if o:
            import io; sh.paste(Image.open(io.BytesIO(o)).convert('RGB'),(k*w,r*h))
    d.text((3,r*h+3),i,fill=(255,255,0))
sh.save(R/f'out/alison/look/{n}.png')
