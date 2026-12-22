"""Does a film flash? Measured the way the accessibility guideline is written: a flash is a pair of opposite changes of a tenth of full brightness;
more than three in a second, over more than a quarter of any patch a third of the frame across, is over the limit.   uv run python saga/flash.py FILM ...
An average over the whole frame, or over big blocks, hides it: the round 2 fall read 11% that way and 43% this way."""
import cv2,sys,numpy as np
def run(f):
    c=cv2.VideoCapture(f);fps=c.get(5);F=[]
    while True:
        k,x=c.read()
        if not k:break
        x=cv2.resize(x,(160,90),interpolation=cv2.INTER_AREA)[...,::-1]/255.
        F.append(np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)@[.2126,.7152,.0722])
    F=np.array(F);ext=F[0].copy();d=np.zeros_like(ext);T=np.zeros(F.shape,bool)
    for i in range(1,len(F)):
        up=F[i]-ext>=.1;dn=ext-F[i]>=.1;t=(up&(d<=0))|(dn&(d>=0));T[i]=t
        d=np.where(up,1,np.where(dn,-1,d));ext=np.where(t|((d>0)&(F[i]>ext))|((d<0)&(F[i]<ext)),F[i],ext)
    w=int(fps);C=np.cumsum(T,0);sec=(C[w:]-C[:-w])>=7
    # worst share of any window a third of the frame each way (about ten degrees of view)
    k=np.ones((30,53),np.float32)/1590;loc=np.array([cv2.filter2D(s.astype(np.float32),-1,k,borderType=cv2.BORDER_CONSTANT).max() for s in sec])
    a=sec.mean((1,2));bad=np.where(loc>.25)[0];print(f.split('/')[-1],'whole frame %.1f%%'%(100*a.max()),'worst local window %.0f%%'%(100*loc.max()),'at frame',int(loc.argmax()),'frames over the limit',(int(bad.min()),int(bad.max()+w)) if len(bad) else 'none')
for f in sys.argv[1:]:run(f)
