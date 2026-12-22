"""Does a film flash? Measured the way the accessibility guideline is written: a flash is a pair of opposite changes of a tenth of full brightness;
more than three in a second, over more than a quarter of any patch a third of the frame across, is over the limit.   uv run python saga/flash.py FILM ...
An average over the whole frame, or over big blocks, hides it: the round 2 fall read 11% that way and 43% this way.
So does a preview drawn on every second frame (23% there, 54% in the finished shot). And shots add up: two of 17% each made 41% across the cut between them. Measure every frame, and measure the finished cut.
A film of a second or less is held on its last frame until there is a second to look at.   uv run python saga/flash.py --test"""
import cv2,sys,numpy as np
LIMIT=.25
def light(x):
    x=cv2.resize(x,(160,90),interpolation=cv2.INTER_AREA)[...,::-1]/255.
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)@[.2126,.7152,.0722]
def read(f):
    c=cv2.VideoCapture(f);fps=c.get(5);F=[]
    while True:
        k,x=c.read()
        if not k:break
        F.append(light(x))
    if not F:sys.exit('flash.py: nothing to read in '+f)
    return np.array(F),fps
def measure(F,fps):
    """F: frames of relative luminance. Gives, for every second that can be looked at, the share of the frame that flashes and the worst share of any patch"""
    w=int(fps)
    if len(F)<=w:F=np.concatenate([F,np.repeat(F[-1:],w+1-len(F),0)])
    ext=F[0].copy();d=np.zeros_like(ext);T=np.zeros(F.shape,bool)
    for i in range(1,len(F)):
        up=F[i]-ext>=.1;dn=ext-F[i]>=.1;t=(up&(d<=0))|(dn&(d>=0));T[i]=t
        d=np.where(up,1,np.where(dn,-1,d));ext=np.where(t|((d>0)&(F[i]>ext))|((d<0)&(F[i]<ext)),F[i],ext)
    C=np.cumsum(T,0);sec=(C[w:]-C[:-w])>=7
    # worst share of any window a third of the frame each way (about ten degrees of view)
    k=np.ones((30,53),np.float32)/1590;loc=np.array([cv2.filter2D(s.astype(np.float32),-1,k,borderType=cv2.BORDER_CONSTANT).max() for s in sec])
    return sec.mean((1,2)),loc
def run(f):
    F,fps=read(f);a,loc=measure(F,fps);bad=np.where(loc>LIMIT)[0];print(f.split('/')[-1],'whole frame %.1f%%'%(100*a.max()),'worst local window %.0f%%'%(100*loc.max()),'at frame',int(loc.argmax()),'frames over the limit',(int(bad.min()),int(bad.max()+int(fps))) if len(bad) else 'none')
def test():
    def clip(n,period,on=.8):                                             # the left half of the frame goes on and off every `period` frames
        F=np.full((n,90,160),.02)
        for i in range(n):
            if period and i//period%2:F[i,:,:80]=on
        return F
    say=lambda *q:bool(measure(clip(*q),24)[1].max()>LIMIT)
    got=dict(six_a_second=say(72,2),two_a_second=say(72,6),still=say(72,0),faint=say(72,2,.10),one_second=say(24,2),one_second_calm=say(24,6),third_of_a_second=say(8,1));print(got)
    assert got==dict(six_a_second=True,two_a_second=False,still=False,faint=False,one_second=True,one_second_calm=False,third_of_a_second=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:test()
    else:
        for f in sys.argv[1:]:run(f)
