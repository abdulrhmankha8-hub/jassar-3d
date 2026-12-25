# all winter fabrics. The cloth is its own colour times one clean light map per body: no added light, so a dark thobe stays dark and
# every part of it keeps the same hue. Face, hands, shoes, hanger and the outline come from the existing pictures untouched.
import os,sys,re;sys.path.insert(0,'klik-live')
from recol import *
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor as X
js=open(sys.argv[1],encoding='utf8').read();j=js[js.index('var NEWT = ['):];j=j[:j.index('\n  ];')]
COL={a:eval(c) for a,c in re.findall(r"\['winter_(\w+)', .*?(\[\d+,\d+,\d+\])\]",j)}
STR={'ramli':1,'fahmi':.8,'bunni_muqallam':4,'shokolata':.8,'fahmi_aswad':.7,'bunni_ramadi':.6,'ramadi_dakin':.6,'ramadi_muqallam':3,'royal':1.3,'ghaith':.8,'layali':1.5,'wahaj':-1.3,'titanium':1.3,'lail':.5}
OUT='klik-live/out3/';Y=np.array([.2126,.7152,.0722])
def save(rgb,a,p):
    os.makedirs(os.path.dirname(p),exist_ok=True)
    x=np.dstack([np.clip(srgb(np.clip(rgb,0,1)),0,1),a]);Image.fromarray((x*255+.5).astype(np.uint8),'RGBA').save(p,'WEBP',quality=92,alpha_quality=95,method=5,use_sharp_yuv=True)
def mblur(v,m,s): return nd.gaussian_filter(v*m,s)/np.maximum(nd.gaussian_filter(m*1.,s),1e-3)
def kind(k):
    A,al=rd(k,'dahna');B,_=rd(k,'atma');s=light(A,B,L('dahna'),L('atma'));d=k.replace('_','/')
    W,_=rd(k,'titanium');rest=np.clip(A-s[...,None]*L('dahna'),0,None)
    st=np.clip(((W-rest)*L('titanium')).sum(-1)/(L('titanium')**2).sum(),0,None);m=(al>.9)&(s>.25)
    r=np.where(m,st/np.maximum(s,.05),1);r=np.clip(r/np.maximum(mblur(r,m,9),.05),.6,1.6);r=np.where(m,r,1)
    core=nd.gaussian_filter(nd.binary_erosion((s>.3)&(al>.9),iterations=2)*1.,1.);m2=core>.5
    lum=np.clip((A@Y)/(L('dahna')@Y),.02,None);lum/=np.median(lum[m2])          # light on the cloth, 1 = its own colour
    lo=np.exp(mblur(np.log(lum),m2,14));de=lum/np.maximum(lo,.05)                # broad light / folds and seams
    def shade(c):
        k=1-min(1,(c@Y)/.30)                                                       # darker cloth needs a little more contrast to show its folds
        x=np.where(m2,lo**(.62+.45*k)*de**(1+1.1*k),lum);x/=np.median(x[m2]);return np.clip(x,.1,1.9)
    sh=shade(L('dahna'))
    res=A-s[...,None]*L('dahna')
    for n,c in COL.items():
        g=STR.get(n,0);c=lin(np.array(c)/255.);t=np.clip(r**g if g else np.ones_like(r),.6,1.7)
        new=(shade(c)*t)[...,None]*c;old=res+(s*t)[...,None]*c;q=core[...,None]
        save(new*q+old*(1-q),al,f'{OUT}{d}/winter_{n}.webp')
    v=sh[m2];return k,len(COL),np.percentile(v,[5,25,75,95]).round(2).tolist()
if __name__=='__main__':
    with X(4) as e:
        for x in e.map(kind,KINDS):print(x)
