import sys,os;sys.path.insert(0,'klik-live')
from recol import *
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor as X
# file: colour, stripe strength (0 plain)   colours measured on the store's own product photos
NEW={'rathath':([46,78,112],0),'turabi':([118,97,87],0),'ghaym':([126,122,117],0),'ramli':([172,155,142],1),'fahmi':([50,47,50],.6),
'bunni_muqallam':([72,65,63],4),'shokolata':([66,53,45],.7),'fahmi_aswad':([34,32,36],.6),'bunni_ramadi':([82,75,69],.5),'ramadi_dakin':([76,72,69],.5),'ramadi_muqallam':([115,111,107],3)}
SUM=['saqr','marina','9000','saif','2030','samira','133','tokyo','bisht','144','cp1','j13','waqar','jassar','salam']
OUT='klik-live/out/'
def save(rgb,a,p):
    os.makedirs(os.path.dirname(p),exist_ok=True)
    x=np.dstack([np.clip(srgb(np.clip(rgb,0,1)),0,1),a]);Image.fromarray((x*255+.5).astype(np.uint8),'RGBA').save(p,'WEBP',quality=88,alpha_quality=95,method=6)
def kind(k):
    A,al=rd(k,'dahna');B,_=rd(k,'atma');s=light(A,B,L('dahna'),L('atma'))
    d=k.replace('_','/')
    # stripes: the existing striped cloth compared with the plain one, on the cloth only
    W,_=rd(k,'titanium');rest=np.clip(A-s[...,None]*L('dahna'),0,None)
    st=np.clip(((W-rest)*L('titanium')).sum(-1)/(L('titanium')**2).sum(),0,None);m=(al>.9)&(s>.25)
    r=np.where(m,st/np.maximum(s,.05),1);r=np.clip(r/np.maximum(nd.gaussian_filter(r*m,9)/np.maximum(nd.gaussian_filter(m*1.,9),.05),.05),.6,1.6);r=np.where(m,r,1)
    core=nd.gaussian_filter(nd.binary_erosion((s>.3)&(al>.9),iterations=2)*1.,1.)[...,None]
    res=A-s[...,None]*L('dahna');res=res*(1-core)+(res@np.array([.2126,.7152,.0722]))[...,None]*core  # cloth keeps only neutral leftovers
    info=round(float(np.std(r[m])),3)
    for n,(c,g) in NEW.items():
        c=lin(np.array(c)/255.);t=s*np.clip(r**g if g else 1,.6,1.7)
        save(res+t[...,None]*c,al,f'{OUT}{d}/winter_{n}.webp')
    if k!='thobes':
        for q in SUM:
            for col in('white','cream'):
                I=np.asarray(Image.open(f'klik-live/img/{k}__summer_{q}_{col}.webp').convert('RGBA')).astype(np.float64)/255
                R,a=I[...,:3],I[...,3];mx=R.max(-1);sat=(mx-R.min(-1))/np.maximum(mx,.01)
                w=np.clip((.22-sat)/.10,0,1)*np.clip((mx-.42)/.16,0,1);h=len(w);w[:int(h*.135)]=0  # cloth only: face, hands and shoes stay
                w=nd.gaussian_filter(w,1.2)*np.clip((np.arange(h)-h*.135)/(h*.01),0,1)[:,None]
                g=1-(1-R)*.62  # whites sit nearer to white, folds kept
                O=R*(1-w[...,None])+g*w[...,None];save(lin(O),a,f'{OUT}{d}/summer_{q}_{col}.webp')
    return k,info
if __name__=='__main__':
    with X(4) as e:
        for x in e.map(kind,KINDS):print(x)
