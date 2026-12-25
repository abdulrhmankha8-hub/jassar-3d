import sys,os;sys.path.insert(0,'klik-live')
from recol import *
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor as X
# file: colour, stripe strength (0 plain)   colours measured on the store's own product photos
NEW={'saqee':([33,48,75],0),'ghasaq':([27,32,48],0),'royal':([37,45,65],1.1),'imperial':([60,30,38],0),'ghaith':([105,104,103],.8),
'layali':([66,49,37],1.3),'nufud':([80,60,53],0),'wahaj':([203,184,153],-1.3),'wasmi':([92,80,68],0)}
SUM=['saqr','marina','9000','saif','2030','samira','133','tokyo','bisht','144','cp1','j13','waqar','jassar','salam']
OUT='klik-live/out2/'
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
        # sheen takes the cloth's own hue (mix q), so light areas do not drift to pink or purple
        q={'wahaj':1,'royal':.75,'ghasaq':.75,'saqee':.6}.get(n,0);Y=np.array([.2126,.7152,.0722]);rl=(res@Y)[...,None]
        tint=rl*c/(c@Y)
        save(res*(1-q*core)+q*tint*core+t[...,None]*c,al,f'{OUT}{d}/winter_{n}.webp')
    if 0:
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
