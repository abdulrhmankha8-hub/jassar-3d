# Tidy every thobe picture (hanging and on the three models): level hem, no puckers at the side seams, clean edges,
# and winter cloth colours matched again to the store's product photos.
# usage: python3 tools/fix-hem.py <source folder with thobes/ and models/> <output folder> [name ...]
import cv2,numpy as np,os,sys,glob
from concurrent.futures import ProcessPoolExecutor as X
SRC,OUT=sys.argv[1],sys.argv[2];ONLY=sys.argv[3:]
KINDS=['thobes','models/tall','models/heavy','models/short']
lin=lambda v:np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32)
srgb=lambda v:np.where(v<=.0031308,v*12.92,1.055*np.clip(v,0,None)**(1/2.4)-.055).astype(np.float32)
OLD={'wasmi':[134,113,92],'atma':[46,46,42],'lail':[32,32,30],'imperial':[44,27,36],'ghasaq':[26,29,43],'saqee':[50,65,98],'royal':[46,49,69],'rathath':[46,78,112],'ghaith':[96,95,94],'layali':[70,60,51],'nufud':[84,68,61],'dahna':[172,154,132],'wahaj':[191,178,149],'turabi':[118,97,87],'ghaym':[126,122,117],'shokolata':[66,53,45]}
NEW={'wasmi':[70,61,52],'ghasaq':[20,26,42],'saqee':[30,43,70],'royal':[36,44,64],'rathath':[38,65,97],'ghaith':[101,101,101],'layali':[64,48,36],'nufud':[73,53,46],'dahna':[157,139,112],'wahaj':[204,185,154],'turabi':[108,88,79],'ghaym':[112,109,104],'shokolata':[62,50,42]}
def rd(p):
    a=cv2.imread(p,-1);a=cv2.cvtColor(a,cv2.COLOR_BGRA2RGBA).astype(np.float32)/255;return a[...,:3],a[...,3]
def ss(x): x=np.clip(x,0,1);return x*x*(3-2*x)
def fit(ys,v,deg=2):
    k=np.ones(len(ys),bool)
    for _ in range(5):
        p=np.polyfit(ys[k],v[k],deg);r=np.abs(np.polyval(p,ys)-v);k=r<max(1.5,2*np.median(r[k]))
    return p
def nearfill(img,good,todo):
    """colour of the nearest good pixel for every pixel in todo"""
    _,lb=cv2.distanceTransformWithLabels((~good).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    ys,xs=np.nonzero(good);t=np.zeros((lb.max()+1,2),np.int32);t[lb[ys,xs]]=np.c_[ys,xs];q=t[lb[todo]];img[todo]=img[q[:,0],q[:,1]]
def geom(kind):
    A,al=rd(f'{SRC}/{kind}/winter_dahna.webp');B,_=rd(f'{SRC}/{kind}/winter_atma.webp')
    d=np.abs(A-B).sum(-1);h,w=al.shape;cloth=((d>.22)&(al>.6)).astype(np.uint8)
    cloth=cv2.morphologyEx(cloth,cv2.MORPH_CLOSE,np.ones((5,5)));n,lb,st,_=cv2.connectedComponentsWithStats(cloth);cloth=lb==1+np.argmax(st[1:,4])
    flat=kind=='thobes';top=int(h*(.60 if flat else .62));low=int(h*(.95 if flat else .90))
    ys=np.arange(top,low);L=np.array([np.nonzero(cloth[y])[0][0] for y in ys]);R=np.array([np.nonzero(cloth[y])[0][-1] for y in ys])
    pl,pr=fit(ys,L-1.),fit(ys,R+1.)
    yb=np.array([np.nonzero(cloth[:,x])[0][-1] if cloth[top:,x].any() else -1 for x in range(w)])
    return dict(cloth=cloth,al=al,pl=pl,pr=pr,yb=yb,top=top,flat=flat,h=h,w=w)
def run(kind):
    G=geom(kind);h,w,cloth,flat=G['h'],G['w'],G['cloth'],G['flat'];S=h/1640 if not flat else h/884
    yy=np.arange(h,dtype=np.float32);xl=np.polyval(G['pl'],yy);xr=np.polyval(G['pr'],yy)
    # the fitted outline joins the real one softly where the skirt begins
    b0=int(h*(.60 if flat else .69));rows=np.arange(b0-6,int(h*.86));l=np.array([np.nonzero(cloth[y])[0][0]-1. for y in rows]);rr=np.array([np.nonzero(cloth[y])[0][-1]+1. for y in rows])
    sm1=lambda v:cv2.GaussianBlur(v.astype(np.float32)[:,None],(0,0),5,borderType=cv2.BORDER_REPLICATE)[:,0]
    jw=1-ss((rows-b0)/(170*S if not flat else 60));o=1.8 if flat else 0;xl[rows]=xl[rows]*(1-jw)+(sm1(l)+o)*jw;xr[rows]=xr[rows]*(1-jw)+(sm1(rr)-o)*jw
    ymax=G['yb'].max();cx=np.arange(w,dtype=np.float32)
    base=ymax-(8 if flat else 15*S);sag=(5 if flat else 11*S)
    x0,x1=xl[int(base)],xr[int(base)];u=np.clip((cx-x0)/(x1-x0)*2-1,-1,1)
    hem=base-sag*u**2                                        # level hem, a slight natural curve
    # old hem per column, smooth and extended to the corners
    v=(cx>x0+6)&(cx<x1-6)&(G['yb']>0);yb=np.interp(cx,cx[v],G['yb'][v]).astype(np.float32);yb=cv2.GaussianBlur(yb[None],(0,0),3)[0]
    span=(110 if flat else 330*S);d=hem-(yb-3)
    Y,Xg=np.mgrid[0:h,0:w].astype(np.float32);k=ss((Y-(hem-span))/span);my=(Y-d[None]*k).astype(np.float32)
    a0=int(h*(.50 if flat else .585));a1=int(h*(.60 if flat else .69));low=ss((yy-a0)/(a1-a0))[:,None]
    er=cv2.erode(cloth.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7) if not flat else (5,5)))>0
    out=cv2.distanceTransform((G['al']>.5).astype(np.uint8),cv2.DIST_L2,5)
    near=cv2.dilate(cloth.astype(np.uint8),np.ones((9,9)))>0
    # everything that is not cloth: face, hands, shoes, hanger keep their own pixels
    A,_=rd(f'{SRC}/{kind}/winter_dahna.webp');B,_=rd(f'{SRC}/{kind}/winter_atma.webp');same=(np.abs(A-B).sum(-1)<.12)&(G['al']>.5)
    other=cv2.morphologyEx(same.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11) if not flat else (7,7)))>0
    other=cv2.dilate(other.astype(np.uint8),np.ones((5,5)))>0
    fillm=np.zeros_like(cloth)
    if not flat:
        # the ragged see-through slits between arm and body are closed with the shadow of the cloth
        lb=B.mean(-1);sat=(B.max(-1)-B.min(-1))/np.maximum(B.max(-1),.02);gap=np.zeros_like(cloth)
        for y in range(int(.29*h),int(.50*h)):
            q=np.nonzero(G['al'][y]>.5)[0];i,j=q[0]+30,q[-1]-30;gap[y,i:j]=(G['al'][y,i:j]<.97)|((lb[y,i:j]>.25)&(sat[y,i:j]<.24))
        n,lab,stt,_=cv2.connectedComponentsWithStats(gap.astype(np.uint8));mn=[G['al'][lab==i].min() if i else 1 for i in range(n)]
        gap=np.isin(lab,[i for i in range(1,n) if mn[i]<.6 or stt[i,4]>90])      # specks inside the sleeve are cloth, not slits
        fillm=cv2.dilate(gap.astype(np.uint8),np.ones((7,7)))>0
        other&=~fillm;cloth=cloth|fillm;G['al']=np.where(fillm,1,G['al']);al=G['al'].copy();near|=fillm;er&=~fillm
        out=cv2.distanceTransform((G['al']>.5).astype(np.uint8),cv2.DIST_L2,5)
    edge=(out<4.5)&near&~er&~other&(yy[:,None]<ymax+3)
    skirt=(yy[:,None]>a1)
    # alpha: skirt drawn from its own outline, the rest softened where the old cut-out was jagged
    al=G['al'].copy()
    dx=np.minimum(cx[None]-xl[:,None],xr[:,None]-cx[None])
    ca=np.clip(dx+.5,0,1)*np.clip(hem[None]-Y+.5,0,1)
    r=7*S if not flat else 4                                   # softly rounded corners
    dy=hem[None]-Y;cr=np.hypot(np.clip(r-dx,0,None),np.clip(r-dy,0,None));ca=np.where((dx<r)&(dy<r),np.clip(r-cr+.5,0,1),ca)
    soft=np.clip((cv2.GaussianBlur(al,(0,0),1.4 if not flat else 1.6)-.5)*(1.5)+.42,0,1);soft=np.where(near&~other,soft,al)
    shoes=None
    if not flat:
        sh=(Y>ymax-60*S)&~cloth
        sh_a=np.where(sh,al,0);lum_dark=(A.max(-1)<(.36 if kind.endswith('tall') else .27));keep=cv2.morphologyEx((sh&(al>.4)&lum_dark).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))
        n,lb,st,_=cv2.connectedComponentsWithStats(keep);keep=np.isin(lb,[i for i in range(1,n) if st[i,4]>800*S*S and st[i,0]+st[i,2]/2 and st[i,1]+st[i,3]>ymax+20*S]).astype(np.uint8)
        # only what is below the old hem belongs to the shoes
        keep[(Y<yb[None]+2)]=0;keep=cv2.morphologyEx(keep,cv2.MORPH_CLOSE,np.ones((7,7)))
        SHOE=None
        if not kind.endswith('tall'):
            # the cut-outs of these two kept a patch of floor shadow: use the clean pair of shoes from the first model, moved into place
            TG=geom('models/tall');TR,TA=rd(f'{SRC}/models/tall/winter_dahna.webp');ty=TG['yb'].max();yt,xt=np.mgrid[0:TG['h'],0:TG['w']]
            tk=cv2.morphologyEx(((yt>ty-60)&~TG['cloth']&(yt>TG['yb'][None]+2)&(TA>.4)&(TR.max(-1)<.36)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))
            old=keep;keep=np.zeros_like(old);SHOE=np.zeros((h,w,3),np.float32)
            for side in(0,1):
                a_=tk.copy();b_=old.copy()
                if side: a_[:,:TG['w']//2]=0;b_[:,:w//2]=0
                else: a_[:,TG['w']//2:]=0;b_[:,w//2:]=0
                ay,ax=np.nonzero(a_);by,bx_=np.nonzero(b_);ddx=(bx_.max()-ax.max()) if side else (bx_.min()-ax.min());ddy=by.max()-ay.max()
                keep[ay+ddy,ax+ddx]=1;SHOE[ay+ddy,ax+ddx]=TR[ay,ax]
        shoes=cv2.GaussianBlur(keep.astype(np.float32),(0,0),.9)
        ktop=np.array([np.nonzero(keep[:,x])[0][0] if keep[:,x].any() else -1 for x in range(w)])
    files=sorted(glob.glob(f'{SRC}/{kind}/*.webp'));done=[]
    for f in files:
        n=os.path.basename(f)[:-5]
        if ONLY and n not in ONLY: continue
        C,_=rd(f);C=C.copy();orig=C.copy()
        if fillm.any(): nearfill(C,er&(out>5),fillm);C[fillm]*=.62+.26*np.clip((C[er].mean()-.2)/.45,0,1)
        if fillm.any(): sm0=cv2.GaussianBlur(C,(0,0),2.6);m0=np.clip(cv2.GaussianBlur(cv2.dilate(fillm.astype(np.uint8),np.ones((5,5))).astype(np.float32),(0,0),1.6),0,1)[...,None];C=C*(1-m0)+sm0*m0
        nearfill(C,er,edge|(skirt&~cloth&(ca>0))|(skirt&~er))          # no grey, blue or white fringe
        W=np.dstack([cv2.remap(C[...,i],Xg,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE) for i in range(3)])
        # puckers out: along the skirt keep only what runs down the cloth, plus its fine weave
        cw=(xr-xl);mid=(xl+xr)/2;ref=cw[int(h*.8)];ux=(Xg-ref/2-20)/ref     # straighten the flare so folds stay folds
        mx=mid[:,None]+(Xg-w/2)*(cw/ref)[:,None];St=cv2.remap(W,mx.astype(np.float32),Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        pad=int(200*S);z0=int(a0-pad);z1=int(base-sag-2);P=St[z0:z1];P=cv2.copyMakeBorder(P,0,pad,0,0,cv2.BORDER_REFLECT)
        fine=P-cv2.GaussianBlur(P,(0,0),1.3);sm=cv2.GaussianBlur(P,(0,0),sigmaX=1.0,sigmaY=62*S if not flat else 34)
        sm=np.clip(sm+fine*.85,0,1);St2=St.copy();e=min(h,z0+len(sm));St2[z0:e]=sm[:e-z0]
        bx=(w/2+(Xg-mid[:,None])*(ref/cw)[:,None]).astype(np.float32);Bk=cv2.remap(St2,bx,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        q=(low*(1-cv2.GaussianBlur((other&(Y<h*.75)).astype(np.float32),(0,0),6)))[...,None];cl=W*(1-q)+Bk*q
        # one fine stitched line above the hem
        t=hem[None]-Y-(17*S if not flat else 9);line=np.exp(-(t/(1.1 if not flat else .8))**2)*.10;cl=cl*(1-line[...,None])
        cl=cl*(1-.10*np.exp(-np.clip(hem[None]-Y,0,None)/(3*S))[...,None])
        if n.startswith('winter_') and n[7:] in NEW:
            a,b=lin(np.array(OLD[n[7:]])/255.),lin(np.array(NEW[n[7:]])/255.);g=b/a
            up=cv2.GaussianBlur((cv2.dilate(cloth.astype(np.uint8),np.ones((3,3)))>0).astype(np.float32)*(~other),(0,0),.9)
            up=np.where(skirt,1,up)[...,None]
            f1=srgb(np.clip(lin(cl)*g,0,1));cl=cl*(1-up)+f1*up
            f2=srgb(np.clip(lin(C)*g,0,1));C=C*(1-up)+f2*up
        # put together: shoes, then skirt; above the skirt the picture as it was with clean edges
        ks=ss((yy-a0)/(a1-a0))[:,None,None];rgb=C*(1-ks)+cl*ks;hand=cv2.GaussianBlur((other&(Y<h*.75)).astype(np.float32),(0,0),.8)[...,None]
        rgb=rgb*(1-hand)+orig*hand
        a=np.where(skirt,ca,soft)
        if shoes is not None:
            sr=orig.copy() if SHOE is None else SHOE.copy();fillz=(Y>=hem[None]-6)&(Y<np.where((ktop>0)&(ktop<yb+12),ktop+4,0)[None]);good=keep>0
            if fillz.any(): nearfill(sr,cv2.erode(keep,np.ones((3,3)))>0,fillz|((keep==0)&(Y>ymax-70*S)))
            sa=np.maximum(shoes,((ktop>0)[None]&fillz).astype(np.float32));sa=sa*(Y>ymax-70*S)
            shd=1-.45*np.exp(-np.clip(Y-hem[None],0,None)/(9*S))     # the hem shades the shoe under it
            sr=sr*shd[...,None];m=np.where(skirt,ca,1)[...,None]
            z=Y>ymax-70*S;aa=a+sa*(1-a);cc=(rgb*a[...,None]+sr*(sa*(1-a))[...,None])/np.maximum(aa,1e-3)[...,None]
            rgb=np.where(z[...,None],cc,rgb);a=np.where(z,aa,a)
        a=np.where(a<.02,0,a);o=(np.dstack([np.clip(rgb,0,1)[...,::-1],np.clip(a,0,1)])*255+.5).astype(np.uint8)
        p=f'{OUT}/{kind}/{n}.webp';os.makedirs(os.path.dirname(p),exist_ok=True)
        from PIL import Image
        im=Image.fromarray(cv2.cvtColor(o,cv2.COLOR_BGRA2RGBA))
        if not flat: im=im.resize((round(w*1240/h),1240),Image.LANCZOS)
        im.save(p,'WEBP',quality=88,alpha_quality=92,method=6,use_sharp_yuv=True);done.append(n)
    return kind,len(done),(w,h),int(ymax)
if __name__=='__main__':
    with X(2) as e:
        for x in e.map(run,KINDS):print(x)
