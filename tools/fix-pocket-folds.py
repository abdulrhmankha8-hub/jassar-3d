import cv2,numpy as np,os,sys
from PIL import Image
R='/home/claude/abdulrhmankha8-hub/jassar-3d/';O='/home/claude/w/out/'
# pocket x0,y0,x1,y1,corner ; skirt ramp start,end
G={'thobes':((257,193,328,277,11),(400,520)),'models/tall':((202,296,270,370,11),(655,760)),'models/heavy':((220,293,291,373,11),(655,760)),'models/short':((204,302,271,376,11),(655,760))}
KEEP=.06
def nb(a,m,sx,sy): # masked blur
  return cv2.GaussianBlur(a*m,(0,0),sigmaX=sx,sigmaY=sy)/np.maximum(cv2.GaussianBlur(m,(0,0),sigmaX=sx,sigmaY=sy),1e-4)
def lines(shape,p,ins,w,S=8):
  x0,y0,x1,y1,c=[v for v in p];x0+=ins;y0+=ins;x1-=ins;y1-=ins
  pts=np.array([[x0,y0],[x1,y0],[x1,y1-c],[x1-c,y1],[x0+c,y1],[x0,y1-c]],np.float32)
  f=np.zeros(shape,np.uint8);cv2.fillPoly(f,[np.round(pts*16).astype(np.int32)],255,cv2.LINE_AA,4)
  l=np.zeros(shape,np.uint8);cv2.polylines(l,[np.round(pts*16).astype(np.int32)],True,255,1,cv2.LINE_AA,4)
  l=l.astype(np.float32)/255
  if w>1:l=np.clip(cv2.GaussianBlur(l,(0,0),w/2.2)*w*1.1,0,1)
  return f.astype(np.float32)/255,l
def cloth(d):
  a=np.array(Image.open(R+d+'/winter_wahaj.webp').convert('RGBA'));m=(a[...,3]>200)
  if d!='thobes':
    v=a[...,:3].max(2);h=a.shape[0];y=np.arange(h)[:,None]
    m&=~((v<75)&(y>1000))
    m=cv2.erode(m.astype(np.uint8),np.ones((3,3)))>0
  return m.astype(np.float32)
def run(d,f,M):
  a=np.array(Image.open(R+d+'/'+f).convert('RGBA'));rgb=a[...,:3].astype(np.float32);h,w=rgb.shape[:2]
  L=np.log(rgb.mean(2)+4);p,(r0,r1)=G[d]
  y=np.arange(h,dtype=np.float32)[:,None]
  # calm the folds: keep weave/stripes (fine) and body shape (wide)
  fine=nb(L,M,2.2,6);wide=nb(L,M,42,30)
  t=np.clip((y-r0)/(r1-r0),0,1);t=t*t*(3-2*t)
  D=-(fine-wide)*(1-KEEP)*t*M
  # pocket: remove old one, then redraw
  F,_=lines((h,w),(p[0]-5,p[1]-5,p[2]+5,p[3]+6,p[4]),0,1);F=cv2.GaussianBlur(F,(0,0),1.6)
  ring=M*(1-np.clip(F*3,0,1));low=nb(L,ring,16,16);strip=np.r_[L[p[1]-14:p[1]-6,p[0]+8:p[2]-8].ravel(),L[p[3]+9:p[3]+18,p[0]+8:p[2]-14].ravel()];mid=float(np.median(strip));low=mid+np.clip(low-mid,-.02,.02);tex=L-nb(L,M,1.3,1.3)
  D+=F*(low+tex*.9-L)
  base=float(np.median(rgb[p[1]:p[3],p[0]:p[2]].mean(1)))
  k=np.interp(base,[25,60,130,235],[1.5,1.15,.85,.42])
  f0,l0=lines((h,w),p,0,1.6);_,l1=lines((h,w),p,3.2,1)
  sh=cv2.GaussianBlur(f0,(0,0),2.6);sh=cv2.warpAffine(sh,np.float32([[1,0,1.2],[0,1,2.8]]),(w,h))*(1-f0)
  hemy=p[1]+14;band=np.zeros((h,w),np.float32);band[hemy,p[0]+1:p[2]]=1
  hi=np.zeros((h,w),np.float32);hi[p[1]+1:p[1]+3,p[0]+2:p[2]-1]=1;hi[hemy+1,p[0]+2:p[2]-1]=.6
  D+=k*(-.34*l0-.13*l1-.30*sh-.22*band)*M
  out=(rgb+4)*np.exp(D)[...,None]-4
  add=np.interp(base,[25,60,130,235],[17,14,12,4])
  out+=(add*(hi+.45*f0*0)+np.interp(base,[25,60,110],[9,5,0])*l1)[...,None]*M[...,None]
  # hold the median cloth colour of the skirt exactly
  z=(M>0)&(y>r1)&(y<h*.88)
  out+=(np.median(rgb[z],0)-np.median(out[z],0))*(t*M)[...,None]
  a[...,:3]=np.clip(out+.5,0,255).astype(np.uint8)
  os.makedirs(O+d,exist_ok=True);Image.fromarray(a).save(O+d+'/'+f,quality=90,method=6)
only=sys.argv[1:]
for d in G:
  M=cloth(d)
  for f in sorted(os.listdir(R+d)):
    if f.endswith('.webp') and (not only or any(o in f for o in only)): run(d,f,M)
