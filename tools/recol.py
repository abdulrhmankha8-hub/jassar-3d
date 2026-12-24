# new fabric pictures from the existing ones. In linear light a picture is  I = rest + s*c  (s: cloth light, c: cloth colour);
# two pictures with known c give s exactly, so only the cloth changes and face, hands, shoes and hanger stay as they are.
import numpy as np
from PIL import Image
lin=lambda v:np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
srgb=lambda v:np.where(v<=.0031308,v*12.92,1.055*np.clip(v,0,None)**(1/2.4)-.055)
C={'atma':[48,47,43],'dahna':[156,139,117],'saqee':[61,76,108],'imperial':[78,30,42],'nufud':[92,75,67],'oudi':[77,75,70],'hattan':[31,56,80],'titanium':[138,135,129],'wahaj':[177,165,139],'lail':[33,33,31],'layali':[79,69,60],'royal':[52,58,88],'ghaith':[93,92,88],'sukoon':[145,131,116],'wasmi':[122,100,80],'rathath':[97,97,99]}
KINDS=['thobes','models_tall','models_heavy','models_short']
def rd(k,n):
    a=np.asarray(Image.open(f'klik-live/img/{k}__winter_{n}.webp').convert('RGBA')).astype(np.float64)/255
    return lin(a[...,:3]),a[...,3]
L=lambda n:lin(np.array(C[n])/255.)
def light(A,B,ca,cb):
    d=ca-cb;return np.clip(((A-B)*d).sum(-1)/(d*d).sum(),0,None)
