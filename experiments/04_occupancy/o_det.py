import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d=np.load('./o_out/fb_pass1.npz')
occ=d['occ']; e=d['e']; raw=d['raw']; bias=d['bias']; dy=d['dy']; Tz=d['Tz']
ts=pd.to_datetime(d['ts']); n,nz=occ.shape
hour=(ts.hour+ts.minute/60).values; dow=ts.dayofweek.values
print('e shape',e.shape,'nan frac',np.isnan(e).mean(), 'std e (K/step) median over zones',np.nanmedian(np.nanstd(e,axis=0)))
inc=np.diff(occ,axis=0,prepend=0)
arr=(inc>1e-9)                   # arrival at rc index s (interval starting t_{s+1}), zone z
winmask=(hour>=6)&(hour<13)&(dow<5)
# lag profile: mean e[s+k] for events vs overall mean in window
ev=np.argwhere(arr&winmask[:,None])
print('arrival events in 6-13 weekdays:',len(ev))
for k in range(-2,8):
    vals=[e[s+k,z] for s,z in ev if 0<=s+k<n and not np.isnan(e[s+k,z])]
    # also control: all steps in window
    print(' lag %2d: mean e at event %.4f K (sem %.4f)   [mean e window overall %.4f]'%(k,np.mean(vals),np.std(vals)/np.sqrt(len(vals)),np.nanmean(e[winmask])))
# build scores
def build(score_fn_win, name, lags):
    pos=[];neg=[]
    # negatives: window steps with no arrival in same zone for s-3..s+0 and none in s+1..s+3? exclude contamination
    A=arr.astype(int)
    cum=np.cumsum(np.vstack([np.zeros((1,nz),int),A]),axis=0)
    def near(s,z,a,b): 
        lo=max(0,s+a); hi=min(n,s+b+1); return cum[hi,z]-cum[lo,z]
    X=[];Y=[]
    idx=np.where(winmask)[0]
    for s in idx:
        for z in range(nz):
            lab=arr[s,z]
            if not lab and near(s,z,-3,3)>0: continue
            vs=[score_fn_win[s+k,z] for k in lags if s+k<n]
            if len(vs)==0 or np.isnan(vs).any(): continue
            X.append(max(vs)); Y.append(int(lab))
    X=np.array(X);Y=np.array(Y)
    return roc_auc_score(Y,X),Y.sum(),len(Y)
# common-mode removal across zones in the same AHU? use median over all zones
cm=np.nanmedian(e,axis=1,keepdims=True)
e_cm=e-cm
# standardise by per-zone rolling std
def zs(x,w=288):
    s=pd.DataFrame(x).rolling(w,min_periods=48).std().shift(1).values
    return x/np.where(s>1e-4,s,np.nan)
cands={'e (pred err incl. bias prior)':e,'e - building median':e_cm,'raw innov (no bias)':raw,'dy (temp change)':dy,
       'e z-scored':zs(e),'e_cm z-scored':zs(e_cm)}
for nm,X in cands.items():
    for lags in ([1],[2],[1,2],[0,1,2],[2,3],[1,2,3]):
        try:
            a,np_,nt=build(X,nm,lags); print('%-32s lags %-10s AUC %.3f  (pos %d / %d)'%(nm,lags,a,np_,nt))
        except Exception as ex: print(nm,lags,'err',ex)
print('---- single lag 3 and ROC points')
from sklearn.metrics import roc_curve
def build2(Xarr,lag):
    A=arr.astype(int); cum=np.cumsum(np.vstack([np.zeros((1,nz),int),A]),axis=0)
    X=[];Y=[]
    for s in np.where(winmask)[0]:
        if s+lag>=n: continue
        for z in range(nz):
            lab=arr[s,z]
            lo=max(0,s-3); hi=min(n,s+4)
            if not lab and cum[hi,z]-cum[lo,z]>0: continue
            v=Xarr[s+lag,z]
            if np.isnan(v): continue
            X.append(v);Y.append(int(lab))
    return np.array(X),np.array(Y)
for nm,Xa in (('e',e),('e-median',e_cm),('dy',dy),('e_cm z',zs(e_cm))):
    for lag in (2,3,4):
        X,Y=build2(Xa,lag); fpr,tpr,_=roc_curve(Y,X)
        print('%-10s lag %d AUC %.3f  TPR@FPR5%% %.2f  TPR@FPR10%% %.2f'%(nm,lag,roc_auc_score(Y,X),np.interp(.05,fpr,tpr),np.interp(.10,fpr,tpr)))
# noise level in window and effect size
w=winmask
print('std of e in window (K/step): %.4f ; std of e-median: %.4f ; mean e_cm at event lag3: %.4f'%(np.nanstd(e[w]),np.nanstd(e_cm[w]),np.mean([e_cm[s+3,z] for s,z in ev if s+3<n])))
# single-person vs second person
