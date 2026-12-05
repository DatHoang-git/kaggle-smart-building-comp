import numpy as np, pandas as pd, json, sys, time, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from y1_filt2 import *
from y1_filt import at_decision
from y1_pf import run_pf
from y1_ev import days_ok
OUT='./y1_out/'
L=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); L.append(s)
D0_PRIMARY=1.5; D_GRID=(1.0,1.5,2.0,2.5); THS=(0.5,0.7,0.8,0.9,0.95,0.98,0.99,0.995,0.999)
Ds={nm:load(nm) for nm in SCEN}
def keepmask(D):
    day,occd=days_ok(D); return np.isin(day,occd[1:]), len(occd)
P('Y1 count-constrained occupancy localisation - offline analysis of recorded v6 traces (no new simulation)')
P('Traces: o_out/fb_pass1.npz (fairbanks_1, 30d), o_out/at_pass1.npz (atlanta_1, 30d), e_out/occ_{atlanta_5,phoenix_5,singapore_8}.npz (7d each).')
P('All were recorded with RecPolicy = default v6 closed loop (policy actions = v6 actions). Stored per step: true per-zone occupancy occ (eval only), obs num_occupants (nocc_obs),')
P(' per-zone RLS one-step prediction error e = T_obs - T_pred. T_pred is the policy model prediction INCLUDING the controller own actuation term g*(G*sa+Q) from its recorded flows/supply temps and')
P(' the EMA bias (so own actuation is modelled, not raw; residual actuation-model error remains). Common mode removed here: e_cm = e - median_over_zones(e) at the same step.')
P('Timing found in data (exact, all 5 traces): nocc_obs[j] == totocc[j-2]  (count observation lags 2 steps);  thermal response to an occupancy change at index i appears in e[i+3] (lag 0..2 ~0, lag 3 peak, lag 4 ~0.55x, then ~0).')
P(' => at decision step j the policy knows N up to index j-2 and the evidence for events up to index j-3. Everything below is strictly causal on that basis (filter state for index j-3, plus 1 count-only step and 2 hazard-only steps to get to j).')
P('Evaluation population: weekdays that are occupied days (days with max N>0; weekday holidays have N=0 all day and are dropped: fb 2 days, at1 2 days) and the FIRST occupied day dropped as burn-in')
P(' (robust noise scale sigma_z is estimated causally from earlier weekday-daytime steps; none exist on day 1).')
info={}
for nm,D in Ds.items():
    k,no=keepmask(D); wk=D['dow']<5; day=D['ts'].normalize().values
    nd=len(set(day[k&wk]))
    E=np.nan_to_num(D['e']-np.nanmedian(D['e'],axis=1,keepdims=True)); h=D['hour']
    m=wk&k&(h>=6)&(h<19)
    mad=np.median(np.abs(E[m]-np.median(E[m],0)),axis=0)*1.4826
    P('  %-17s steps %d zones %d occupied weekdays(total) %d, eval days %d; median zone noise (MAD of e_cm, weekday 6-19h) %.4f K; max people/zone seen %d'%(nm,D['n'],D['nz'],no,nd,np.median(mad),D['occ'].max()))
# ---------------- 1. localisation
P('\n=== 1. LOCALISATION (per event step; truth set = zones whose occupancy changed in that step; chance top1 = |truth|/nz averaged) ===')
P('Columns: raw = argmax of z-scored e_cm at lag 3 (unconstrained, one-shot); lagN = same at later lag; max34 / max345 = max over lags {3,4}/{3,4,5} (1-/2-step delay allowance);')
P(' flt = count-constrained filter (mean-field, d0=%.1f): top-1 of posterior inclusion probability pi_z (known dN=k, exact conservation); topk = precision when picking k=dN zones.'%D0_PRIMARY)
RES={}
for nm,D in Ds.items():
    n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']; keep,_=keepmask(D)
    p,PI,S,sig=run2(D,d0=D0_PRIMARY,em=False)
    inc=np.diff(occ,axis=0,prepend=0)
    Xz=np.zeros((n+8,nz)); E=np.nan_to_num(D['e']-np.nanmedian(D['e'],axis=1,keepdims=True)); Xz[:n]=E/np.maximum(sig,1e-4)
    RES[nm]=dict(p=p,PI=PI,S=S,sig=sig)
    for ph,sgn,(h0,h1) in (('ARR',1,(6,13)),('DEP',-1,(13,19))):
        ev=np.where((((inc*sgn)>0).any(1))&wk&keep&(h>=h0)&(h<h1))[0]; ev=ev[ev+8<n]
        nze=int(((inc[ev]*sgn)>0).sum())
        def evalf(scorefn,restrict=None):
            t1=t3=tk=tkn=ch=0
            for i in ev:
                T=(inc[i]*sgn)>0; s=scorefn(i).copy()
                if restrict is not None: s=np.where(restrict(i),s,-1e9)
                o=np.argsort(-s); k=T.sum(); t1+=T[o[0]]; t3+=T[o[:3]].any(); tk+=T[o[:k]].sum(); tkn+=k; ch+=T.mean()
            return t1/len(ev),t3/len(ev),tk/tkn,ch/len(ev)
        cl=lambda L_: (lambda i: sgn*Xz[i+L_])
        r3=evalf(cl(3)); r4=evalf(cl(4)); r5=evalf(cl(5)); r2=evalf(cl(2))
        m34=evalf(lambda i: sgn*np.maximum(Xz[i+3],Xz[i+4]) if sgn>0 else np.maximum(-Xz[i+3],-Xz[i+4]))
        m345=evalf(lambda i: np.maximum(np.maximum(sgn*Xz[i+3],sgn*Xz[i+4]),sgn*Xz[i+5]))
        rf=evalf(lambda i: PI[i])
        line='%-17s %s events %4d zone-events %4d | chance top1 %.3f | raw lag3 top1 %.3f top3 %.3f topk %.3f | lag4 top1 %.3f | max34 top1 %.3f | max345 top1 %.3f | lag2(control) %.3f | FILTER top1 %.3f top3 %.3f topk %.3f'%(nm,ph,len(ev),nze,r3[3],r3[0],r3[1],r3[2],r4[0],m34[0],m345[0],r2[0],rf[0],rf[1],rf[2])
        if ph=='DEP':
            occ_true=lambda i: occ[i-1]>0
            bel=lambda i: (1-p[i-1,:,0])>0.3 if i>0 else np.ones(nz,bool)
            ro=evalf(cl(3),occ_true); rb=evalf(cl(3),bel)
            line+=' | raw lag3 restricted to TRULY occupied zones top1 %.3f; to filter-believed-occupied (P>0.3) top1 %.3f'%(ro[0],rb[0])
        P(line)
        RES[nm][ph]=dict(n=len(ev),nze=nze,raw=r3,filt=rf,m34=m34,m345=m345)
# ---------------- 2. vs threshold detector
P('\n=== 2. COUNT-CONSTRAINED vs UNCONSTRAINED per-zone-step threshold detector (same score: z-scored e_cm at lag 3; all zone-steps of the phase window, no neighbour exclusion) ===')
for nm,D in Ds.items():
    n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']; keep,_=keepmask(D); S=RES[nm]['S']
    inc=np.diff(occ,axis=0,prepend=0)
    for ph,sgn,(h0,h1) in (('ARR',1,(6,13)),('DEP',-1,(13,19))):
        m=wk&keep&(h>=h0)&(h<h1); m[n-6:]=False
        y=((inc*sgn)>0)[m].ravel(); s=(sgn*S)[m].ravel()
        auc=roc_auc_score(y,s); fpr,tpr,thr=roc_curve(y,s); prev=y.mean()
        prec=lambda tp,fp_: tp*prev/(tp*prev+fp_*(1-prev)+1e-12)
        r=RES[nm][ph]['filt'][2]
        # unconstrained precision at recall = topk precision of constrained
        i1=np.searchsorted(tpr,r); p_at_r=prec(tpr[min(i1,len(tpr)-1)],fpr[min(i1,len(fpr)-1)])
        p_f5=prec(np.interp(.05,fpr,tpr),.05); p_f1=prec(np.interp(.01,fpr,tpr),.01)
        P('%-17s %s zone-steps %6d positives %4d (base rate %.4f) | unconstrained AUC %.3f; precision @FPR5%% (recall %.2f) %.3f ; @FPR1%% (recall %.2f) %.3f ; precision at recall=%.2f: %.3f | COUNT-CONSTRAINED (k=dN known): precision=recall=%.3f (filter), %.3f (raw top-k)'%(nm,ph,len(y),y.sum(),prev,auc,np.interp(.05,fpr,tpr),p_f5,np.interp(.01,fpr,tpr),p_f1,r,p_at_r,r,RES[nm][ph]['raw'][2]))
# ---------------- 3. state estimation
P('\n=== 3. STATE ESTIMATION at decision time j (info: counts <=j-2, residuals <=j; target = true occ[j]); eval weekdays 8-18h, occupied days, burn-in dropped ===')
P('definitions: catch = fraction of truly-empty zone-steps classified empty (p_empty>t); FDR = fraction of classified-empty zone-steps that are occupied ("false-empty rate", the comfort risk);')
P(' missrate = occupied zone-steps classified empty / all occupied zone-steps; allrate = occupied&classified-empty / all zone-steps.')
def stats(D,pe,th=.9,rng=(8,18)):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D)
    m=wk&keep&(h>=rng[0])&(h<rng[1]); y=(occ[m]==0); pm=pe[m]; cl=pm>th
    return dict(catch=(cl&y).sum()/y.sum(),fdr=(cl&~y).sum()/max(cl.sum(),1),miss=(cl&~y).sum()/max((~y).sum(),1),allr=(cl&~y).sum()/y.size,
                share_cl=cl.mean(),emp_share=y.mean(),ncl=int(cl.sum()),nemp=int(y.sum()),nzs=int(y.size))
PE={}
for nm,D in Ds.items():
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D); m=wk&keep&(h>=8)&(h<18)
    y=(occ[m]==0).ravel()
    cfg={}
    for d0 in D_GRID:
        p,PI,S,sig=run2(D,d0=d0,em=False); pe=at_decision(D,p)[:,:,0]; cfg['MF d0=%.1f'%d0]=pe
    p,PI,S,sig=run2(D,d0=0,em=False,use_lr=False); cfg['count-only (no temperature)']=at_decision(D,p)[:,:,0]
    pf=run_pf(D,d0=1.5,seed=1); cfg['PF d0=1.5 (2000 particles)']=at_decision(D,pf)[:,:,0]
    pt=np.zeros_like(occ); 
    for c in range(3): pass
    pp=np.zeros((D['n'],D['nz'],3))
    for c in range(3): pp[:,:,c]=(occ==c)
    cfg['CEILING: perfect localisation of every event (state j-3 exact) + counts + hazards']=at_decision(D,pp)[:,:,0]
    PE[nm]=cfg
    P('-- %s : eval zone-steps %d, truly empty %.3f of them (8-13h %.3f, 13-18h %.3f)'%(nm,y.size,y.mean(),(occ[wk&keep&(h>=8)&(h<13)]==0).mean(),(occ[wk&keep&(h>=13)&(h<18)]==0).mean()))
    for k,pe in cfg.items():
        s=stats(D,pe); s1=stats(D,pe,rng=(13,18)); s0=stats(D,pe,rng=(8,13))
        auc=roc_auc_score(y,pe[m].ravel()); ap_e=average_precision_score(y,pe[m].ravel()); ap_o=average_precision_score(~y,1-pe[m].ravel())
        P('   %-62s AUC %.3f APempty %.3f APocc %.3f | p>0.9: catch %.3f FDR %.4f miss %.4f all %.4f (n classified %d) | 8-13h catch %.3f | 13-18h catch %.3f FDR %.4f'%(k,auc,ap_e,ap_o,s['catch'],s['fdr'],s['miss'],s['allr'],s['ncl'],s0['catch'],s1['catch'],s1['fdr']))
# frontier
P('\n--- frontier: best catch (8-18h) subject to FDR<=3%, over d0 in {1.0,1.5,2.0,2.5} x threshold grid (tuned on the same data = optimistic) ---')
for nm,D in Ds.items():
    best=None
    for k,pe in PE[nm].items():
        if not (k.startswith('MF') or k.startswith('PF')): continue
        for t in THS+(0.9999,):
            s=stats(D,pe,t)
            if s['ncl']>0 and s['fdr']<=0.03 and (best is None or s['catch']>best[0]): best=(s['catch'],s['fdr'],k,t,s['ncl'])
    P('%-17s best catch at FDR<=3%%: %s'%(nm,('%.3f (FDR %.4f, %s, threshold %.4f, classified %d)'%(best[0],best[1],best[2],best[3],best[4])) if best else 'none (no setting reaches FDR<=3%)'))
P('--- same, with FDR<=1% and with FDR<=3% but fixed pooled config MF d0=1.5 p>0.9 (no tuning): ---')
for nm,D in Ds.items():
    best=None
    for k,pe in PE[nm].items():
        if not (k.startswith('MF') or k.startswith('PF')): continue
        for t in THS+(0.9999,):
            s=stats(D,pe,t)
            if s['ncl']>0 and s['fdr']<=0.01 and (best is None or s['catch']>best[0]): best=(s['catch'],s['fdr'],k,t)
    s=stats(D,PE[nm]['MF d0=1.5'],.9)
    P('%-17s FDR<=1%%: best catch %s | fixed MF d0=1.5 p>0.9: catch %.3f FDR %.4f'%(nm,('%.3f (%s, t=%.4f)'%(best[0],best[2],best[3])) if best else 'none',s['catch'],s['fdr']))
# calibration
P('\n--- calibration of p_empty (MF d0=1.5) pooled over 5 traces, 13-18h: bin -> n, observed empty frac ---')
yy=[];pp_=[]
for nm,D in Ds.items():
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D); m=wk&keep&(h>=13)&(h<18)
    yy.append((occ[m]==0).ravel()); pp_.append(PE[nm]['MF d0=1.5'][m].ravel())
yy=np.concatenate(yy);pp_=np.concatenate(pp_)
for a,b in ((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.01)):
    mm=(pp_>=a)&(pp_<b); P('   p in [%.2f,%.2f): n %6d mean p %.3f observed empty %.3f'%(a,b,mm.sum(),pp_[mm].mean() if mm.sum() else np.nan,yy[mm].mean() if mm.sum() else np.nan))
np.savez(OUT+'y1_pe.npz',**{nm.replace('(','_').replace(')','')+'__'+k.replace(' ','_'):v for nm in PE for k,v in PE[nm].items()})
open(OUT+'summary_part1.txt','w').write('\n'.join(L))
import pickle; pickle.dump({nm:{k:v for k,v in RES[nm].items() if k in ('ARR','DEP')} for nm in RES},open(OUT+'res1.pkl','wb'))
