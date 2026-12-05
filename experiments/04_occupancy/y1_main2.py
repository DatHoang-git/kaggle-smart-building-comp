import numpy as np, pandas as pd, json, sys, time, warnings, pickle
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from y1_filt2 import *
from y1_filt import at_decision
from y1_pf import run_pf
from y1_ev import days_ok
from y1_lr import training_data, make_lrfun
OUT='./y1_out/'
L=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); L.append(s)
Ds={nm:load(nm) for nm in SCEN}
def keepmask(D):
    day,occd=days_ok(D); return np.isin(day,occd[1:]), len(occd)
P('Y1 count-constrained occupancy localisation : offline analysis of recorded v6 traces (NO new simulation episode, no smoke run needed)')
P('Traces used: o_out/fb_pass1.npz (fairbanks_1, 30d, 8640 steps), o_out/at_pass1.npz (atlanta_1, 30d), e_out/occ_atlanta_5.npz, e_out/occ_phoenix_5.npz, e_out/occ_singapore_8.npz (7d, 2016 steps).')
P(' All recorded with RecPolicy = unchanged v6 closed loop (o_oracle.py mode=rec / e_run). Stored per step: true per-zone occupancy occ (used for EVALUATION and for training the evidence model on OTHER buildings only),')
P(' obs num_occupants (nocc_obs), per-zone RLS one-step prediction error e = T_obs - T_pred.')
P(' Does e include the controllers own actuation? T_pred contains the policy model term g*(G*sa+Q) built from its own recorded flows/supply temps plus the EMA bias, i.e. own actuation is modelled out')
P('  (residual model error of the actuation term remains, unquantified). Then I remove the common mode: e_cm = e - median over zones at the same step.')
P(' Note: the per-step e noise here is MAD 0.003-0.006 K (weekday 6-19h) and the per-person jump in e_cm is ~0.02-0.03 K at lag 3 (not 0.05 K); the 0.0014 K figure from res_0502 is not what these traces show.')
P('TIMING (exact on all 5 traces): nocc_obs[j] == totocc[j-2]; response of e to an occupancy change at index i is at e[i+3] (lags 0-2 ~0 = control, lag 3 peak, lag 4 ~0.55x, lag>=5 ~0.3x).')
P(' => at decision step j the policy knows N up to index j-2 and the residual evidence for events up to index j-3; the filter state for index j-3 is rolled forward 1 count-only step + 2 hazard-only steps to j. Fully causal.')
P('COUNT FACT: dN is NOT mostly +-1. Arrival steps with dN=+1/+2/+3/+4+ : fb 499/228/73/38, at1 495/168/57/21 etc. (about 40-50% of event steps move >=2 people), so the filter picks k=|dN| zones (conditional-Bernoulli/ESP posterior), not one.')
P('EVAL POPULATION: weekday steps of occupied days only (weekday holidays have N=0 all day: fb Jan 2 + Jan 16, at1 2 days; they are excluded because N=0 trivially gives p_empty=1); first occupied day dropped (burn-in for the causal noise scale).')
P(' Event steps: arrivals 6:00-12:55, departures 13:00-19:00 (verified: no step has both signs). Zones hold 0-2 people (at5 max 1). occupancy of phoenix_5 and singapore_8 is IDENTICAL (same seed) so they are not independent samples; weather/e differ.')
P('EVIDENCE MODEL (primary, label: MF-emp): z = e_cm/sigma_z with sigma_z = causal robust (MAD) weekday-daytime noise of zone z from earlier days; likelihood ratio LR(z) = isotonic-calibrated p(event|z)/prior odds, fitted on the OTHER buildings only')
P(' (leave-one-building-out; ph5 and sg8 are excluded together). Filter = mean-field per-zone count (0/1/2), per-person hazard (arrival: 2-c, departure: c), exact conditional-Bernoulli inclusion posterior for k=|dN| zones,')
P(' then exponential tilt so that sum_z E[c_z] = N (count conservation), reset when N=0. Sensitivity: Gaussian LR with fixed effect size d0 in {1.0,1.5,2.0,2.5} (no labels at all) and a 2000-particle joint filter.')
info={}
for nm,D in Ds.items():
    k,no=keepmask(D); wk=D['dow']<5; day=D['ts'].normalize().values
    P('  %-17s steps %d zones %d occupied weekdays %d, eval days %d'%(nm,D['n'],D['nz'],no,len(set(day[k&wk]))))
# models
cache={}; FUN={}
for nm,D in Ds.items():
    FUN[nm]=make_lrfun(training_data(nm,Ds,cache))
RES={}
P('\n=== 1. LOCALISATION per event step (truth = zones whose occupancy changed in that step; sample sizes = events / zone-events) ===')
P('raw = argmax over zones of z-scored e_cm at lag 3 (unconstrained one-shot, no state); lag4 / max34 / max345 = lag 4 only / max over lags {3,4} / {3,4,5} (1-step / 2-step delay allowance); lag2 = control (should be chance).')
P('MF-emp = count-constrained filter (top-1 of posterior inclusion probability; topk = precision when choosing k=|dN| zones); MF-d1.5 = Gaussian-LR variant without any labels.')
for nm,D in Ds.items():
    n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']; keep,_=keepmask(D)
    p,PI,S,sig=run2(D,em=False,lrfun=FUN[nm]); pg,PIg,_,_=run2(D,d0=1.5,em=False)
    inc=np.diff(occ,axis=0,prepend=0)
    E=np.nan_to_num(D['e']-np.nanmedian(D['e'],axis=1,keepdims=True)); Xz=np.zeros((n+8,nz)); Xz[:n]=E/np.maximum(sig,1e-4)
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
            return t1/len(ev),t3/len(ev),tk/tkn,ch/len(ev),int(t1)
        cl=lambda L_: (lambda i: sgn*Xz[i+L_])
        r3=evalf(cl(3)); r4=evalf(cl(4)); r2=evalf(cl(2))
        m34=evalf(lambda i: np.maximum(sgn*Xz[i+3],sgn*Xz[i+4])); m345=evalf(lambda i: np.maximum(np.maximum(sgn*Xz[i+3],sgn*Xz[i+4]),sgn*Xz[i+5]))
        rf=evalf(lambda i: PI[i]); rg=evalf(lambda i: PIg[i])
        line='%-17s %s events %4d zone-events %4d | chance %.3f | raw lag3 top1 %.3f top3 %.3f topk %.3f | lag4 %.3f max34 %.3f max345 %.3f lag2(ctrl) %.3f | MF-emp top1 %.3f top3 %.3f topk %.3f | MF-d1.5 top1 %.3f'%(nm,ph,len(ev),nze,r3[3],r3[0],r3[1],r3[2],r4[0],m34[0],m345[0],r2[0],rf[0],rf[1],rf[2],rg[0])
        if ph=='DEP':
            ro=evalf(cl(3),lambda i: occ[i-1]>0); rb=evalf(cl(3),lambda i: (1-p[i-1,:,0])>0.3 if i>0 else np.ones(nz,bool))
            line+=' | raw lag3 among TRULY-occupied zones top1 %.3f; among filter-believed-occupied (P_occ>0.3) top1 %.3f'%(ro[0],rb[0])
        P(line); RES[nm][ph]=dict(n=len(ev),nze=nze,raw=r3,filt=rf)
P('--- pooled over the 5 traces (event-weighted; ph5/sg8 share occupancy) ---')
for ph in ('ARR','DEP'):
    ne=sum(RES[nm][ph]['n'] for nm in Ds)
    P('  %s events %d : raw top1 %.3f ; MF-emp top1 %.3f (macro mean over traces %.3f)'%(ph,ne,sum(RES[nm][ph]['raw'][4] for nm in Ds)/ne,sum(RES[nm][ph]['filt'][4] for nm in Ds)/ne,np.mean([RES[nm][ph]['filt'][0] for nm in Ds])))
P('\n=== 2. COUNT-CONSTRAINED vs UNCONSTRAINED threshold detector (same z-scored e_cm lag-3 score; ALL zone-steps of the phase window incl. neighbours of events) ===')
for nm,D in Ds.items():
    n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']; keep,_=keepmask(D); S=RES[nm]['S']
    inc=np.diff(occ,axis=0,prepend=0)
    for ph,sgn,(h0,h1) in (('ARR',1,(6,13)),('DEP',-1,(13,19))):
        m=wk&keep&(h>=h0)&(h<h1); m[n-6:]=False
        y=((inc*sgn)>0)[m].ravel(); s=(sgn*S)[m].ravel()
        auc=roc_auc_score(y,s); fpr,tpr,thr=roc_curve(y,s); prev=y.mean()
        prec=lambda tp,fp_: tp*prev/(tp*prev+fp_*(1-prev)+1e-12)
        r=RES[nm][ph]['filt'][2]; i1=min(np.searchsorted(tpr,r),len(tpr)-1); p_at_r=prec(tpr[i1],fpr[i1])
        P('%-17s %s zone-steps %6d positives %4d (base rate %.4f) | UNCONSTRAINED AUC %.3f; precision at FPR5%% (recall %.2f) = %.3f; at FPR1%% (recall %.2f) = %.3f; at recall %.2f = %.3f | COUNT-CONSTRAINED k=dN: precision=recall=%.3f (MF-emp)'%(nm,ph,len(y),y.sum(),prev,auc,np.interp(.05,fpr,tpr),prec(np.interp(.05,fpr,tpr),.05),np.interp(.01,fpr,tpr),prec(np.interp(.01,fpr,tpr),.01),r,p_at_r,r))
P('\n=== 3. STATE ESTIMATION at decision time j (counts <=j-2, residuals <=j; target = TRUE occ[j]); weekdays 8-18h of occupied days, burn-in dropped ===')
P('catch = truly-empty zone-steps classified empty (p_empty>t) / truly-empty zone-steps ; FDR = occupied among classified-empty (the false-empty rate that costs comfort); miss = occupied&classified-empty / all occupied zone-steps ; all = same / all zone-steps.')
def stats(D,pe,th=.9,rng=(8,18)):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D)
    m=wk&keep&(h>=rng[0])&(h<rng[1]); y=(occ[m]==0); pm=pe[m]; cl=pm>th
    return dict(catch=(cl&y).sum()/y.sum(),fdr=(cl&~y).sum()/max(cl.sum(),1),miss=(cl&~y).sum()/max((~y).sum(),1),allr=(cl&~y).sum()/y.size,ncl=int(cl.sum()),nemp=int(y.sum()),nzs=int(y.size),nfalse=int((cl&~y).sum()),ntp=int((cl&y).sum()))
PE={}
for nm,D in Ds.items():
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D); m=wk&keep&(h>=8)&(h<18); y=(occ[m]==0).ravel(); cfg={}
    p,PI,S,sig=run2(D,em=False,lrfun=FUN[nm]); cfg['MF-emp (PRIMARY)']=at_decision(D,p)[:,:,0]
    pf=run_pf(D,seed=1,lrfun=FUN[nm]); cfg['PF-emp (2000 particles)']=at_decision(D,pf)[:,:,0]
    for d0 in (1.0,1.5,2.0,2.5):
        p,PI,S,sig=run2(D,d0=d0,em=False); cfg['MF-Gauss d0=%.1f'%d0]=at_decision(D,p)[:,:,0]
    p,PI,S,sig=run2(D,d0=0,em=False,use_lr=False); cfg['count-only (no temperature)']=at_decision(D,p)[:,:,0]
    pp=np.zeros((D['n'],D['nz'],3))
    for c in range(3): pp[:,:,c]=(occ==c)
    cfg['CEILING: every event perfectly localised (state j-3 exact)+counts+hazards']=at_decision(D,pp)[:,:,0]
    PE[nm]=cfg
    P('-- %s : zone-steps %d, truly empty %.3f (8-13h %.3f, 13-18h %.3f)'%(nm,y.size,y.mean(),(occ[wk&keep&(h>=8)&(h<13)]==0).mean(),(occ[wk&keep&(h>=13)&(h<18)]==0).mean()))
    for k,pe in cfg.items():
        s=stats(D,pe); s1=stats(D,pe,rng=(13,18)); s0=stats(D,pe,rng=(8,13))
        P('   %-70s AUC %.3f APemp %.3f APocc %.3f | p>0.9 catch %.3f FDR %.4f miss %.4f all %.4f (classified %d, false %d) | 8-13h catch %.3f | 13-18h catch %.3f'%(k,roc_auc_score(y,pe[m].ravel()),average_precision_score(y,pe[m].ravel()),average_precision_score(~y,1-pe[m].ravel()),s['catch'],s['fdr'],s['miss'],s['allr'],s['ncl'],s['nfalse'],s0['catch'],s1['catch']))
P('\n--- MF-emp threshold sweep (8-18h): t -> catch / FDR ---')
for nm,D in Ds.items():
    P('%-17s '%nm+' ; '.join('t=%.2f %.3f/%.4f'%(t,stats(D,PE[nm]['MF-emp (PRIMARY)'],t)['catch'],stats(D,PE[nm]['MF-emp (PRIMARY)'],t)['fdr']) for t in (.5,.7,.8,.85,.9,.95,.98)))
P('--- best catch s.t. FDR<=3% over thresholds {0.5..0.9999} for MF-emp / PF-emp / Gaussian MF (tuned on the evaluated trace, optimistic) ---')
for nm,D in Ds.items():
    o=[]
    for k,pe in PE[nm].items():
        if k.startswith('CEIL') or k.startswith('count'): continue
        best=None
        for t in np.r_[np.arange(.5,.95,.05),.95,.97,.98,.99,.995,.999,.9999]:
            s=stats(D,pe,t)
            if s['ncl']>0 and s['fdr']<=0.03 and (best is None or s['catch']>best[0]): best=(s['catch'],t,s['fdr'])
        o.append('%s: %s'%(k.split(' (')[0],('%.3f@t=%.3f(FDR %.3f)'%best) if best else 'none'))
    P('%-17s '%nm+' | '.join(o))
P('--- pooled over the 5 traces, MF-emp p>0.9 (zone-step weighted): ---')
tot=dict(ntp=0,nfalse=0,nemp=0,ncl=0,nzs=0)
for nm,D in Ds.items():
    s=stats(D,PE[nm]['MF-emp (PRIMARY)']); 
    for k in tot: tot[k]+=s[k]
P('  catch %.3f FDR %.4f (false-empty zone-steps %d of %d classified; truly empty %d of %d zone-steps)'%(tot['ntp']/tot['nemp'],tot['nfalse']/tot['ncl'],tot['nfalse'],tot['ncl'],tot['nemp'],tot['nzs']))
P('--- calibration of p_empty, MF-emp, pooled 13-18h: bin -> n, mean p, observed empty fraction ---')
yy=[];pp_=[]
for nm,D in Ds.items():
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; keep,_=keepmask(D); m=wk&keep&(h>=13)&(h<18)
    yy.append((occ[m]==0).ravel()); pp_.append(PE[nm]['MF-emp (PRIMARY)'][m].ravel())
yy=np.concatenate(yy);pp_=np.concatenate(pp_)
for a,b in ((0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.01)):
    mm=(pp_>=a)&(pp_<b); P('   p in [%.2f,%.2f): n %6d mean p %.3f observed empty %.3f'%(a,b,mm.sum(),pp_[mm].mean(),yy[mm].mean()))
pickle.dump(dict(PE=PE),open(OUT+'y1_pe.pkl','wb'))
open(OUT+'summary_part1.txt','w').write('\n'.join(L))
