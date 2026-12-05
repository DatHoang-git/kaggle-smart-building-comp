import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
from y1_lib import *
from y1_ev import days_ok
OUT='./y1_out/'
PE=pickle.load(open(OUT+'y1_pe.pkl','rb'))['PE']
L=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); L.append(s)
P('\n=== 4. VALUE ESTIMATE (proportional ESTIMATE from existing oracle runs, NOT a simulation) ===')
P('Oracle = o_out/*_pass2C (OraclePolicy H=2h, L=1h, eco_floor=1; same occupancy realisation as pass1; sees future occupancy): releases zone z when it stays empty >2h, ramps back 1h before arrival.')
P('Where can an inferred policy act? p_empty>0.9 is never reached in 8-13h (arrival phase: a not-yet-arrived zone still has 1-2 people to come, P(empty after 3 steps) <= ~0.83) => only 13-19h.')
P('Estimate = oracle total gain x (share of that gain earned on occupied weekdays 13-19h, post-burn-in days) x (fraction of oracle-released zone-steps in 13-19h that the inferred policy also releases at p_empty>0.9).')
P('Penalty side NOT estimated (no comfort-cost model for a falsely released occupied zone); only counts of false releases are given.')
for nm,f1,f2 in (('fairbanks_1(30d)','o_out/fb_pass1.npz','o_out/fb_pass2C.npz'),('atlanta_1(30d)','o_out/at_pass1.npz','o_out/at_pass2C.npz')):
    D=load(nm); a=np.load(B+f1); b=np.load(B+f2); occ=D['occ']; n,nz=D['n'],D['nz']
    assert np.array_equal(a['occ'],b['occ'])
    l1,l2=a['loss'],b['loss']; gain=100*(1-l2.mean()/l1.mean()); dl=l1-l2
    h=D['hour']; wk=D['dow']<5; day,occd=days_ok(D); occday=np.isin(day,occd); keep=np.isin(day,occd[1:])
    per={'weekday occupied 6-8h':wk&keep&(h>=6)&(h<8),'weekday occupied 8-13h':wk&keep&(h>=8)&(h<13),'weekday occupied 13-19h':wk&keep&(h>=13)&(h<19)}
    other=~(per['weekday occupied 6-8h']|per['weekday occupied 8-13h']|per['weekday occupied 13-19h'])
    P('%s: oracle loss %.6f -> %.6f = -%.2f%%. Share of the total oracle gain by period: '%(nm,l1.mean(),l2.mean(),gain)+'; '.join('%s %.2f'%(k,dl[m].sum()/dl.sum()) for k,m in per.items())+'; all other times (nights, weekends, holidays, burn-in day) %.2f'%(dl[other].sum()/dl.sum()))
    nxt=np.full((n+1,nz),10**6.)
    for i in range(n-1,-1,-1): nxt[i]=np.where(occ[i]>1e-9,0.,nxt[i+1]+1)
    R=nxt[:n]>24
    for qlab,key in (('MF-emp','MF-emp (PRIMARY)'),):
        pe=PE[nm][key]; Q=pe>0.9; Wk=per['weekday occupied 13-19h']; Qw=a['QG'][:,:nz]
        c=lambda M: M[Wk].sum(); share=dl[Wk].sum()/dl.sum()
        f_cnt=c(Q&R)/c(R); f_q=(Qw*(Q&R))[Wk].sum()/(Qw*R)[Wk].sum()
        ndays=len(set(day[Wk]))
        P('   13-19h window (%d days): oracle-released zone-steps %d, inferred-released %d, overlap %d ; capture fraction by zone-steps %.3f, reheat-Q-weighted %.3f'%(ndays,c(R),c(Q),c(Q&R),f_cnt,f_q))
        for lab,f in (('zone-step',f_cnt),('reheat-weighted',f_q)):
            P('   ESTIMATE (%s weights): ~%.2f%% of loss (= %.0f%% of the oracle total %.2f%%), gross'%(lab,gain*share*f,100*share*f,gain))
        nf=int((Q&(occ>0))[Wk].sum()); P('   false releases in window: %d occupied zone-steps (%.1f per day of %d zone-steps) ; released but oracle would not (empty<2h ahead or occupied): %d'%(nf,nf/ndays,nz*12*6,int((Q&~R)[Wk].sum())))
open(OUT+'summary_part2.txt','w').write('\n'.join(L))
