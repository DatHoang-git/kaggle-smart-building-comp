"""E0: gas floor analysis from s0 pickles.  usage: o_e0.py pkl"""
import sys, pickle, numpy as np
AIR=1207.2; TD=308.15
def load(p):
    d=pickle.load(open(p,'rb')); return d['tr']
def analyse(tr, tag):
    n=len(tr); K=len(tr[0]['per'])
    rows=[]
    for s in tr:
        ts=s['ts']; Tz=s['tpre']; nz=len(Tz)
        Tsa=np.zeros(nz); Tmix=np.zeros(nz); rec=np.zeros(nz); Toa=s['amb']
        for k,dg in enumerate(s['dg']):
            ids=dg['ids']; p=s['per'][k]
            Tmix[ids]=p['mixed']; rec[ids]=p['rec']
            Tsa[ids]=min(p['mixed'],p['sat_sp']) if p['run'] else p['mixed']
        G=s['Gfinal']; Q=s['Qfinal']
        Qz=G*(Tsa-Tz)+Q                      # net heat into zone [W] (policy's G,Q)
        # architect floor: free flow
        F0=np.where(Qz>0,Qz*(TD-Tsa)/(TD-Tz),0.)
        # floor with damper floor Gmin=76.35 W/K (P=200Pa, f=2): reheat=max(0,Qz+G(Tz-Tsa)), G=max(Gmin,Qz/(TD-Tz))
        Gmin=AIR*0.1*2.0*np.sqrt(200/2000)
        Gf=np.maximum(Gmin,np.maximum(Qz,0)/(TD-Tz))
        runz=np.zeros(nz,bool)
        for k,dg in enumerate(s['dg']): runz[dg['ids']]=bool(s['per'][k]['run'])
        F1=np.where(runz,np.maximum(0,Qz+Gf*(Tz-Tsa)),0.)
        # components of actual reheat Q = Qz + G(Tz-Tsa)
        vent=G*(1-rec)*(Tz-Toa)                   # outdoor-air share heated OAT->Tz
        Tret=(Tmix-(1-rec)*Toa)/np.maximum(rec,1e-9)
        recm=G*rec*(Tz-Tret)                      # return air vs zone temp mismatch
        cool=G*(Tmix-Tsa)                         # extra reheat because AHU cooled air below mixed
        rows.append(dict(ts=ts,Tz=Tz,Qz=Qz,Q=Q,G=G,F0=F0,F1=F1,vent=vent,recm=recm,cool=cool,Tsa=Tsa,Toa=Toa,
                         coil=s['coil'],burner=s['burner'],loss=s['loss'],dT=(s['Tnew']-s['Tprev']),
                         flow=sum(p['flow'] for p in s['per']), Gsum=G.sum()/AIR, now=s['now']))
    return rows
def report(rows, tag, occ_fn=None):
    ts=[r['ts'] for r in rows]; hour=np.array([t.hour+t.minute/60 for t in ts]); wk=np.array([t.dayofweek>=5 for t in ts])
    S=lambda k: np.array([np.sum(r[k]) for r in rows])
    Qz=S('Qz'); Qp=S('Q'); F0=S('F0'); F1=S('F1'); vent=S('vent'); recm=S('recm'); cool=S('cool')
    coil=np.array([r['coil'] for r in rows]); burner=np.array([r['burner'] for r in rows]); loss=np.array([r['loss'] for r in rows])
    cap=1.0  # tank storage: burner-coil-loss
    store=burner-coil-loss
    now=np.array([r['now'] for r in rows])
    print(f'=== {tag}: steps {len(rows)}  {ts[0]} .. {ts[-1]}')
    print(f'mean kW: burner {burner.mean()/1e3:.1f} coil(meas) {coil.mean()/1e3:.1f} reheat(pred sumQ) {Qp.mean()/1e3:.1f}  tank loss {loss.mean()/1e3:.1f} storage {store.mean()/1e3:.1f}')
    print(f'pred/meas coil: {Qp.sum()/coil.sum():.4f}; Gsum vs AHU flow: {np.mean([r["Gsum"] for r in rows])/np.mean([r["flow"] for r in rows]):.3f}')
    print(f'mean kW: Qz(net zone heat) {Qz.mean()/1e3:.1f}  F0(arch floor,reheat) {F0.mean()/1e3:.1f}  F1(+damper floor) {F1.mean()/1e3:.1f}')
    for nm,m in (('ALL',np.ones(len(rows),bool)),('now(comfort mode)',now),('not now',~now),('weekday',~wk),('weekend',wk)):
        if m.sum()==0: continue
        r0=coil[m].sum()/F0[m].sum(); r1=coil[m].sum()/F1[m].sum()
        b0=burner[m].sum()/(F0[m].sum()+loss[m].sum()); b1=burner[m].sum()/(F1[m].sum()+loss[m].sum())
        print(f'{nm:20s} n={m.sum():4d} coil/F0={r0:.3f} coil/F1={r1:.3f} | burner/(F0+loss)={b0:.3f} burner/(F1+loss)={b1:.3f}')
    print('hour  n  coil_kW  F0_kW  F1_kW  coil/F0  coil/F1  burner/(F1+loss)')
    for h in range(24):
        m=(np.floor(hour)==h)
        if m.sum()==0: continue
        print(f'{h:4d} {m.sum():3d} {coil[m].mean()/1e3:7.1f} {F0[m].mean()/1e3:6.1f} {F1[m].mean()/1e3:6.1f}  {coil[m].sum()/max(F0[m].sum(),1):6.2f}  {coil[m].sum()/max(F1[m].sum(),1):6.2f}  {burner[m].sum()/max(F1[m].sum()+loss[m].sum(),1):6.2f}')
    # components (policy-predicted reheat Qp = Qz + vent + recm + cool, exactly by construction)
    res=Qp-(Qz+vent+recm+cool)
    tot=burner.mean()
    print('component breakdown of burner gas (kW, share):')
    for nm,v in (('(i) net zone heat Qz (envelope loss + storage - gains)',Qz),('(ii) ventilation: OA share heated OAT->Tz',vent),('(iii a) return-air mismatch rec*(Tz-Tret)',recm),('(iii b) reheat of AHU-cooled air',cool),('recon residual',res),('tank standing loss',loss),('tank storage/coil-model err (burner-coil-loss + coil-sumQ)',store+coil-Qp)):
        print(f'   {nm:62s} {v.mean()/1e3:7.1f} kW  {100*v.mean()/tot:6.1f}%')
    print(f'   sum check: {(Qz+vent+recm+cool+loss+store+coil-Qp).mean()/1e3:.1f} vs burner {tot/1e3:.1f} (kW)')
    # zones with Qz<0 : count
    nneg=np.mean([np.mean(r['Qz']<0) for r in rows]); print(f'fraction of zone-steps with Qz<0 (net cooling): {nneg:.3f}')
    # per-step fraction of zone-steps at damper floor
    atmin=np.mean([np.mean(r['G']<1.05*AIR*0.1*2*np.sqrt(.1)) for r in rows]); print(f'fraction zone-steps at min-flow floor: {atmin:.3f}')
    return dict(hour=hour,coil=coil,F0=F0,F1=F1,burner=burner,loss=loss,now=now)
if __name__=='__main__':
    for p in sys.argv[1:]:
        rows=analyse(load(p),p); report(rows,p)
