import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, run_sweep as rs
from sb_knobs import KnobPolicy
ROOT='/kaggle/input/competitions/neurips-2026-smart-buildings'
ev=rs._load_evaluate(ROOT)
for scen,pk in (('building_train_1/phoenix_5','clk_phx'),('building_train_1/fairbanks_1','clk_fb')):
    d=rs.find_scenario_dir(ROOT,scen); env=ev.load_hybrid_environment(d/'config.gin'); env.metrics_path=None
    meta=ev.create_building_meta_data(env,d); p=KnobPolicy(meta,env.action_spec())
    df=pd.read_pickle(f'./tou_out/{pk}.pkl'); sim=pd.to_datetime(df.sim_pre)
    ht=(sim.dt.hour+sim.dt.minute/60).values; hr=df.pol_hour.values
    S,E=p.start,p.end; lead=p.arrival_lead*p.size_scale
    print(scen,'start',S,'end',E,'prestart',p.prestart,'arrival_lead',p.arrival_lead,'size_scale==1 zones',int((p.size_scale==1.).sum()),'/',len(lead),'early',p.early_hours)
    conds={
     'early: remaining>2.0': lambda h:((S-h)%24)>2.0,
     'lead: remaining<=lead': lambda h:np.any(((S-h)%24)[:,None]<=lead[None,:],axis=1),
     'prestart progress (cont.)': lambda h:np.clip(1-((S-h)%24)/p.prestart,0,1),
     'window: (h-S)%24<E-S': lambda h:((h-S)%24)<(E-S)%24,
     'window: (h-S)%24>=.5-1e-6': lambda h:((h-S)%24)>=.5-1e-6,
    }
    for k,f in conds.items():
        a,b=f(hr),f(ht)
        if a.dtype==bool: print('  %-28s flips vs true clock: %d'%(k,int((a!=b).sum())), (sim[a!=b].dt.strftime('%H:%M').value_counts().to_dict() if (a!=b).any() else ''))
        else: print('  %-28s max |diff| %.2e'%(k,np.abs(a-b).max()))
