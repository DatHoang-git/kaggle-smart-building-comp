import numpy as np, os, glob
O='./w6_out'
W4='./w4_out'
def L(p):
    if not os.path.exists(p): return None
    d=np.load(p); return {k:d[k] for k in ('loss','comfort','energy','carbon')}
cells=[('0504fb(in-sample)',1728,{'V0':W4+'/f_v6.npz','VA':W4+'/f_zs10.npz','VB':W4+'/f_w350.npz','VC':W4+'/f_zs10w350.npz'})]
for t,n in [('0502fb',1728),('0507fb',1728),('0521fb',1728),('0502ph',864),('0500fb',1008),('0500fb1728',1728)]:
    cells.append((t,n,{v:f'{O}/{"c" if "1728" in t and t.startswith("0500") else "b"}{t}_{v}.npz' for v in ('V0','VA','VB','VC')}))
out=[]
hdr='%-18s %-3s %6s | %9s %8s %8s %8s | %7s %7s %7s %7s | day-loss<0'%('cell','var','steps','loss','comf','energy','carbon','d_loss%','d_comf%','d_en%','d_carb%')
out.append(hdr)
def pc(a,b): return 100*(a-b)/b if b>0 else float('nan')
for t,n,ps in cells:
    b=L(ps['V0'])
    if b is None: continue
    n=min(n,len(b['loss']))
    for v in ('V0','VA','VB','VC'):
        r=L(ps[v])
        if r is None: continue
        m=min(len(r['loss']),n)
        mb={k:b[k][:m].mean() for k in b}; mr={k:r[k][:m].mean() for k in r}
        # per-day (288 steps) paired deltas in loss
        nd=m//288
        dd=[(r['loss'][i*288:(i+1)*288].mean()-b['loss'][i*288:(i+1)*288].mean()) for i in range(nd)]
        neg=sum(x<0 for x in dd)
        if v=='V0':
            out.append('%-18s %-3s %6d | %9.5f %8.5f %8.5f %8.5f |'%(t,v,m,mr['loss'],mr['comfort'],mr['energy'],mr['carbon']))
        else:
            out.append('%-18s %-3s %6d | %9.5f %8.5f %8.5f %8.5f | %+7.2f %+7.1f %+7.1f %+7.1f | %d/%d days'%(t,v,m,mr['loss'],mr['comfort'],mr['energy'],mr['carbon'],pc(mr['loss'],mb['loss']),pc(mr['comfort'],mb['comfort']),pc(mr['energy'],mb['energy']),pc(mr['carbon'],mb['carbon']),neg,nd))
            # decomposition of loss delta (absolute)
            dl=mr['loss']-mb['loss']; dc=mr['comfort']-mb['comfort']; de=mr['energy']-mb['energy']; dk=mr['carbon']-mb['carbon']
            out.append('%-18s     abs delta: loss %+.5f = comfort %+.5f + energy %+.5f + carbon %+.5f  (comfort share of base loss %.0f%%)'%('',dl,dc,de,dk,100*mb['comfort']/mb['loss']))
print('\n'.join(out))
open(O+'/an_table2.txt','w').write('\n'.join(out)+'\n')
