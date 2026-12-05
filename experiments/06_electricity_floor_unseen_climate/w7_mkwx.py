"""w7: build synthetic marine-mild weather csv (from atlanta compressed) + weather yamls for chosen strips."""
import pandas as pd, numpy as np
D='/tmp/sk_clone/starter-kit/smart_buildings/weather/csv/'; O='./w7_out/wx/'
a=pd.read_csv(D+'atlanta.csv')
T=a.TempC.values; Td=a.DewPointC.values
Tn=10+0.45*(T-T.mean()); gap=np.maximum(T-Td,0)*0.4
m=a.copy(); m['TempC']=Tn.round(1); m['DewPointC']=(Tn-gap).round(1); m['Humidity']=np.minimum(100,a.Humidity+15)
m['TempF']=m.TempC*9/5+32; m['StationName']='SYN-marine-mild'; m['Location']='SYN marine mild (compressed atlanta), SYN'
m.to_csv(O+'marine.csv')
m['t']=pd.to_datetime(m.Time,format='%Y%m%d-%H%M'); m=m.set_index('t')
rows=[]
for st in pd.date_range('2023-01-01 06:00','2023-12-24 06:00',freq='7D'):
    w=m.loc[st:st+pd.Timedelta(days=7)-pd.Timedelta(hours=1)]
    rows.append((st,round(w.TempC.mean(),1),w.TempC.min(),w.TempC.max(),round(w.TempC.diff(24).abs().mean(),2)))
r=pd.DataFrame(rows,columns='start mean min max day2day'.split()); print(r.assign(d=(r['mean']-11).abs()).sort_values('d').head(5))
