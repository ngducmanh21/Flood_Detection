from pathlib import Path
import json,numpy as np,pandas as pd
B=Path(__file__).resolve().parent
allrows=[]
for year in [2023,2024,2025]:
 j=json.load(open(B/'raw'/f'manual_{year}.json'))
 allrows += [(pd.Timestamp(p['Timestamp']).tz_convert('UTC'),float(p['Value']['Numeric'])) for p in j['Points']]
a=pd.DataFrame(allrows,columns=['time','level']).set_index('time').sort_index()
conflicts=a.groupby(level=0)['level'].agg(lambda x:x.max()-x.min());assert (conflicts<1e-5).all()
a=a[~a.index.duplicated()]['level'];a=a[(a.index.minute==0)&(a.index.second==0)&(a.index.hour%6==0)];a=a.where(a>0)
grid=pd.date_range('2023-01-01T00:00:00Z','2025-09-29T18:00:00Z',freq='6h');a=a.reindex(grid);valid=a.notna();last=pd.Series(grid.where(valid),index=grid).ffill();age=pd.Series((grid-last.values).total_seconds()/3600,index=grid) if False else pd.Series([(t-l).total_seconds()/3600 if pd.notna(l) else np.nan for t,l in zip(grid,last)],index=grid)
filled=a.ffill();g=np.stack([filled.values,valid.astype(float).values,age.values],-1)
issues=[];gauges=[];targets=[];split=[];cal=[];rends=[]
for i in range(28,len(grid)-4):
 t=grid[i];future=[i+1,i+2,i+4];hist=g[i-27:i+1]
 if not valid.iloc[future].all() or not np.isfinite(hist).all() or (hist[:,2]>24).any():continue
 if t<pd.Timestamp('2024-10-01',tz='UTC') and grid[i+4]<pd.Timestamp('2024-10-01',tz='UTC'):s=0
 elif pd.Timestamp('2024-10-01',tz='UTC')<=t and grid[i+4]<pd.Timestamp('2025-01-01',tz='UTC'):s=1
 elif pd.Timestamp('2025-07-01',tz='UTC')<=t and grid[i+4]<pd.Timestamp('2025-09-30',tz='UTC'):s=2
 else:continue
 re=pd.date_range(t-pd.Timedelta(hours=4+27*6),periods=28,freq='6h')
 if re[0]<pd.Timestamp('2023-01-01T08:00:00Z'):continue
 issues.append(int(t.timestamp()));gauges.append(hist);targets.append(a.iloc[future].values);split.append(s);rends.append(np.array([int(x.timestamp()) for x in re],dtype=np.int64))
 cal.append([np.sin(2*np.pi*t.day_of_year/365.25),np.cos(2*np.pi*t.day_of_year/365.25),np.sin(2*np.pi*t.hour/24),np.cos(2*np.pi*t.hour/24)])
arrays=dict(gauge=np.array(gauges,np.float32),target=np.array(targets,np.float32),split=np.array(split,np.int8),issue_seconds=np.array(issues,np.int64),rain_end_seconds=np.array(rends,np.int64),calendar=np.array(cal,np.float32))
assert (arrays['rain_end_seconds'][:,-1]+14400==arrays['issue_seconds']).all()
assert (np.diff(arrays['rain_end_seconds'],axis=1)==21600).all()
for name,mask in [('development',arrays['split']<2),('locked_test',arrays['split']==2)]:np.savez_compressed(B/'data'/f'{name}_gauge.npz',**{k:v[mask] for k,v in arrays.items()})
sets=[set((arrays['issue_seconds'][arrays['split']==s,None]+np.array([6,12,24])*3600).ravel()) for s in [0,1,2]]
assert all(not sets[a]&sets[b] for a,b in [(0,1),(0,2),(1,2)])
report={'source':'Manual water level, same series for all periods','history_steps':28,'step_hours':6,'horizons_hours':[6,12,24],'partitions':{n:{'n':int((arrays['split']==s).sum()),'first_issue':str(pd.to_datetime(arrays['issue_seconds'][arrays['split']==s][0],unit='s',utc=True)),'last_issue':str(pd.to_datetime(arrays['issue_seconds'][arrays['split']==s][-1],unit='s',utc=True))} for s,n in enumerate(['train','validation','locked_test'])},'no_target_timestamp_overlap':True,'labels_are_observed_not_interpolated':True,'test_values_or_metrics_inspected':False}
(B/'data/gauge_build_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
