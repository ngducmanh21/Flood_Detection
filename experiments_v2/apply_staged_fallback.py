from pathlib import Path
import json,shutil,hashlib
import torch
B=Path(__file__).resolve().parent;R=B/'results';assert not (R/'TEST_EVALUATED.json').exists();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();archive=B/'checkpoints/raw_correction_candidates';archive.mkdir(exist_ok=True);decisions=[]
assert (R/'NO_RAIN_TRAINING_COMPLETE.json').exists()
assert not (R/'STAGED_FALLBACK_COMPLETE.json').exists()
for kind,marker in [('staged_attention','STAGED_TRAINING_COMPLETE.json'),('staged_no_rain','NO_RAIN_TRAINING_COMPLETE.json')]:
 shutil.copy2(R/marker,archive/marker);done=json.load(open(R/marker))
 for seed in [42,43,44]:
  p=B/'checkpoints'/f'{kind}_{seed}.pt';jpath=R/f'final_training_{kind}_{seed}.json';j=json.load(open(jpath));base=json.load(open(R/f'final_training_gauge_tcn_{seed}.json'));shutil.copy2(p,archive/p.name);shutil.copy2(jpath,archive/jpath.name)
  fallback=j['best_epoch']==0 or j['validation_selection_MSE_m2']>=base['validation_selection_MSE_m2']
  decisions.append({'model':kind,'seed':seed,'raw_correction_best_epoch':j['best_epoch'],'correction_candidate_validation_MSE_m2':j['validation_selection_MSE_m2'],'base_validation_MSE_m2':base['validation_selection_MSE_m2'],'use_exact_gauge_fallback':fallback})
  if fallback:
   ck=torch.load(p,map_location='cpu',weights_only=True);ck['state_dict']['fusion.head.2.weight'].zero_();ck['state_dict']['fusion.head.2.bias'].zero_();ck['best_epoch']=0;ck['correction_disabled']=True;torch.save(ck,p)
   j['raw_correction_best_epoch']=j['best_epoch'];j['best_epoch']=0;j['validation_selection_MSE_m2']=base['validation_selection_MSE_m2'];j['validation_clean']=base['validation_clean'];j['correction_disabled']=True;j['history'][0]['val_MSE_m2']=base['validation_selection_MSE_m2'];j['history'][0]['val_MAE_cm']=next(x['val_MAE_cm'] for x in base['history'] if x['epoch']==base['best_epoch']);jpath.write_text(json.dumps(j,indent=2))
  done['checkpoint_hashes'][p.name]=sha(p)
 done['validation_fallback_plan_sha256']=sha(B/'staged_fallback_plan.json');(R/marker).write_text(json.dumps(done,indent=2))
(R/'STAGED_FALLBACK_COMPLETE.json').write_text(json.dumps({'plan_sha256':sha(B/'staged_fallback_plan.json'),'source_sha256':sha(B/'apply_staged_fallback.py'),'decisions':decisions},indent=2));print(json.dumps(decisions,indent=2))
