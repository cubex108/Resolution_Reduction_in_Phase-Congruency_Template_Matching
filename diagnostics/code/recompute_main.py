"""Post-audit input exclusion; reuse the complete frozen scalar outputs."""
from pathlib import Path
import sys,json,csv,hashlib,math
sys.dont_write_bytecode=True
ORIGINAL=Path(__file__).resolve().parents[1]
OUT=ORIGINAL/'analysis/main'
import summarize_results as stats
import numpy as np

def read(p):return json.loads(p.read_text('utf-8'))
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvwrite(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
def compare(a,b,path='',failures=None):
 if failures is None:failures=[]
 if isinstance(a,dict) and isinstance(b,dict):
  if set(a)!=set(b):failures.append(path+':keys')
  for k in a.keys()&b.keys():compare(a[k],b[k],path+'/'+k,failures)
 elif isinstance(a,list) and isinstance(b,list):
  if len(a)!=len(b):failures.append(path+':length')
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i),failures)
 elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
  if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):failures.append(path+':number')
 elif a!=b:failures.append(path+':value')
 return failures

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 source=ORIGINAL/'results/main_rows.jsonl';original=read(ORIGINAL/'results/statistics/statistical_summary.json');protocol=read(ORIGINAL/'results/protocol.json')
 rows=stats.read_records(source)
 print('Reproducing full-cohort scalar statistics',len(rows),flush=True)
 full=stats.summarize_records(rows,n_boot=10000,correlation_boot=2000,seed=12345,expected_offsets=protocol['offsets'])
 fail=[]
 for key in full:compare(full[key],original[key],key,fail)
 save(OUT/'full_cohort_parity.json',dict(passed=not fail,failures=fail,source_sha256=sha(source),compared_fields=list(full)))
 if fail:raise ValueError('Full-cohort statistics failed parity: '+str(fail[:12]))
 save(OUT/'archived_full_cohort_statistics.json',original)
 save(OUT/'archived_full_cohort_protocol.json',protocol)
 filtered_protocol=dict(protocol,pairs=[p for p in protocol['pairs'] if p['pair_id']!='Label_4_12'],retrospective_exclusion={'pair_id':'Label_4_12','criterion':'Retrospective input quality, independent of performance'})
 save(OUT/'primary_protocol.json',filtered_protocol)
 primary=[r for r in rows if r['pair_id']!='Label_4_12'];removed=[r for r in rows if r['pair_id']=='Label_4_12']
 assert len(primary)==10164 and len(removed)==84
 with (OUT/'primary_rows.jsonl').open('w',encoding='utf-8') as f:
  for r in primary:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
 csvwrite(OUT/'excluded_rows.csv',removed)
 print('Recomputing primary scalar statistics',len(primary),'records; excludes',len(removed),flush=True)
 result=stats.summarize_records(primary,n_boot=10000,correlation_boot=2000,seed=12345,expected_offsets=protocol['offsets'])
 result.update(input_file=str(source),input_sha256=sha(source),cohort_rule='Retrospective exact input-quality exclusion of Label_4_12; all other outputs unchanged',primary_record_count=len(primary),excluded_record_count=len(removed))
 save(OUT/'statistical_summary.json',result)
 for key in ('pair_metrics','offset_metrics','configuration_summaries','contrasts','shape_error_correlations'):csvwrite(OUT/(key+'.csv'),result[key])
 # Offsets use the established equal-pair/within-offset bootstrap from original figure preparation.
 offset_rows=[];pids={ds:[p['pair_id'] for p in protocol['pairs'] if p['dataset']==ds and p['pair_id']!='Label_4_12'] for ds in ('SAR','Label','NIR')}
 index={(r['pair_id'],r['strategy'],r['measure'],tuple(r['offset'])):r for r in primary}
 for di,ds in enumerate(('SAR','Label','NIR')):
  ids=pids[ds];rng=np.random.default_rng(20261017+di);boot=rng.integers(0,len(ids),size=(10000,len(ids)))
  for method in stats.STRATEGIES:
   for measure in ('MI','CCRE'):
    errors=np.array([[index[pid,method,measure,tuple(off)]['err'] for off in protocol['offsets']] for pid in ids]);success=np.array([[index[pid,method,measure,tuple(off)]['success3'] for off in protocol['offsets']] for pid in ids],float)
    ci=np.quantile(np.sqrt(np.mean(np.square(errors)[boot],axis=1)),[.025,.975],axis=0);sci=np.quantile(success[boot].mean(axis=1),[.025,.975],axis=0)
    for oi,off in enumerate(protocol['offsets']):offset_rows.append(dict(dataset=ds,strategy=method,measure=measure,offset_id=oi+1,delta_row=off[0],delta_col=off[1],n_pairs=len(ids),rmse_px=float(np.sqrt(np.mean(errors[:,oi]**2))),ci_low=float(ci[0,oi]),ci_high=float(ci[1,oi]),success_rate=float(success[:,oi].mean()),success_ci_low=float(sci[0,oi]),success_ci_high=float(sci[1,oi])))
 csvwrite(OUT/'figure_offsets.source.csv',offset_rows)
 save(OUT/'validation.json',dict(passed=True,full_cohort_parity_passed=True,planned_pairs=121,primary_records=len(primary),excluded_records=len(removed),dataset_pair_counts=result['dataset_pair_counts'],configuration_summaries=len(result['configuration_summaries']),contrasts=len(result['contrasts']),shape_error_correlations=len(result['shape_error_correlations']),offset_summaries=len(offset_rows),bootstrap_unit='pair_id, retaining all six offsets',bootstrap_replicates=10000,correlation_bootstrap=2000,seed=12345))
 print('COMPLETE main',result['dataset_pair_counts'],flush=True)
if __name__=='__main__':main()
