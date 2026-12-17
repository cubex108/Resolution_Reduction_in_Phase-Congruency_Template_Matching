"""Single-thread, same-work-crop timing of the explicitly named inference bundles."""
from pathlib import Path
import sys,argparse,time,platform,json
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
from run_recent_benchmark import BASE,OUT,load,read_pair,crop_query,save,csvwrite,sha
from match_adapters import AuthorMatcher,decode_matches
from imaging_core import extract_feature
from matching_metrics import similarity_maps
import cv2,numpy as np,torch
cv2.setNumThreads(1)
TIMING=HOME/'timing';TIMING.mkdir(exist_ok=True)
BUNDLES=('full_pc','down_pc','mfpc','xfeat_star','minima_loftr')

def subset(c):
    chosen=[]
    for pair in c['pairs']:
        points=[p for p in pair['points'] if p['status']=='ok']
        if points:chosen.append((pair,points[0]))
        if len(chosen)==24:break
    return chosen

def scalar(aw,bw,method):
    t0=time.perf_counter_ns()
    a=extract_feature(aw,method,wavelet='db2',level=1,detail_scale=1.0)
    b=extract_feature(bw,method,wavelet='db2',level=1,detail_scale=1.0)
    t1=time.perf_counter_ns()
    maps=similarity_maps(a[192:320,192:320],b[32:480,32:480],step=2,bins=32,template_range=(0,1),search_range=(0,1))
    predictions={key:np.unravel_index(np.argmax(maps[key]),maps[key].shape) for key in ('MI','CCRE')}
    t2=time.perf_counter_ns()
    return dict(feature_ms=(t1-t0)/1e6,matching_ms=(t2-t1)/1e6,total_ms=(t2-t0)/1e6,predictions={k:list(map(int,v)) for k,v in predictions.items()})

def learned(aw,bw,model):
    t0=time.perf_counter_ns();aa,bb=model.match(aw,bw);t1=time.perf_counter_ns()
    pred=decode_matches(aa,bb,128);t2=time.perf_counter_ns()
    return dict(feature_matching_ms=(t1-t0)/1e6,adapter_ms=(t2-t1)/1e6,total_ms=(t2-t0)/1e6,prediction=pred)

def run(bundle):
    protocol,c=load()
    selection=subset(c)
    chosen=[dict(pair_id=p['pair_id'],point_id=q['point_id']) for p,q in selection]
    selection_path=TIMING/'selection_before_timing.json'
    if selection_path.exists():assert json.loads(selection_path.read_text('utf-8'))['selection']==chosen
    else:save(selection_path,dict(selection=chosen,rule=protocol['plan']['timing']['selection'],frozen_before_timing=True))
    crops=[]
    for pair,point in selection:
        a,b,_=read_pair(pair);aw,bw,*_=crop_query(a,b,point['a_processed_xy'],point['nominal_b_processed_xy']);crops.append((aw,bw))
    model=AuthorMatcher(bundle) if bundle in ('xfeat_star','minima_loftr') else None
    fn=(lambda aw,bw:learned(aw,bw,model)) if model else (lambda aw,bw:scalar(aw,bw,bundle))
    warm=[fn(*crops[0]) for _ in range(3)]
    rows=[]
    for repeat in range(3):
        for i,((pair,point),(aw,bw)) in enumerate(zip(selection,crops)):
            v=fn(aw,bw)
            rows.append(dict(bundle=bundle,pair_id=pair['pair_id'],point_id=point['point_id'],repeat=repeat+1,**v))
        print(bundle,'measured repetition',repeat+1,'of 3',flush=True)
    save(TIMING/(bundle+'.json'),dict(protocol_signature=protocol['signature'],bundle=bundle,warmups=warm,records=rows,
        execution=dict(device='cpu',torch_version=torch.__version__,torch_threads=torch.get_num_threads(),
            opencv_threads=cv2.getNumThreads(),python=sys.version,platform=platform.platform()),
        code_hash=sha(Path(__file__)),scope=protocol['plan']['timing']))
    summarize()

def summarize():
    records=[];summaries=[]
    for bundle in BUNDLES:
        p=TIMING/(bundle+'.json')
        if not p.exists():continue
        v=json.loads(p.read_text('utf-8'));rows=v['records'];records.extend(rows)
        pairs=[]
        for pair_id in dict.fromkeys(r['pair_id'] for r in rows):
            r=[r for r in rows if r['pair_id']==pair_id]
            assert len(r)==3
            pairs.append(dict(pair_id=pair_id,**{k:float(np.median([q[k] for q in r])) for k in r[0] if k.endswith('_ms')}))
        total=[r['total_ms'] for r in pairs]
        summaries.append(dict(bundle=bundle,pairs=len(pairs),measured_trials=len(rows),template_size=128,
            pair_median_total_ms=float(np.median(total)),q25_total_ms=float(np.percentile(total,25)),q75_total_ms=float(np.percentile(total,75)),
            **{k:float(np.median([r[k] for r in pairs])) for k in pairs[0] if k.endswith('_ms') and k!='total_ms'}))
    save(TIMING/'summary.json',summaries);csvwrite(TIMING/'summary.csv',summaries);csvwrite(TIMING/'all_trials.csv',records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','summarize']);p.add_argument('--bundle',choices=BUNDLES);a=p.parse_args()
    if a.mode=='run':run(a.bundle)
    else:summarize()
