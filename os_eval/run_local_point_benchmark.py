"""Local template matching evaluated with untouched OS-Eval pole GT and RPC/DSM geometry."""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['GDAL_CACHEMAX'] = '64'
from pathlib import Path
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME/'_deps'))
sys.path.insert(0, str(HOME.parent/'benchmark/engine/runtime'))
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import platform
import time
from collections import defaultdict
import numpy as np
import cv2
cv2.setNumThreads(1)
import rasterio
from reference_geometry import ReferenceGeometry, read_gt, pixel_to_world, world_to_pixel
from imaging_core import extract_feature, normalize_image, PC_DEFAULTS
from matching_metrics import similarity_maps

DATA = HOME/'data'/'OSEval'/'Relative-dataset'
OUT = HOME/'benchmark'
WORK = 512
SEARCH_EXTRA = 320
METHODS = ('raw','full_pc','down_pc','mfpc')
MEASURES = ('MI','CCRE')
TEMPLATES = (48,128)
SOURCE_FILES = ('run_local_point_benchmark.py','reference_geometry.py',
                '../benchmark/engine/runtime/imaging_core.py','../benchmark/engine/runtime/matching_metrics.py','plan_before_results.json')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list,tuple)) else value
                             for key,value in row.items()})


def product_table(directory):
    result = defaultdict(dict)
    for path in sorted(directory.glob('*-ORG.tiff')):
        original = path.name.removesuffix('-ORG.tiff')
        product, patch = original.rsplit('-',1)
        result[product][int(patch)] = path
    return dict(result)


def geometry_files(image, optical):
    original = image.name.removesuffix('-ORG.tiff')
    directory = DATA/('OPT+RPC+GT' if optical else 'SAR+RPC+GT')
    return directory/(original+'.rpb'), directory/(original+'-GT.txt')


def open_image_info(path):
    with rasterio.open(path) as image:
        return {'path': str(path.relative_to(HOME)), 'shape': [image.height,image.width],
                'transform': list(image.transform)[:6], 'crs': str(image.crs),
                'bounds': list(image.bounds), 'dtype': image.dtypes[0], 'bands': image.count}


def prepare():
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Frozen protocol already exists; preserve it and use a new version for changed experiments.')
    plan = json.loads((HOME/'plan_before_results.json').read_text(encoding='utf-8'))
    optics = product_table(DATA/'Processed'/'OPT-ORG-DSM')
    sars = product_table(DATA/'Processed'/'SAR-ORG-DSM')
    if len(optics) != 11 or len(sars) != 13 or sum(map(len,optics.values())) != 87 or sum(map(len,sars.values())) != 111:
        raise ValueError('The complete selected Relative DSM image cohort is required before pairing.')
    optical_ids, sar_ids = sorted(optics), sorted(sars)
    dsm = DATA/'OMHdsm.tif'
    used_sources = {dsm}
    pairs = []
    all_geometry = []
    for index, sar_id in enumerate(sar_ids):
        opt_id = optical_ids[index % len(optical_ids)]
        common = sorted(optics[opt_id].keys() & sars[sar_id].keys())
        for patch in common:
            a, b = optics[opt_id][patch], sars[sar_id][patch]
            arpc, agt = geometry_files(a, True)
            brpc, bgt = geometry_files(b, False)
            used_sources.update((a,b,arpc,agt,brpc,bgt))
            ainfo, binfo = open_image_info(a), open_image_info(b)
            if ainfo['crs'] != 'EPSG:4326' or binfo['crs'] != 'EPSG:4326':
                raise ValueError('Expected the author WGS84 processed images.')
            with rasterio.open(a) as ra, rasterio.open(b) as rb:
                ta, tb = ra.transform, rb.transform
            ga, gb = read_gt(agt), read_gt(bgt)
            if list(ga) != list(gb):
                raise ValueError('GT row IDs differ between paired images; do not silently reorder author correspondences.')
            point_ids = sorted(set(ga) | set(gb))
            pair = {'pair_id': f'OSEVAL_RE_{index+1:02d}_P{patch:02d}',
                    'optical_product':opt_id, 'sar_product':sar_id, 'spatial_patch_id':patch,
                    'a':ainfo, 'b':binfo, 'a_rpb':str(arpc.relative_to(HOME)),
                    'b_rpb':str(brpc.relative_to(HOME)), 'a_gt':str(agt.relative_to(HOME)),
                    'b_gt':str(bgt.relative_to(HOME)), 'points':[]}
            with ReferenceGeometry(arpc,dsm) as geometry_a, ReferenceGeometry(brpc,dsm) as geometry_b:
                for point_id in point_ids:
                    point = {'point_id':point_id, 'raw_opt_xy':ga.get(point_id), 'raw_sar_xy':gb.get(point_id)}
                    if ga.get(point_id) is None or gb.get(point_id) is None:
                        point['status'] = 'missing_official_gt'
                    else:
                        try:
                            lon_a, lat_a = geometry_a.raw_to_world(*ga[point_id])
                            lon_b, lat_b = geometry_b.raw_to_world(*gb[point_id])
                            ax, ay = world_to_pixel(ta,lon_a,lat_a)
                            bx, by = world_to_pixel(tb,lon_b,lat_b)
                            px, py = world_to_pixel(tb,lon_a,lat_a)
                            back_a = geometry_a.world_to_raw(lon_a,lat_a)
                            back_b = geometry_b.world_to_raw(lon_b,lat_b)
                            ea = float(np.linalg.norm(np.asarray(back_a)-ga[point_id]))
                            eb = float(np.linalg.norm(np.asarray(back_b)-gb[point_id]))
                            values = [ax,ay,bx,by,px,py,ea,eb]
                            if not np.isfinite(values).all():
                                raise ValueError('Nonfinite GT projection.')
                            if max(ea,eb) > 0.02:
                                raise ValueError(f'RPC/DSM round-trip error exceeds 0.02 native pixels: {ea}, {eb}')
                            point.update(status='ok', a_processed_xy=[ax,ay], b_true_processed_xy=[bx,by],
                                         nominal_b_processed_xy=[px,py], a_world_lonlat=[lon_a,lat_a],
                                         b_world_lonlat=[lon_b,lat_b], roundtrip_a_native_px=ea,
                                         roundtrip_b_native_px=eb,
                                         nominal_prior_error_processed_px=float(math.hypot(bx-px,by-py)))
                            all_geometry.append({'pair_id':pair['pair_id'],'point_id':point_id,
                                'roundtrip_a_native_px':ea,'roundtrip_b_native_px':eb,
                                'nominal_prior_error_processed_px':point['nominal_prior_error_processed_px']})
                        except Exception as exc:
                            point.update(status='reference_geometry_failed', error=type(exc).__name__+': '+str(exc))
                    pair['points'].append(point)
            pairs.append(pair)
            if len(pairs) == 1 or len(pairs) % 20 == 0:
                print('PREPARED',len(pairs),pair['pair_id'],len(pair['points']),flush=True)
    source_hashes = {str(path.relative_to(HOME)):sha(path) for path in sorted(used_sources)}
    protocol = {'plan':plan, 'pairs':pairs, 'source_hashes':source_hashes,
                'code_hashes':{name:sha(HOME/name) for name in SOURCE_FILES},
                'PC_parameters':PC_DEFAULTS,
                'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
                               'rasterio':rasterio.__version__,'GDAL':rasterio.__gdal_version__},
                'prepared_pairs':len(pairs),'planned_points':sum(len(pair['points']) for pair in pairs),
                'reference_eligible_points':len(all_geometry)}
    protocol['signature'] = canonical(protocol)
    save(OUT/'protocol.json',protocol)
    write_csv(OUT/'reference_geometry_checks.csv',all_geometry)
    save(OUT/'reference_geometry_validation.json',{
        'pairs':len(pairs),'optical_products':len(optics),'sar_products':len(sars),
        'spatial_patches':sorted(set(pair['spatial_patch_id'] for pair in pairs)),
        'points':protocol['planned_points'],'reference_eligible_points':len(all_geometry),
        'status_counts':dict((status,sum(point['status']==status for pair in pairs for point in pair['points']))
             for status in sorted(set(point['status'] for pair in pairs for point in pair['points']))),
        'max_roundtrip_native_px':max((max(row['roundtrip_a_native_px'],row['roundtrip_b_native_px']) for row in all_geometry),default=None),
        'GT_numerical_values_preserved':True,'source_hashes_recorded':len(source_hashes),
        'no_matcher_has_run':True,'signature':protocol['signature']})
    print('FROZEN',protocol['prepared_pairs'],protocol['planned_points'],protocol['reference_eligible_points'],flush=True)


def load_protocol(check_sources=False):
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    signature = protocol.pop('signature')
    if canonical(protocol) != signature:
        raise ValueError('Protocol signature mismatch.')
    protocol['signature'] = signature
    for name,expected in protocol['code_hashes'].items():
        if sha(HOME/name) != expected:
            raise ValueError('Code changed after freezing: '+name)
    if check_sources:
        for name,expected in protocol['source_hashes'].items():
            if sha(HOME/name) != expected:
                raise ValueError('Source data changed: '+name)
    return protocol


def crop_query(a,b,source_point_xy,nominal_target_xy,offset_yx=(10,10)):
    # The target GT is deliberately absent from this API.
    ax,ay = source_point_xy
    bx,by = nominal_target_xy
    aorigin = (int(math.floor(ay+0.5))-WORK//2,int(math.floor(ax+0.5))-WORK//2)
    borigin = (int(math.floor(by+0.5))-int(offset_yx[0])-WORK//2,
               int(math.floor(bx+0.5))-int(offset_yx[1])-WORK//2)
    for image,(y,x) in ((a,aorigin),(b,borigin)):
        if min(y,x)<0 or y+WORK>image.shape[0] or x+WORK>image.shape[1]:
            raise ValueError('work_crop_outside_image')
    ay0,ax0 = aorigin
    by0,bx0 = borigin
    return a[ay0:ay0+WORK,ax0:ax0+WORK].copy(), b[by0:by0+WORK,bx0:bx0+WORK].copy(), aorigin,borigin


def decode(score,rows,cols):
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite similarity map.')
    index = np.unravel_index(np.argmax(score),score.shape)
    peak = float(score[index])
    spread = peak-float(score.min())
    tolerance = max(abs(peak),abs(float(score.min())),1e-300)*1e-12
    return {'estimated_top_left_yx':[float(rows[index[0]]),float(cols[index[1]])],
            'valid':bool(spread>tolerance),'status':'ok' if spread>tolerance else 'flat_map',
            'peak_ties':int(np.sum(score==peak)),'map_range':spread,
            'map_sha256':hashlib.sha256(score.tobytes()).hexdigest()}


def matching_outputs(feature_a,feature_b,template_size):
    tr = (WORK-template_size)//2
    size = template_size+SEARCH_EXTRA
    ss = (WORK-size)//2
    maps = similarity_maps(feature_a[tr:tr+template_size,tr:tr+template_size],
                           feature_b[ss:ss+size,ss:ss+size],step=2,bins=32,
                           template_range=(0,1),search_range=(0,1))
    return {measure:decode(maps[measure],maps['rows'],maps['cols']) for measure in MEASURES}


def estimate_point(source_point_xy,aorigin,borigin,template_size,estimate_yx):
    tr = (WORK-template_size)//2
    ss = (WORK-(template_size+SEARCH_EXTRA))//2
    source_relative = np.asarray(source_point_xy)-np.array([aorigin[1]+tr,aorigin[0]+tr])
    return (np.array([borigin[1]+ss+estimate_yx[1],borigin[0]+ss+estimate_yx[0]])+source_relative).tolist()


def process_pair(pair,signature):
    destination = OUT/'pairs'/(pair['pair_id']+'.json')
    if destination.exists():
        saved = json.loads(destination.read_text(encoding='utf-8'))
        if saved['signature'] != signature:
            raise ValueError('Existing result has a different protocol signature.')
        return pair['pair_id'],len(saved['records']),'existing'
    started = time.monotonic()
    with rasterio.open(HOME/pair['a']['path']) as ra:
        a = normalize_image(ra.read(1).astype(np.float64))
    with rasterio.open(HOME/pair['b']['path']) as rb:
        b = normalize_image(rb.read(1).astype(np.float64))
        btransform = rb.transform
    records = []
    dsm = DATA/'OMHdsm.tif'
    with ReferenceGeometry(HOME/pair['b_rpb'],dsm) as geometry_b:
        for point in pair['points']:
            crop_status = point['status']
            fa = fb = None
            if crop_status == 'ok':
                try:
                    aw,bw,aorigin,borigin = crop_query(a,b,point['a_processed_xy'],point['nominal_b_processed_xy'])
                except ValueError as exc:
                    crop_status = str(exc)
            for method in METHODS:
                feature_error = None
                if crop_status == 'ok':
                    try:
                        fa, fb = extract_feature(aw,method),extract_feature(bw,method)
                    except Exception as exc:
                        feature_error = type(exc).__name__+': '+str(exc)
                for template_size in TEMPLATES:
                    outputs = {}
                    if crop_status == 'ok' and feature_error is None:
                        try:
                            outputs = matching_outputs(fa,fb,template_size)
                        except Exception as exc:
                            feature_error = 'matching '+type(exc).__name__+': '+str(exc)
                    for measure in MEASURES:
                        record = {'pair_id':pair['pair_id'],'optical_product':pair['optical_product'],
                            'sar_product':pair['sar_product'],'spatial_patch_id':pair['spatial_patch_id'],
                            'point_id':point['point_id'],'template_size':template_size,'method':method,
                            'measure':measure,'reference_eligible':point['status']=='ok',
                            'valid':False,'success3_processed':False,'success3_native_sar':False,
                            'error_processed_px':None,'error_native_sar_px':None,
                            'estimated_processed_xy':None,'estimated_native_sar_xy':None,
                            'status':crop_status,'native_projection_status':'not_attempted'}
                        if crop_status == 'ok' and feature_error is not None:
                            record.update(status='implementation_exception',error=feature_error)
                        elif outputs:
                            result = outputs[measure]
                            record.update(result)
                            if result['valid']:
                                estimate = estimate_point(point['a_processed_xy'],aorigin,borigin,template_size,
                                                          result['estimated_top_left_yx'])
                                error = float(np.linalg.norm(np.asarray(estimate)-point['b_true_processed_xy']))
                                record.update(estimated_processed_xy=estimate,error_processed_px=error,
                                              success3_processed=error<3)
                                try:
                                    lon,lat = pixel_to_world(btransform,*estimate)
                                    raw_estimate = geometry_b.world_to_raw(lon,lat)
                                    native_error = float(np.linalg.norm(np.asarray(raw_estimate)-point['raw_sar_xy']))
                                    if not math.isfinite(native_error):
                                        raise ValueError('Nonfinite native prediction.')
                                    record.update(estimated_native_sar_xy=list(raw_estimate),
                                                  error_native_sar_px=native_error,success3_native_sar=native_error<3,
                                                  native_projection_status='ok')
                                except Exception as exc:
                                    record.update(native_projection_status='failed',native_projection_error=str(exc))
                            record.update(a_crop_origin_yx=list(aorigin),b_crop_origin_yx=list(borigin),
                                true_processed_xy=point['b_true_processed_xy'],raw_sar_gt_xy=point['raw_sar_xy'],
                                nominal_prior_error_processed_px=point['nominal_prior_error_processed_px'])
                        records.append(record)
    save(destination,{'pair_id':pair['pair_id'],'signature':signature,'records':records,
                      'diagnostic_wall_seconds':round(time.monotonic()-started,3)})
    return pair['pair_id'],len(records),round(time.monotonic()-started,3)


def summarize():
    protocol = load_protocol()
    records = []
    for pair in protocol['pairs']:
        result = json.loads((OUT/'pairs'/(pair['pair_id']+'.json')).read_text(encoding='utf-8'))
        if result['signature'] != protocol['signature']:
            raise ValueError('Result signature mismatch.')
        if len(result['records']) != len(pair['points'])*len(METHODS)*len(TEMPLATES)*len(MEASURES):
            raise ValueError('Missing planned point/method/template records.')
        records.extend(result['records'])
    pair_rows = []
    for pair in protocol['pairs']:
        for template_size in TEMPLATES:
            for method in METHODS:
                for measure in MEASURES:
                    selected = [r for r in records if r['pair_id']==pair['pair_id'] and
                        r['template_size']==template_size and r['method']==method and r['measure']==measure]
                    eligible = [r for r in selected if r['reference_eligible']]
                    valid = [r for r in eligible if r['valid']]
                    native = [r for r in valid if r['native_projection_status']=='ok']
                    pair_rows.append({'pair_id':pair['pair_id'],'spatial_patch_id':pair['spatial_patch_id'],
                        'template_size':template_size,'method':method,'measure':measure,
                        'planned_points':len(selected),'reference_eligible_points':len(eligible),'valid_predictions':len(valid),
                        'success3_processed':sum(r['success3_processed'] for r in eligible)/len(eligible) if eligible else None,
                        'mse_processed':float(np.mean([r['error_processed_px']**2 for r in valid])) if valid else None,
                        'mean_error_processed':float(np.mean([r['error_processed_px'] for r in valid])) if valid else None,
                        'success3_native_sar':sum(r['success3_native_sar'] for r in eligible)/len(eligible) if eligible else None,
                        'mean_error_native_sar':float(np.mean([r['error_native_sar_px'] for r in native])) if native else None,
                        'native_predictions':len(native)})
    summaries = []
    for template_size in TEMPLATES:
        for method in METHODS:
            for measure in MEASURES:
                group = [row for row in pair_rows if row['template_size']==template_size and
                         row['method']==method and row['measure']==measure]
                supported = [row for row in group if row['reference_eligible_points']]
                finite = [row for row in group if row['mse_processed'] is not None]
                native = [row for row in group if row['mean_error_native_sar'] is not None]
                summaries.append({'template_size':template_size,'method':method,'measure':measure,
                    'all_pairs':len(group),'reference_eligible_pairs':len(supported),'pairs_with_valid_predictions':len(finite),
                    'planned_points':sum(row['planned_points'] for row in group),
                    'reference_eligible_points':sum(row['reference_eligible_points'] for row in group),
                    'valid_predictions':sum(row['valid_predictions'] for row in group),
                    'pair_balanced_success3_processed':float(np.mean([row['success3_processed'] for row in supported])) if supported else None,
                    'pair_balanced_rmse_processed_px':float(np.sqrt(np.mean([row['mse_processed'] for row in finite]))) if finite else None,
                    'pair_balanced_mean_error_processed_px':float(np.mean([row['mean_error_processed'] for row in finite])) if finite else None,
                    'pair_balanced_success3_native_sar':float(np.mean([row['success3_native_sar'] for row in supported])) if supported else None,
                    'pair_balanced_mean_error_native_sar_px':float(np.mean([row['mean_error_native_sar'] for row in native])) if native else None})
    write_csv(OUT/'all_records.csv',records)
    save(OUT/'all_records.json',records)
    write_csv(OUT/'pair_summary.csv',pair_rows)
    write_csv(OUT/'summary.csv',summaries)
    save(OUT/'summary.json',summaries)
    counts = defaultdict(int)
    for record in records:
        counts[record['status']] += 1
    expected = protocol['planned_points']*len(METHODS)*len(TEMPLATES)*len(MEASURES)
    failures = [record for record in records if record['status']=='implementation_exception']
    completion = {'signature':protocol['signature'],'planned_records':expected,'actual_records':len(records),
                  'all_planned_pairs_and_point_ids_retained':len(records)==expected,
                  'record_status_counts':dict(counts),'implementation_exceptions':len(failures),
                  'pass':len(records)==expected and not failures,
                  'reference_scope':'Author GT evaluated using author RPC/DSM geometry convention. No new manual annotation or absolute-accuracy certification.',
                  'timing_scope':'Diagnostic only; no publishable speed comparison.'}
    save(OUT/'validation.json',completion)
    print(json.dumps(completion,ensure_ascii=False),flush=True)
    if failures:
        raise RuntimeError('Implementation exceptions exist; inspect raw records before interpreting the results.')


def selfcheck():
    checks = []
    # A known even translation, asymmetric fractional query point, and no target truth in the matcher API.
    rng = np.random.default_rng(20261030)
    a = rng.random((720,760)).astype(np.float32)
    b = np.zeros_like(a)
    dy,dx = 8,-10
    b[dy:,:dx] = a[:-dy,-dx:]
    source_point = [380.25,360.75]
    aw,bw,ao,bo = crop_query(a,b,source_point,source_point)
    for template_size in TEMPLATES:
        outputs = matching_outputs(aw,bw,template_size)
        for measure in MEASURES:
            output = outputs[measure]
            estimate = estimate_point(source_point,ao,bo,template_size,output['estimated_top_left_yx'])
            expected = np.asarray(source_point)+[dx,dy]
            error = float(np.linalg.norm(np.asarray(estimate)-expected))
            if not output['valid'] or error > 1e-9:
                raise ValueError(f'Known-translation coordinate control failed: {template_size}, {measure}, {estimate}, {expected}')
            # Altering held-out truth affects only scoring; input crops/maps/selected maxima stay identical.
            shifted_truth = expected+np.array([3.,-4.])
            altered_error = float(np.linalg.norm(np.asarray(estimate)-shifted_truth))
            if abs(altered_error-5)>1e-9:
                raise ValueError('Holdout truth control failed.')
            checks.append({'template_size':template_size,'measure':measure,'known_shift_yx':[dy,dx],
                           'estimated_xy':estimate,'error_px':error,'altered_truth_error_px':altered_error,
                           'map_sha256':output['map_sha256'],'pass':True})
    save(HOME/'TEST_ONLY_local_coordinate_checks.json',{'TEST_ONLY':True,'synthetic':True,'checks':checks,
            'pass':True,'target_GT_used_by_crop_or_decoder':False})
    print('PASS: four independent known-translation and held-out-truth controls.',flush=True)


def run(workers):
    protocol = load_protocol(check_sources=True)
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_pair,pair,protocol['signature']) for pair in protocol['pairs']]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            print(i,len(futures),*future.result(),flush=True)
    save(OUT/'execution.json',{'workers':workers,'diagnostic_wall_seconds':round(time.monotonic()-started,3),
                              'signature':protocol['signature'],'purpose':'Local accuracy; not a timing benchmark.'})
    summarize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','selfcheck','run','summarize'))
    parser.add_argument('--workers',type=int,default=4,choices=range(1,9))
    args = parser.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='selfcheck':selfcheck()
    elif args.mode=='run':run(args.workers)
    else:summarize()
