"""Descriptive prior-only and uniform-grid references for the frozen OS-Eval queries."""
from pathlib import Path
import json
import math
from collections import defaultdict
import numpy as np
from run_local_point_benchmark import OUT,HOME,DATA,load_protocol,estimate_point,save,write_csv
from reference_geometry import ReferenceGeometry,pixel_to_world
from affine import Affine


def main():
    protocol=load_protocol()
    point_rows=[]
    for pair in protocol['pairs']:
        transform=Affine(*pair['b']['transform'])
        with ReferenceGeometry(HOME/pair['b_rpb'],DATA/'OMHdsm.tif') as geometry:
            for point in pair['points']:
                if point['status']!='ok':continue
                source=point['a_processed_xy'];prior=point['nominal_b_processed_xy']
                ao=[int(math.floor(source[1]+.5))-256,int(math.floor(source[0]+.5))-256]
                bo=[int(math.floor(prior[1]+.5))-266,int(math.floor(prior[0]+.5))-266]
                centre=estimate_point(source,ao,bo,48,[160,160])
                centre128=estimate_point(source,ao,bo,128,[160,160])
                if centre!=centre128:raise ValueError('Template-dependent centre baseline.')
                truth=point['b_true_processed_xy']
                for name,estimate in [('nominal_geographic_prior',prior),('search_centre_predictor',centre)]:
                    error=float(np.linalg.norm(np.asarray(estimate)-truth))
                    world=pixel_to_world(transform,*estimate)
                    raw=geometry.world_to_raw(*world)
                    native=float(np.linalg.norm(np.asarray(raw)-point['raw_sar_xy']))
                    point_rows.append({'pair_id':pair['pair_id'],'point_id':point['point_id'],'baseline':name,
                        'error_processed_px':error,'success3_processed':error<3,'error_native_sar_px':native})
    summaries=[]
    for name in ('nominal_geographic_prior','search_centre_predictor'):
        groups=defaultdict(list)
        for row in point_rows:
            if row['baseline']==name:groups[row['pair_id']].append(row)
        pair_mse=[float(np.mean([row['error_processed_px']**2 for row in rows])) for rows in groups.values()]
        summaries.append({'baseline':name,'reference_eligible_pairs':len(groups),
            'reference_eligible_points':sum(map(len,groups.values())),
            'pair_balanced_success3_processed':float(np.mean([np.mean([row['success3_processed'] for row in rows]) for rows in groups.values()])),
            'pair_balanced_rmse_processed_px':float(np.sqrt(np.mean(pair_mse))),
            'pair_balanced_mean_error_native_sar_px':float(np.mean([np.mean([row['error_native_sar_px'] for row in rows]) for rows in groups.values()]))})
    centre=next(row for row in summaries if row['baseline']=='search_centre_predictor')
    grid=np.arange(-160,161,2,dtype=np.float64)
    variance_sum=float(2*np.mean(grid**2))
    if variance_sum!=17280.:raise ValueError('Uniform grid variance control.')
    summaries.append({'baseline':'uniform_random_grid_analytic_RMS','reference_eligible_pairs':centre['reference_eligible_pairs'],
        'reference_eligible_points':centre['reference_eligible_points'],
        'pair_balanced_rmse_processed_px':float(math.sqrt(centre['pair_balanced_rmse_processed_px']**2+variance_sum)),
        'additional_grid_squared_error_px2':variance_sum,
        'scope':'Analytic RMS distance of a uniformly random grid prediction; not a measured algorithm or expected RMSE from simulation.'})
    write_csv(OUT/'baseline_point_records.csv',point_rows)
    write_csv(OUT/'baseline_summary.csv',summaries)
    save(OUT/'baseline_summary.json',summaries)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
