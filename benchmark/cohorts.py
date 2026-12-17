"""Fixed pilot IDs and outcome-independent selection of the 20 validation pairs."""
import json
from pathlib import Path

# Historical 12-pair input choice, not a ranking by accuracy.
PILOT = ('3MOS_GF3_opt_plain_opt_10106', '3MOS_GF3_opt_plain_opt_10273',
         '3MOS_GF3_opt_rural_opt_10011', '3MOS_GF3_opt_rural_opt_10012',
         '3MOS_RCM_opt_plain_opt_1023', '3MOS_RCM_opt_plain_opt_1175',
         '3MOS_RCM_opt_rural_opt_1016', '3MOS_RCM_opt_rural_opt_1040',
         '3MOS_Radarsat_opt_hills_opt_1', '3MOS_Radarsat_opt_hills_opt_1015',
         '3MOS_Radarsat_opt_mountain_opt_100', '3MOS_Radarsat_opt_mountain_opt_1005')
REPEATS = (PILOT[0], PILOT[4])


def select(manifest):
    test, first = {}, {}
    with Path(manifest).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            if row['official_split'] != 'test':
                continue
            pid = row['pair_id']
            if pid in test:
                raise ValueError('Duplicate test ID: ' + pid)
            test[pid] = row
            if row['source_available']:
                key = (row['sensor'], row['scene'])
                if key not in first or row['optical_relpath'] < test[first[key]]['optical_relpath']:
                    first[key] = pid
    validation = tuple(first[k] for k in sorted(first))
    if (len(test) != 22625 or len(validation) != 20 or not set(PILOT) <= test.keys()
            or len(set(PILOT).intersection(validation)) != 6 or not set(REPEATS) <= set(validation)):
        raise ValueError('Unexpected 3MOS test split or pilot overlap')
    return test, validation
