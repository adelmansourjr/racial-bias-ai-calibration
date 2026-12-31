"""Reconstruct the old discrepancy and the cost of simple score alignment."""
from shared import old_data, read, write, sha, OUT, PREV, require, PANEL
from run_large import collect
from stats import metric
import numpy as np
import json


def diagnose():
    items,y=old_data()
    rows,key=collect()
    require(key==read(PREV/'results/integrity.json')['predictions'],'Sealed archive drift')
    raw=np.array([[row['raw'][n][1] for n in PANEL] for row in rows])
    s=np.array([json.loads(row['report'])['score'] for row in rows])
    d=s[:,None]-raw
    shift=d.mean(axis=1)
    disagreement=(s[:,None]>.5)!=(raw>.5)
    a=s>.5
    gain=((a==y).astype(int)*5-((raw>.5)==y[:,None]).sum(axis=1))
    tools=np.array([r['tool'] for r in items])
    # This is a diagnostic on previously opened data. Estimate the shift without outcomes.
    offset=np.array([shift[tools!=t].mean() for t in tools])
    affected=disagreement.any(axis=1)
    return dict(n=len(rows), larger=int((shift>0).sum()), mean_shift=float(shift.mean()),
                median_shift=float(np.median(shift)), by_name_shift=dict(zip(PANEL,d.mean(axis=0).tolist())),
                total_differences=int(disagreement.sum()), affected=int(affected.sum()),
                gains=int(gain[gain>0].sum()), losses=int(-gain[gain<0].sum()),
                by_tool_net={t:int(gain[tools==t].sum()) for t in sorted(set(tools))},
                net_tp=int(gain[y].sum()),net_tn=int(gain[~y].sum()),
                false_positives_discordant=int((affected&a&~y).sum()),
                false_negatives_shared=int((~affected&~a&y).sum()),
                range_affected=[float(s[affected].min()),float(s[affected].max())],
                named=metric(y,raw>.5),protected=metric(y,a),
                pooled_correction=metric(y,s>.5+shift.mean()), held_tool_correction=metric(y,s>.5+offset),
                source=sha(PREV/'results/integrity.json'))


if __name__ == '__main__':
    obj=diagnose()
    write(OUT/'diagnosis.json',obj)
    print(obj)
