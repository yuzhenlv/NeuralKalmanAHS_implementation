"""Re-rank existing validation logs without modifying checkpoints or old metrics."""
import argparse
import json
from pathlib import Path
from src.selection import quality_summary, selection_key
from src.data.manifest import sha256


def reassess(run, min_output_db=-12.):
    rows=[]; ids=None; previous=None; pairs=[]
    for file in sorted(run.glob('epoch-*/validation.jsonl')):
        records=[json.loads(line) for line in file.read_text().splitlines()]
        current={r['id']:r for r in records}
        if len(current)!=len(records):raise ValueError('duplicate scene IDs')
        if ids is not None and set(current)!=ids:raise ValueError('validation population changed')
        ids=set(current)
        metrics=dict(epoch=int(file.parent.name[6:]), failure_rate=sum(r['failed'] for r in records)/len(records),
                     **quality_summary(records,min_output_db), log_sha256=sha256(file))
        metrics['selection_key']=selection_key(metrics)
        rows.append(metrics)
        if previous:
            common=[k for k in current if not previous[k]['failed'] and not current[k]['failed']]
            pairs.append(dict(epochs=[rows[-2]['epoch'],rows[-1]['epoch']],common_successes=len(common),
                new_successes=sum(previous[k]['failed'] and not current[k]['failed'] for k in current),
                lost_successes=sum(not previous[k]['failed'] and current[k]['failed'] for k in current),
                common_nrmse=[sum(d[k]['normalized_audio_rmse'] for k in common)/len(common) if common else None
                              for d in (previous,current)]))
        previous=current
    eligible=[r for r in rows if r['selection_key'] is not None]
    best=min(eligible,key=lambda r:r['selection_key']) if eligible else None
    return dict(run=str(run.resolve()),policy='fixed_population_audio_v2',min_output_db=min_output_db,
                scope='retrospective engineering re-ranking, original artifacts unchanged',
                best_epoch=best['epoch'] if best else None,epochs=rows,paired_consecutive=pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); result=reassess(a.run)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
