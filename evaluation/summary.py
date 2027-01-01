"""Paired four-method comparison, full set and common retained set."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from benchmark import DEFAULT_ROOT,METHODS,LABELS,atomic
from prepare import INPUTS,PROTOCOL,read

FULL = {
 'gt_depth_error_capped':'GT capped AbsRel ↓',
 'gt_depth_coverage':'GT depth coverage ↑',
 'gt_depth_inlier_5cm':'GT depth inlier @5cm ↑',
 'gt_front_spill':'GT front spill ↓',
 'visible_cd_m2':'Visible-surface CD (m²) ↓',
 'visible_fscore_5cm':'Visible-surface F-score @5cm ↑',
 'visible_precision_5cm':'Visible-surface precision @5cm ↑',
 'visible_recall_5cm':'Visible-surface recall @5cm ↑',
 'pred_objects':'Retained objects', 'original_objects':'Original objects',
 'retention':'Retention ↑','rejected_objects':'Rejected objects ↓',
 'runtime_seconds':'Cumulative runtime (s) ↓',
}
SHARED = {
 'observed_mask_iou':'Observed mask IoU ↑',
 'observed_mask_recall':'Observed mask recall ↑',
 'object_gt_depth_error_capped':'Object GT capped AbsRel ↓',
 'object_gt_depth_coverage':'Object GT depth coverage ↑',
 'object_front_spill_per_gt_pixel':'Object front spill / GT pixels ↓',
}
COLL = {
 'sampled_collision_rate':'CR conditional ↓',
 'mpd_m':'MPD conditional (m) ↓',
 'cr_lower_bound':'CR lower bound ↓',
 'cr_upper_bound':'CR upper bound ↓',
 'mpd_lower_bound_m':'MPD lower bound (m) ↓',
 'collision_coverage':'Sign coverage ↑',
 'signed_mesh_fraction':'Watertight & wound fraction ↑',
}
PAIRED={'paired_cr':'Paired-valid CR ↓','paired_mpd_m':'Paired-valid MPD (m) ↓','paired_sign_coverage':'Paired sign coverage ↑','paired_valid_objects':'Paired sign-valid objects'}


def fields(cohort):
    head = FULL if cohort=='full' else {'common_objects':'Common retained objects','common_fraction':'Common retained fraction'}
    result = {**head,**SHARED,**COLL,**{'structure_'+k:'With structures: '+v for k,v in COLL.items()}}
    if cohort=='common':
        result.update(PAIRED)
        result.update({'structure_'+k:'With structures: '+v for k,v in PAIRED.items()})
    return result


def valid(x):
    return isinstance(x,(int,float)) and math.isfinite(x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=INPUTS)
    p.add_argument('--output',type=Path,default=DEFAULT_ROOT)
    a=p.parse_args()
    expected=read(a.inputs/'manifest.json')['rooms']
    rows=read(a.output/'metrics/per_scene.json')
    by={r['room']:r for r in rows}
    if len(by)!=len(rows) or not set(by)<=set(expected) or any(r['protocol']!=PROTOCOL for r in rows):
        raise ValueError('Inconsistent room/protocol records')
    dst=a.output/'comparison';dst.mkdir(parents=True,exist_ok=True)
    coverage={m:sum((a.output/'runs'/m/r/'stage-complete.json').is_file() for r in expected) for m in METHODS}
    lines=['# ReplicaCAD baked RGB-D — internal comparison','',f'Complete evaluated quadruplets: {len(rows)}/{len(expected)}.',
           'Inference completion: '+', '.join(f'{m} {n}/{len(expected)}' for m,n in coverage.items()),
           '', 'No GT alignment, no GT input at inference. Depth is Habitat GT; instance masks are shared predictions, not GT. Visible-surface metrics do not evaluate amodal reconstruction.', '']
    result={'protocol':PROTOCOL,'requested':len(expected),'complete_rooms':list(by),'missing_rooms':[r for r in expected if r not in by], 'inference_completed':coverage,'cohorts':{}}
    flat=[]
    for cohort in ('full','common'):
        lines.extend([f'## {"Full outputs" if cohort=="full" else "Common retained IDs across all four methods"}','','| Metric | N | '+' | '.join(LABELS[m] for m in METHODS)+' |','|---|---:|'+'---:|'*len(METHODS)])
        details={}
        for k,label in fields(cohort).items():
            rr=[r for r in rows if all(valid(r[cohort][m].get(k)) for m in METHODS)]
            vals={m:np.array([r[cohort][m][k] for r in rr],float) for m in METHODS}
            stats={m:{'mean':float(v.mean()) if len(v) else None,'std':float(v.std(ddof=1)) if len(v)>1 else None} for m,v in vals.items()}
            wins={}
            if label.endswith(('↑','↓')) and rr:
                direction=1 if label.endswith('↑') else -1
                for m in METHODS:
                    if m=='ours':continue
                    delta=direction*(vals['ours']-vals[m])
                    ties=np.isclose(vals['ours'],vals[m],rtol=1e-7,atol=1e-9)
                    wins[m]={'wins':int(np.count_nonzero((delta>0)&~ties)),'ties':int(ties.sum()),'losses':int(np.count_nonzero((delta<0)&~ties)),'mean_signed_improvement':float(delta.mean())}
            details[k]={'label':label,'n':len(rr),'rooms':[r['room'] for r in rr],'methods':stats,'ours_vs':wins}
            line={'cohort':cohort,'metric':label,'N':len(rr)}
            for m,st in stats.items():
                line[m]='NA' if st['mean'] is None else f"{st['mean']:.5g}"+(f" ± {st['std']:.4g}" if st['std'] is not None else '')
            flat.append(line)
            lines.append('| '+label+' | '+str(len(rr))+' | '+' | '.join(line[m] for m in METHODS)+' |')
        lines.append('')
        result['cohorts'][cohort]=details
    lines += ['Full outputs penalize missing masks/depth; collision counts only existing solids. Common cohort intersects IDs retained by all four methods; whole-scene GT depth/CD is not scored on that truncated cohort. Paired-valid CR/MPD additionally intersect known-sign object IDs across all methods. Bounds concern sampled sign uncertainty, not exact mesh intersection. No stability claim.', '', 'Missing/failed layouts are not replaced. Mean ± sample SD uses the same rooms for all methods within each metric; NA means undefined/unavailable. Layouts share apartment architecture and are not independent buildings. MASt3R runtime includes both matching passes although its baseline pose is pass one.']
    atomic(dst/'comparison.json',result)
    with (dst/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['cohort','metric','N',*METHODS]);w.writeheader();w.writerows(flat)
    (dst/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return int(not rows)

if __name__=='__main__':
    raise SystemExit(main())
