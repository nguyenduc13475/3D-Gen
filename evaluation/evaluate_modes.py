"""Explicit evaluation modes; legacy evaluator and its cache remain untouched."""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from benchmark import METHODS as INTERNAL, DEFAULT_ROOT, room_list, hash_file, atomic, write_csv, run_child, child_env
from prepare import INPUTS, read, audit_room, valid_depth
from evaluate import load_prediction, resized_K, render, mask_metrics, scene_depth_metrics, collisions, evaluate_room, mean
from summary import FULL, SHARED, COLL


def paths(base, midi, room, mode):
    p = {m: base/'runs'/m/room/'prediction.json' for m in INTERNAL}
    if mode == 'solids-only' and midi is not None:
        p['midi'] = midi/'runs'/'midi'/room/'prediction.json'
    return p


def evaluate_solids(src, base, pp, room):
    audit_room(src)
    gt = read(src/'gt.json')
    d = np.load(src/'gt_depth.npy', allow_pickle=False)
    stage = base/'runs'/'mast3r'/room
    assets = read(stage/'geometry.json')['assets']
    with np.load(stage/'auto-masks.npz', allow_pickle=False) as f:
        raw = f['masks'].astype(bool)
    if len(raw) != len(assets):
        raise ValueError('Asset/mask mismatch')
    masks = {a['id']: np.asarray(Image.fromarray(m).resize(d.shape[::-1], Image.Resampling.NEAREST), bool)
             for a,m in zip(assets,raw) if a['kind'] != 'plane'}
    ids = list(masks)
    if not ids: raise ValueError('No solid targets')
    manifests = {m:read(p) for m,p in pp.items()}
    retained = {m:{o['id'] for o in doc['objects'] if o['kind']=='solid'} for m,doc in manifests.items()}
    if any(not v <= set(ids) for v in retained.values()): raise ValueError('Unknown solid IDs')
    if any(retained[m]!=set(ids) for m in ('sam3d','mast3r')): raise ValueError('Internal baseline ID mismatch')
    common = [i for i in ids if all(i in v for v in retained.values())]
    target = np.logical_or.reduce(list(masks.values()))
    # Depth GT is restricted to the shared observed solid masks, not the room.
    # Predicted point cloud retains all solid hits, including false-positive spill.
    solid_gt = np.where(target,d,0)
    full, shared, details = {}, {}, {}
    for m,p in pp.items():
        doc, solids, _ = load_prediction(p)
        solid = dict(solids)
        K = resized_K(doc,d.shape)
        active = [i for i in ids if i in solid]
        meshes = [solid[i] for i in active]
        lab,z = render(meshes, [], K,d.shape)
        c,det,_ = collisions(meshes,[])
        row = dict(c)
        row = {k:v for k,v in row.items() if not k.startswith('structure_')}
        row.update(mask_metrics(ids,active,lab,z,d,masks))
        if valid_depth(solid_gt).any():
            row.update({'solid_'+k:v for k,v in scene_depth_metrics(z,solid_gt,K,np.asarray(gt['K'],float)).items()})
        row.update(pred_objects=len(active),original_objects=len(ids),retention=len(active)/len(ids),rejected_objects=len(ids)-len(active))
        if m!='midi': row['runtime_seconds']=float(doc['runtime_seconds'])
        else:
            native=read(p.parent/'native.json')
            row['midi_worker_seconds']=float(native['worker_seconds'])
        full[m]=row
        rr={'common_objects':len(common),'common_fraction':len(common)/len(ids)}
        if common:
            if active==common: lab2,z2,c2,det2=lab,z,c,det
            else:
                mm=[solid[i] for i in common]
                lab2,z2=render(mm,[],K,d.shape)
                c2,det2,_=collisions(mm,[])
            rr.update(mask_metrics(common,common,lab2,z2,d,masks))
            rr.update({k:v for k,v in c2.items() if not k.startswith('structure_')})
            details[m]=det2
        shared[m]=rr
        print(f'{room}: {m}: {len(active)}/{len(ids)} solids',flush=True)
    if common:
        known=np.logical_and.reduce([np.asarray(x['known'],bool) for x in details.values()])
        for m,x in details.items():
            p=np.asarray(x['penetration_m'],float)[known]
            shared[m].update(paired_cr=mean(p>.005),paired_mpd_m=mean(p),paired_sign_coverage=float(known.mean()),paired_valid_objects=int(known.sum()))
    return dict(protocol='replicacad-solids-only-v1',room=room,full=full,common=shared,original_ids=ids,common_ids=common,excluded={m:[i for i in ids if i not in v] for m,v in retained.items()})


def fingerprint(a,room):
    src=a.inputs/room
    pp=paths(a.output,a.midi_root,room,a.mode)
    files=[src/'rgb.png',src/'gt.json',src/'gt_depth.npy',a.output/'runs'/'mast3r'/room/'geometry.json',a.output/'runs'/'mast3r'/room/'auto-masks.npz']
    for m,p in pp.items():
        files.append(p)
        files.append(p.parent/('native.json' if m=='midi' else 'stage-complete.json'))
        for o in read(p)['objects']:
            files.append(p.parent/o['path'])
    files += [Path(__file__),*[Path(__file__).with_name(n) for n in ('evaluate.py','metrics.py','prepare.py','benchmark.py')]]
    return {str(p):hash_file(p) for p in sorted(set(files))}


def summary(rows, methods, dst, mode):
    dst.mkdir(parents=True,exist_ok=True)
    flat=[]; report={}; lines=[f'# {mode}',f'Complete scenes: {len(rows)}', 'All methods use the same scene subset per metric; common cohort additionally intersects retained IDs.']
    for cohort in ('full','common'):
        head=(dict(FULL) if cohort=='full' else {'common_objects':'Common objects','common_fraction':'Common fraction'})
        if mode=='solids-only' and cohort=='full':
            head={('solid_'+k if k.startswith(('gt_','visible_')) else k):('Solid-mask GT: '+v if k.startswith(('gt_','visible_')) else v) for k,v in head.items()}
            if 'midi' in methods: head.pop('runtime_seconds',None)
        fields={**head,**SHARED,**COLL}
        if mode=='with-structures': fields.update({'structure_'+k:'With structures: '+v for k,v in COLL.items()})
        if cohort=='common':
            pair={'paired_cr':'Paired-valid CR ↓','paired_mpd_m':'Paired-valid MPD (m) ↓','paired_sign_coverage':'Paired sign coverage ↑','paired_valid_objects':'Paired valid objects'}
            fields.update(pair)
            if mode=='with-structures': fields.update({'structure_'+k:'With structures: '+v for k,v in pair.items()})
        lines += ['',f'## {cohort}','','| Metric | N | '+' | '.join(methods)+' |','|---|---:|'+'---:|'*len(methods)]
        report[cohort]={}
        for k,label in fields.items():
            rr=[r for r in rows if all(isinstance(r[cohort][m].get(k),(float,int)) and math.isfinite(r[cohort][m][k]) for m in methods)]
            vals={m:np.array([r[cohort][m][k] for r in rr]) for m in methods}
            stats={m:{'mean':float(v.mean()) if len(v) else None,'std':float(v.std(ddof=1)) if len(v)>1 else None} for m,v in vals.items()}
            wins={}
            if label.endswith(('↑','↓')) and rr:
                for m in methods:
                    if m=='ours':continue
                    delta=(1 if label.endswith('↑') else -1)*(vals['ours']-vals[m]); ties=np.isclose(vals['ours'],vals[m],rtol=1e-7,atol=1e-9)
                    wins[m]={'wins':int(((delta>0)&~ties).sum()),'ties':int(ties.sum()),'losses':int(((delta<0)&~ties).sum())}
            report[cohort][k]={'label':label,'n':len(rr),'rooms':[r['room'] for r in rr],'methods':stats,'ours_vs':wins}
            cells={m:('NA' if s['mean'] is None else f"{s['mean']:.6g}"+(f" ± {s['std']:.5g}" if s['std'] is not None else '')) for m,s in stats.items()}
            flat.append(dict(cohort=cohort,metric=label,N=len(rr),**cells)); lines.append('| '+label+' | '+str(len(rr))+' | '+' | '.join(cells.values())+' |')
    lines += ['', 'Observed mask IoU is not GT instance IoU. Solid-only depth/CD use GT restricted to the union of shared solid masks; CD/F-score use all predicted solid hits. Object depth and spill keep the original mask_metrics denominators. No cross-method runtime comparison for MIDI: worker-only time is stored per scene, not comparable with cumulative internal time.']
    atomic(dst/'comparison.json',{'mode':mode,'methods':methods,'complete_rooms':[r['room'] for r in rows],'cohorts':report}); write_csv(dst/'comparison.csv',flat); (dst/'comparison.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['with-structures','solids-only'],required=True)
    p.add_argument('--output',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--inputs',type=Path,default=INPUTS)
    p.add_argument('--midi-root',type=Path)
    p.add_argument('--room',action='append');p.add_argument('--limit',type=int)
    p.add_argument('--worker-room');p.add_argument('--payload',type=Path)
    a=p.parse_args(); a.output=a.output.resolve();a.inputs=a.inputs.resolve()
    if a.midi_root: a.midi_root=a.midi_root.resolve()
    if a.mode=='with-structures' and a.midi_root: p.error('MIDI is solids-only')
    if a.worker_room:
        r=a.worker_room
        result=evaluate_room(a.inputs/r,a.output,r) if a.mode=='with-structures' else evaluate_solids(a.inputs/r,a.output,paths(a.output,a.midi_root,r,a.mode),r)
        atomic(a.payload,result);return 0
    methods=INTERNAL+(['midi'] if a.midi_root else [])
    suffix=a.mode+('-midi' if a.midi_root else '')
    out=a.output/('metrics-'+suffix);out.mkdir(parents=True,exist_ok=True)
    rows=[];fail=[]
    # Aggregate the requested frozen cohort only; partial trials cannot masquerade as full runs.
    selected=room_list(a.inputs,a.room,a.limit)
    for r in selected:
        dst=out/'rooms'/r/'metrics.json';dst.parent.mkdir(parents=True,exist_ok=True)
        try:
            k=fingerprint(a,r)
            if not dst.exists() or read(dst).get('key')!=k:
                payload=dst.with_name('result.tmp.json');payload.unlink(missing_ok=True)
                cmd=[sys.executable,'-u',Path(__file__), '--mode',a.mode,'--output',a.output,'--inputs',a.inputs,'--worker-room',r,'--payload',payload]
                if a.midi_root:cmd += ['--midi-root',a.midi_root]
                run_child(cmd,dst.parent,child_env(42));atomic(dst,{'key':k,'row':read(payload)});payload.unlink()
            rows.append(read(dst)['row']);print(f'Evaluated {r}',flush=True)
        except Exception as e:
            fail.append({'room':r,'error':str(e)});print(f'FAILED {r}: {e}; see {dst.parent}/run.log',flush=True)
    atomic(out/'per_scene.json',rows);atomic(out/'failures.json',fail)
    atomic(out/'selection.json',{'requested':selected,'complete':[r['room'] for r in rows],'methods':methods})
    write_csv(out/'per_scene.csv',[dict(v,room=r['room'],cohort=c,method=m) for r in rows for c in ('full','common') for m,v in r[c].items()])
    summary(rows,methods,a.output/('comparison-'+suffix),a.mode)
    print(f'Complete {len(rows)}/{len(selected)}; results: {out}',flush=True)
    return int(bool(fail) or not rows)

if __name__=='__main__': raise SystemExit(main())
