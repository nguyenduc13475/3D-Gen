"""ReplicaCAD baked RGB-D evaluator: observed surfaces, not amodal instance GT."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from metrics import contact_metrics, load_mesh, _ray_scene
from prepare import ROOT, INPUTS, PROTOCOL, read, save, audit_room, valid_depth


def load_prediction(path):
    doc = read(path)
    if doc.get('coordinate_space') != 'gl_camera_metres':
        raise ValueError('Prediction must use metric GL camera coordinates')
    solids, structures, seen = [], [], set()
    for obj in doc['objects']:
        aid = obj['id']
        if aid in seen:
            raise ValueError(f'Duplicate object ID: {aid}')
        seen.add(aid)
        mat = np.asarray(obj['transform'], float)
        if mat.shape != (4,4) or not np.isfinite(mat).all() or not np.allclose(mat[3], [0,0,0,1]):
            raise ValueError(f'Invalid transform: {aid}')
        mesh = load_mesh(path.parent / obj['path'], mat)
        if obj['kind'] == 'solid':
            solids.append((aid, mesh))
        elif obj['kind'] == 'structure':
            structures.append((aid, mesh))
        else:
            raise ValueError(f'Invalid kind: {obj["kind"]}')
    return doc, solids, structures


def resized_K(doc, shape):
    h,w = shape
    ow,oh = doc['image_size_wh']
    sx,sy = w/ow,h/oh
    k = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]]) @ np.asarray(doc['K'], float)
    if k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0:
        raise ValueError('Invalid K')
    return k


def render(solids, structures, K, shape):
    import open3d as o3d
    h,w = shape
    labels = np.full(shape,-1,np.int32)
    depth = np.full(shape,np.inf,np.float32)
    if not solids and not structures:
        return labels,depth
    ray = _ray_scene(solids+structures)
    inv = np.linalg.inv(K)
    for start in range(0,h,64):
        end = min(h,start+64)
        y,x = np.mgrid[start:end,:w]
        d = (np.stack([x,y,np.ones_like(x)],-1) @ inv.T) * [1,-1,-1]
        rays = np.concatenate([np.zeros_like(d),d],-1).astype(np.float32)
        hit = ray.cast_rays(o3d.core.Tensor(rays))
        z = hit['t_hit'].numpy()
        ids = hit['geometry_ids'].numpy()
        ok = np.isfinite(z) & (z > 0)
        depth[start:end][ok] = z[ok]
        solid = ok & (ids < len(solids))
        labels[start:end][solid] = ids[solid].astype(np.int32)
    return labels,depth


def mean(x):
    return float(np.mean(x)) if len(x) else None


def pointcloud(depth,K,valid,seed):
    y,x = np.nonzero(valid)
    if len(x)>50000:
        sel = np.random.default_rng(seed).choice(len(x),50000,replace=False)
        x,y = x[sel],y[sel]
    uv = np.stack([x,y,np.ones_like(x)],-1)
    return (uv @ np.linalg.inv(K).T) * [1,-1,-1] * depth[y,x,None]


def scene_depth_metrics(z,d,K,gt_K):
    v = valid_depth(d)
    pred = valid_depth(z)
    both = v & pred
    # Every valid GT pixel is in the denominator; no selective coverage reward.
    err = np.ones(d.shape,np.float64)
    err[both] = np.minimum(np.abs(z[both]-d[both])/d[both],1)
    p = pointcloud(z,K,pred,42)
    q = pointcloud(d,gt_K,v,43)
    cd = None
    f = precision = recall = 0.
    if len(p) and len(q):
        a = cKDTree(q).query(p,workers=4)[0]
        b = cKDTree(p).query(q,workers=4)[0]
        cd = float(np.mean(a*a)+np.mean(b*b))
        precision = float(np.mean(a<=.05))
        recall = float(np.mean(b<=.05))
        f = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'gt_depth_error_capped':float(err[v].mean()),
            'gt_depth_coverage':float(both.sum()/v.sum()),
            'gt_front_spill':float(np.count_nonzero(both & (z<.95*d))/v.sum()),
            'gt_depth_inlier_5cm':float(np.count_nonzero(both & (np.abs(z-d)<=.05))/v.sum()),
            'visible_cd_m2':cd,'visible_fscore_5cm':f,
            'visible_precision_5cm':precision,'visible_recall_5cm':recall}


def mask_metrics(ids,active,labels,z,depth,masks):
    lookup = {aid:i for i,aid in enumerate(active)}
    ious, recalls, errs = [], [], []
    covered = total = spill = 0
    valid = valid_depth(depth)
    for aid in ids:
        target = masks[aid]
        seen = labels==lookup[aid] if aid in lookup else np.zeros_like(target)
        union = np.count_nonzero(target|seen)
        if union:
            ious.append(np.count_nonzero(target&seen)/union)
        if target.any():
            recalls.append(np.count_nonzero(target&seen)/target.sum())
        obs = target & valid
        both = obs & seen & valid_depth(z)
        n = int(obs.sum())
        if n:
            errs.append((np.minimum(np.abs(z[both]-depth[both])/depth[both],1).sum()+n-both.sum())/n)
        total += n
        covered += int(both.sum())
        spill += int(np.count_nonzero(seen & valid & ~target & (z<.95*depth)))
    # Fixed denominators across methods within a cohort (unlike old front-spill).
    return {'observed_mask_iou':mean(ious),'observed_mask_recall':mean(recalls),
            'object_gt_depth_error_capped':mean(errs),
            'object_gt_depth_coverage':covered/total if total else None,
            'object_front_spill_per_gt_pixel':spill/int(valid.sum()) if ids else None}


def collisions(meshes,walls):
    c = contact_metrics(meshes, compute_gap=False, details=True)
    s = contact_metrics(meshes,walls,compute_gap=False,details=True) if walls else c.copy()
    keys = ['sampled_collision_rate','mpd_m','cr_lower_bound','cr_upper_bound',
            'mpd_lower_bound_m','collision_coverage','signed_mesh_fraction','collision_valid_objects']
    result = {k:c[k] for k in keys}
    result.update({'structure_'+k:s[k] for k in keys})
    return result, c, s


def paired_sign(rows, details, ids):
    # Common retained cohort has identical ordering in all four methods. Also
    # intersect the *valid sign* object sets, not merely the scene sets.
    for prefix,index in [('',0),('structure_',1)]:
        known = np.ones(len(ids),bool)
        for v in details.values():
            known &= np.asarray(v[index]['known'],bool)
        for method,v in details.items():
            p = np.asarray(v[index]['penetration_m'],float)[known]
            rows[method][prefix+'paired_cr'] = mean(p>.005)
            rows[method][prefix+'paired_mpd_m'] = mean(p)
            rows[method][prefix+'paired_sign_coverage'] = float(known.mean()) if len(ids) else None
            rows[method][prefix+'paired_valid_objects'] = int(known.sum())


def evaluate_room(src, base, room):
    from benchmark import METHODS
    audit_room(src)
    meta = read(src/'gt.json')
    gt_K = np.asarray(meta['K'],float)
    d = np.load(src/'gt_depth.npy',allow_pickle=False)
    shape = d.shape
    stage = base/'runs'/'mast3r'/room
    assets = read(stage/'geometry.json')['assets']
    with np.load(stage/'auto-masks.npz',allow_pickle=False) as f:
        raw = f['masks'].astype(bool)
    if len(raw)!=len(assets):
        raise ValueError('Original asset/mask identity mismatch')
    masks = {a['id']: np.asarray(Image.fromarray(m).resize(shape[::-1],Image.Resampling.NEAREST),bool)
             for a,m in zip(assets,raw) if a['kind']!='plane'}
    ids = list(masks)
    if not ids:
        raise ValueError('No predicted solid objects in shared frontend')
    paths = {m:base/'runs'/m/room/'prediction.json' for m in METHODS}
    for m,path in paths.items():
        if not (path.parent/'stage-complete.json').is_file():
            raise FileNotFoundError(f'Missing completed stage {m}/{room}')
    initial = {m:read(p) for m,p in paths.items()}
    retained = {m:{x['id'] for x in v['objects'] if x['kind']=='solid'} for m,v in initial.items()}
    if retained['sam3d']!=set(ids) or retained['mast3r']!=set(ids):
        raise ValueError('SAM3D/MASt3R asset IDs differ from shared masks')
    if any(not v<=set(ids) for v in retained.values()):
        raise ValueError('Unexpected retained IDs')
    # Structural geometry must be shared; compare transforms, not just count.
    structs = {m:{x['id']:x['transform'] for x in v['objects'] if x['kind']=='structure'} for m,v in initial.items()}
    same_structures = all(set(v)==set(structs['sam3d']) and all(np.allclose(v[k],structs['sam3d'][k],atol=1e-5) for k in v) for v in structs.values())
    if not same_structures:
        raise ValueError('Structural transforms differ between methods')
    common = [a for a in ids if all(a in r for r in retained.values())]
    full_rows, common_rows, common_details = {},{},{}
    for m in METHODS:
        doc,solids,structures = load_prediction(paths[m])
        solid = dict(solids)
        walls = [mesh for _,mesh in structures]
        K = resized_K(doc,shape)
        active = [aid for aid in ids if aid in solid]
        full_meshes = [solid[a] for a in active]
        lab,z = render(full_meshes,walls,K,shape)
        row = {'pred_objects':len(active),'original_objects':len(ids),
               'retention':len(active)/len(ids),'rejected_objects':len(ids)-len(active),
               'runtime_seconds':float(doc['runtime_seconds'])}
        row.update(scene_depth_metrics(z,d,K,gt_K))
        row.update(mask_metrics(ids,active,lab,z,d,masks))
        c,det,det_s = collisions(full_meshes,walls)
        row.update(c)
        full_rows[m] = row
        # For common set, use exactly the same retained identities, and a fixed
        # mask/depth target. Do not score whole-scene depth on incomplete cohorts.
        if common:
            if common==active:
                lab2,z2 = lab,z
                c2,det2,det_s2 = c,det,det_s
            else:
                mm = [solid[a] for a in common]
                lab2,z2 = render(mm,walls,K,shape)
                c2,det2,det_s2 = collisions(mm,walls)
            rr = {'common_objects':len(common),'common_fraction':len(common)/len(ids)}
            rr.update(mask_metrics(common,common,lab2,z2,d,masks))
            rr.update(c2)
            common_details[m] = (det2,det_s2)
        else:
            rr = {'common_objects':0,'common_fraction':0.}
        common_rows[m] = rr
        print(f'{room}: evaluated {m}, retained {len(active)}/{len(ids)}',flush=True)
    if common:
        paired_sign(common_rows,common_details,common)
    return {'protocol':PROTOCOL,'room':room,'full':full_rows,'common':common_rows,
            'original_ids':ids,'common_ids':common,
            'excluded':{m:[a for a in ids if a not in retained[m]] for m in METHODS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=INPUTS)
    from benchmark import DEFAULT_ROOT, METHODS, room_list, hash_file, atomic, write_csv, run_child, child_env
    p.add_argument('--output',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--limit',type=int)
    p.add_argument('--room',action='append')
    a = p.parse_args()
    base,inputs = a.output.resolve(),a.inputs.resolve()
    rooms = room_list(inputs,a.room,a.limit)
    out = base/'metrics'
    out.mkdir(parents=True,exist_ok=True)
    rows,failures = [],[]
    def key(room):
        src = inputs/room
        files = [src/'rgb.png',src/'gt.json',src/'gt_depth.npy',
                 base/'runs'/'mast3r'/room/'auto-masks.npz',base/'runs'/'mast3r'/room/'geometry.json']
        for m in METHODS:
            folder = base/'runs'/m/room
            files.extend([folder/'prediction.json',folder/'stage-complete.json'])
        files.extend([Path(__file__),Path(__file__).with_name('metrics.py'),Path(__file__).with_name('prepare.py'),Path(__file__).with_name('metric_worker.py')])
        return {str(f):hash_file(f) for f in files}
    for room in rooms:
        dst = out/'rooms'/room/'metrics.json'
        try:
            k = key(room)
            if not dst.exists() or read(dst).get('key')!=k:
                dst.parent.mkdir(parents=True,exist_ok=True)
                payload=dst.with_name('result.tmp.json')
                payload.unlink(missing_ok=True)
                run_child([sys.executable,'-u',Path(__file__).with_name('metric_worker.py'),inputs/room,base,room,payload],dst.parent,child_env(42))
                atomic(dst,{'key':k,'row':read(payload)})
                payload.unlink()
            print(f'Evaluated {room}',flush=True)
        except Exception as e:
            failures.append({'room':room,'error':str(e)})
            print(f'FAILED metric {room}: {e}; see {dst.parent}/run.log',flush=True)
    # Keep complete cached rows after partial retries; never count an old stale row.
    for room in room_list(inputs):
        dst=out/'rooms'/room/'metrics.json'
        if dst.exists():
            try:
                cached=read(dst)
                if cached.get('key')==key(room):
                    rows.append(cached['row'])
            except FileNotFoundError:
                pass
    atomic(out/'per_scene.json',rows)
    atomic(out/'failures.json',failures)
    flat=[]
    for row in rows:
        for cohort in ('full','common'):
            for method,metrics in row[cohort].items():
                flat.append(dict(metrics,room=row['room'],cohort=cohort,method=method))
    write_csv(out/'per_scene.csv',flat)
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
