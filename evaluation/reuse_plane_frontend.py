"""Explicitly reuse completed pre-render checkpoints for the plane-only patch.

No source checkpoint is modified. Masks, fitted frame and all solid GLBs/poses
are unchanged. Rebuild structural rectangles/GLBs; rerun render, MASt3R and
assembly in the separate output. Only the exact known source versions may be
migrated, never silently re-sign arbitrary results.
"""
import argparse
import fcntl
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from benchmark import (ROOT, DEFAULT_ROOT, VERSION, Runner, archive_incomplete,
                       atomic, code_hash, copy_run, hash_file, manifest_from_stage,
                       room_list)
from prepare import INPUTS, read

sys.path.insert(0, str(ROOT))
from scene_web.geometry.geometry_math import camera_rays
from scene_web.observations import prepare_observations
from scene_web.reconstruction.structural_planes import trim_planes, polygon
from scene_web.reconstruction.asset_generation import generate_plane_mesh

OLD_HASH = "5c12d4aa43a14639e3f1aa74c2a3e2710b573705e659b332ab27084e96e583c7"
NEW_HASH = "1a8e9a83544765a9950e6d0d3dd66f3adb2462faa6563b88a26fabd652ddccf8"
STAGE_NAMES = ("depth", "shared", "sam3d")


def retrim(folder):
    rows = read(folder / "auto-objects.json")
    with np.load(folder / "auto-masks.npz", allow_pickle=False) as f:
        masks = f["masks"].astype(bool)
    if len(rows) != len(masks):
        raise ValueError("Cached asset/mask mismatch")
    _, points, valid, k = prepare_observations({"directory": str(folder)})
    frame = np.asarray(read(folder / "scene-frame.json")["camera_to_world"], float)[:3,:3].T
    if not np.allclose(frame.T @ frame, np.eye(3), atol=1e-5):
        raise ValueError("Invalid cached Manhattan frame")
    indices = [i for i,r in enumerate(rows) if r["kind"] == "plane"]
    planes = []
    for i in indices:
        r = rows[i]
        p = {key:r[key] for key in ("axis", "sign", "distance")}
        p.update(kind=r["semantic"], mask=masks[i], cloud=np.empty((0,3)))
        normal = frame[:,p["axis"]]*p["sign"]
        if not np.allclose(normal, r["normal"], atol=1e-5):
            raise ValueError("Cached normal/frame mismatch")
        planes.append(p)
    yy, xx = np.indices(valid.shape)
    rays = camera_rays(np.stack((xx,yy),-1),k) * [1,-1,-1]
    cloud = points[valid] * [1,-1,-1]
    dbg = SimpleNamespace(plane_audit=[])
    trim_planes(planes, rays @ frame, np.where(valid,points[...,2],0),cloud @ frame,dbg)
    if len(planes) != len(indices):
        raise ValueError("Retrimming changed plane identity; rerun the frontend")
    for i,p in zip(indices,planes):
        rows[i].update(limits=p["limits"].tolist(), cloud=polygon(p,frame).tolist(),
                       back_limit=p["back_limit"])
    atomic(folder / "auto-objects.json",rows)
    seg = read(folder / "segmentation.json")
    seg["structures"] = [r for r in seg.get("structures",[]) if r.get("status") not in {
        "unresolved_plane_crossing", "unresolved_plane_junction", "plane_junction_trimmed"}]+dbg.plane_audit
    seg["plane_retrim_cached"] = True
    atomic(folder / "segmentation.json",seg)
    debug = folder / "structural-debug.json"
    if debug.exists():
        doc=read(debug);doc["planes"]=[rows[i] for i in indices];doc["audit"]=seg["structures"]
        atomic(debug,doc)


def regenerate_planes(folder, parent):
    for file in ("auto-objects.json","segmentation.json","structural-debug.json"):
        if (parent/file).is_file():
            atomic(folder/file,read(parent/file))
    rows=read(folder/"auto-objects.json")
    manifest=read(folder/"generation.json")
    assets=read(folder/"request.json")["assets"]
    if [r["id"] for r in rows] != [r["id"] for r in manifest] or [r["id"] for r in rows] != [r["id"] for r in assets]:
        raise ValueError("Cached generation identities differ")
    with np.load(folder/"auto-masks.npz",allow_pickle=False) as f:
        masks=f["masks"]
    with Image.open(folder/"media.png") as im:
        rgb=np.asarray(im.convert("RGB"))
    for i,r in enumerate(rows):
        if r["kind"] != "plane":
            continue
        extra=generate_plane_mesh(r,masks[i],rgb,folder/(r["id"]+".glb"))
        manifest[i].update(r,**extra)
    atomic(folder/"generation.json",manifest)


def import_room(runner, old, room):
    old_parent = new_parent = None
    completed = 0
    for name in STAGE_NAMES:
        source = old/"runs"/name/room
        marker = source/"stage-complete.json"
        if not marker.is_file():
            break
        previous = read(marker)
        signature = runner.signature(name,room,old_parent)
        signature["code_hash"] = OLD_HASH
        if previous["signature"] != signature:
            raise RuntimeError(f"Old checkpoint signature mismatch: {source}")
        dest=runner.folder(name,room)
        target_signature=runner.signature(name,room,new_parent)
        if not runner.cached(dest,target_signature):
            archive_incomplete(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            copy_run(source,dest)
            spec=read(dest/"request.json")
            spec.update(root=str(ROOT),directory=str(dest),options=runner.options)
            atomic(dest/"request.json",spec)
            elapsed=previous["phase_seconds"].copy()
            if new_parent is not None:
                elapsed.update(read(new_parent/"stage-complete.json")["phase_seconds"])
            start=time.perf_counter()
            if name=="shared":
                retrim(dest)
                elapsed["auto_segment"]+=time.perf_counter()-start
            elif name=="sam3d":
                regenerate_planes(dest,new_parent)
                elapsed["generate"]+=time.perf_counter()-start
            total=sum(elapsed.values())
            provenance={"source":str(source),"source_marker_sha256":hash_file(marker),
                        "source_code_hash":OLD_HASH,"reused_stages":list(STAGE_NAMES[:completed+1]),
                        "runtime_note":"old measured phases plus cached plane rebuild; not a fresh end-to-end timing"}
            atomic(dest/"plane-fix-reuse.json",provenance)
            if name=="sam3d":
                doc=manifest_from_stage(dest,name,total)
                doc["runtime_scope"] = provenance["runtime_note"]
                atomic(dest/"prediction.json",doc)
            atomic(dest/"stage-complete.json",{"signature":target_signature,"phase_seconds":elapsed,
                   "runtime_seconds":total,"source_checkpoint":provenance})
            print(f"Reused {name}/{room}",flush=True)
        old_parent,new_parent=source,dest
        completed+=1
    return completed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,default=DEFAULT_ROOT)
    p.add_argument("--output",type=Path,default=DEFAULT_ROOT.with_name("results-plane-fix"))
    p.add_argument("--inputs",type=Path,default=INPUTS)
    p.add_argument("--room",action="append")
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    old=a.old.resolve(); a.output=a.output.resolve(); a.inputs=a.inputs.resolve()
    if old==a.output or old in a.output.parents or a.output in old.parents:
        p.error("Old and new result directories must be separate")
    old_identity=read(old/"benchmark-config.json")
    if old_identity.get("code_hash")!=OLD_HASH or code_hash()!=NEW_HASH:
        p.error("Source hash does not match the exact pre/post patch snapshot. Refuse unsafe reuse; run a fresh benchmark or inspect source differences.")
    if (old_identity.get("version")!=VERSION or old_identity.get("inputs")!=str(a.inputs)
            or old_identity.get("manifest_sha256")!=hash_file(a.inputs/"manifest.json")):
        p.error("Old input/protocol mismatch")
    a.output.mkdir(parents=True,exist_ok=True)
    with (old/"benchmark.lock").open("a") as old_lock, (a.output/"benchmark.lock").open("a") as new_lock:
        try:
            for lock in (old_lock,new_lock): fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("Stop the old/new benchmark before importing checkpoints")
        a.options=a.output/"reuse-options.json"
        atomic(a.options,old_identity["options"])
        runner=Runner(a)
        if runner.options!=old_identity["options"]:
            raise RuntimeError("Assembly options changed")
        counts={s:0 for s in STAGE_NAMES}
        for room in room_list(a.inputs,a.room,a.limit):
            n=import_room(runner,old,room)
            for s in STAGE_NAMES[:n]: counts[s]+=1
        atomic(a.output/"plane-fix-import.json",{"source":str(old),"imported":counts,
               "note":"Runtime includes reused old stage times; not an independently measured new pipeline runtime."})
        print(counts,flush=True)


if __name__=="__main__": main()
