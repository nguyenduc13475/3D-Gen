"""Guarded, idempotent patches matching the successful qualitative runs."""
import argparse
from pathlib import Path


def replace(s, old, new):
    if new in s:
        return s
    if s.count(old) != 1:
        raise ValueError(f'Unexpected upstream source: {old[:100]}')
    return s.replace(old, new)


def write(p, s):
    compile(s, str(p), 'exec')
    p.write_text(s)
    print('Patched', p)


def midi(repo):
    p = repo/'midi/models/attention_processor.py'
    s = p.read_text()
    if 'Memory-efficient joint attention' not in s:
        start = s.index('        elif num_instances is not None and num_instances_per_batch is None:')
        end = s.index('        elif num_instances is not None and num_instances_per_batch is not None:', start)
        old = s[start:end]
        assert '.repeat_interleave(num_instances, dim=0)' in old
        new = '''        elif num_instances is not None and num_instances_per_batch is None:
            # Memory-efficient joint attention, without duplicating K/V.
            query = rearrange(query, "(b ni) h nt c -> b h (ni nt) c", ni=num_instances)
            key = rearrange(key, "(b ni) h nt c -> b h (ni nt) c", ni=num_instances)
            value = rearrange(value, "(b ni) h nt c -> b h (ni nt) c", ni=num_instances)
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False,
            )
            hidden_states = rearrange(hidden_states, "b h (ni nt) c -> (b ni) h nt c", ni=num_instances)
'''
        s = s[:start]+new+s[end:]
    write(p,s)
    p = repo/'midi/pipelines/pipeline_midi.py'
    s = p.read_text()
    old = '            output, grid_sizes, bbox_sizes, bbox_mins, bbox_maxs = self.decode_latents('
    new = '            self.vae.use_slicing = True\n            self.vae.slicing_length = 1\n            torch.cuda.empty_cache()\n\n'+old
    write(p,s if "self.vae.slicing_length = 1" in s else replace(s,old,new))
    p = repo/'scripts/inference_midi.py'
    s = p.read_text()
    if 'scene.metadata["failed_indices"]' not in s:
        start = s.index('    # marching cubes\n'); end = s.index('    return scene',start)
        assert 'trimeshes.append(mesh)' in s[start:end]
        s = s[:start]+'''    # marching cubes
    scene = trimesh.Scene()
    failed_indices = []
    for i, (logits_, grid_size, bbox_size, bbox_min, bbox_max) in enumerate(zip(*outputs)):
        grid_logits = logits_.view(grid_size)
        grid_logits = smooth_gpu(grid_logits, method="gaussian", sigma=1)
        torch.cuda.empty_cache()
        volume = grid_logits.float().cpu().numpy()
        if not np.isfinite(volume).all():
            failed_indices.append(i)
            continue
        vmin, vmax = float(volume.min()), float(volume.max())
        if not (vmin < 0 < vmax):
            print(f"MIDI object {i}: no zero crossing [{vmin}, {vmax}]", flush=True)
            failed_indices.append(i)
            continue
        try:
            vertices, faces, normals, _ = measure.marching_cubes(volume, 0, method="lewiner")
        except (ValueError, RuntimeError) as exc:
            print(f"MIDI object {i}: mesh extraction failed: {exc}", flush=True)
            failed_indices.append(i)
            continue
        vertices = vertices / grid_size * bbox_size + bbox_min
        mesh = trimesh.Trimesh(vertices.astype(np.float32), np.ascontiguousarray(faces))
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            failed_indices.append(i)
            continue
        name = f"instance-{i:03d}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.metadata["failed_indices"] = failed_indices
    print(f"MIDI mesh extraction: {len(scene.geometry)}/{num_instances} succeeded; failed indices: {failed_indices}", flush=True)
'''+s[end:]
    write(p,s)


def rest3d(repo, sam3, checkpoint):
    p=repo/'scripts/infer_scenetree.py'; s=p.read_text()
    s=replace(s,'prompt_safe_syn = synonym.replace("/", "_").replace(" ", "_")','prompt_safe_syn = synonym.replace("/", "_")')
    s=replace(s,'abs_img_path, synonym,','image_path=abs_img_path, text_prompt=synonym,')
    # Local SAM3 checkpoint; the runtime path is passed explicitly.
    import re
    line = f'model = build_sam3_image_model(checkpoint_path={str(checkpoint)!r}, load_from_HF=False)'
    pattern = r'model = build_sam3_image_model\([^\n]*\)'
    if len(re.findall(pattern,s)) != 1: raise ValueError('Unexpected SAM3 model initialization')
    s=re.sub(pattern,lambda _:line,s)
    write(p,s)
    p=sam3/'sam3/agent/agent_core.py';s=p.read_text()
    old='''                checking_generated_text = send_generate_request(
                    iterative_checking_messages
                )'''
    new='''                for _verdict_attempt in range(3):
                    checking_generated_text = send_generate_request(
                        iterative_checking_messages
                    )
                    _verdict = ((checking_generated_text or "").split("<verdict>")[-1].split("</verdict>")[0].strip())
                    if ("Accept" in _verdict) != ("Reject" in _verdict):
                        break
                    print("Invalid verdict, retrying...", flush=True)
                else:
                    raise ValueError("No valid verdict after 3 attempts")'''
    write(p,replace(s,old,new))
    # Gemini SDK guard at the actual request boundary (also used for SAM3 agent).
    p=repo/'rest3d/utils/vlm.py';s=p.read_text()
    if 'REST3D_MAX_API_ATTEMPTS' not in s:
        import ast
        tree=ast.parse(s)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='generate_content']
        if not calls: raise ValueError('No Gemini request boundary found')
        # Wrap the callable, preserving the surrounding expression and retry policy.
        lines=s.splitlines(keepends=True); offsets=[0]
        for l in lines: offsets.append(offsets[-1]+len(l))
        for n in sorted(calls,key=lambda n:(n.lineno,n.col_offset),reverse=True):
            f=n.func
            start=offsets[f.lineno-1]+len(lines[f.lineno-1].encode()[:f.col_offset].decode())
            end=offsets[f.end_lineno-1]+len(lines[f.end_lineno-1].encode()[:f.end_col_offset].decode())
            s=s[:start]+'_dacn_guard('+s[start:end]+')'+s[end:]
        s+='''\n\n_REST3D_API_COUNT = 0

def _dacn_guard(fn):
    def call(*args, **kwargs):
        global _REST3D_API_COUNT
        import os
        cap = int(os.environ.get("REST3D_MAX_API_ATTEMPTS", "120"))
        if _REST3D_API_COUNT >= cap:
            raise RuntimeError("REST3D Gemini request cap reached")
        _REST3D_API_COUNT += 1
        print(f"Gemini attempt: {_REST3D_API_COUNT}", flush=True)
        return fn(*args, **kwargs)
    return call
'''
    # Runtime model selection preserves the upstream parameter plumbing.
    if 'REST3D_GEMINI_MODEL' not in s:
        s=re.sub(r'([\"\'])gemini-[\w.\-]+\1',r'__import__("os").environ.get("REST3D_GEMINI_MODEL", "gemini-3.6-flash")',s)
    write(p,s)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('method',choices=['midi','rest3d']);p.add_argument('--repo',type=Path,required=True);p.add_argument('--sam3',type=Path);p.add_argument('--checkpoint',type=Path);a=p.parse_args()
    if a.method=='midi': midi(a.repo)
    else:
        if a.sam3 is None or a.checkpoint is None: p.error('REST3D requires --sam3 and --checkpoint')
        rest3d(a.repo,a.sam3,a.checkpoint.resolve())
