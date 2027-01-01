"""ReplicaCAD baked-lighting RGB and native metric depth; no GT in inference."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'data/benchmark/replicacad/inputs'
DATA = ROOT / 'data/replica_cad_baked_lighting'
PROTOCOL = 'replicacad-baked-depth-v1'


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def select_scenes(data, count, seed):
    groups = {}
    for p in sorted((data / 'configs/scenes').glob('*.scene_instance.json')):
        name = p.name.removesuffix('.scene_instance.json')
        m = re.fullmatch(r'Baked_sc(\d+)_staging_\d+', name)
        # Exclude the manually inspected/tuned development layout.
        if m and name != 'Baked_sc1_staging_00':
            groups.setdefault(int(m.group(1)), []).append(name)
    rng = np.random.default_rng(seed)
    for v in groups.values():
        rng.shuffle(v)
    result = []
    while len(result) < count:
        old = len(result)
        for g in sorted(groups):
            if groups[g] and len(result) < count:
                result.append(groups[g].pop())
        if len(result) == old:
            raise RuntimeError(f'Only {len(result)} eligible layouts; expected {count}')
    return result


def valid_depth(d):
    return np.isfinite(d) & (d > 0)


def camera_ok(d):
    v = valid_depth(d)
    if v.mean() < .95:
        return False
    q = np.quantile(d[v], [.1, .5, .9])
    return q[0] >= .20 and q[1] >= .8 and q[2]-q[0] >= .8


def render(data, dst, name, seed, width, height, hfov):
    import habitat_sim as hs
    import magnum as mn
    from habitat_sim.utils.common import quat_from_angle_axis

    cfg = hs.SimulatorConfiguration()
    cfg.scene_dataset_config_file = str(data / 'replicaCAD_baked.scene_dataset_config.json')
    cfg.scene_id = name
    cfg.enable_physics = True
    cfg.gpu_device_id = 0
    sensors = []
    for uuid, typ in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
        cam = hs.CameraSensorSpec()
        cam.uuid = uuid
        cam.sensor_type = typ
        cam.channels = 1 if uuid == "depth" else 4
        cam.sensor_subtype = hs.SensorSubType.PINHOLE
        cam.resolution = [height, width]
        cam.position = mn.Vector3(0., 1.5, 0.)
        cam.hfov = mn.Deg(hfov)
        sensors.append(cam)
    agent_cfg = hs.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = sensors
    sim = hs.Simulator(hs.Configuration(cfg, [agent_cfg]))
    try:
        sim.seed(seed)
        sim.pathfinder.seed(seed)
        if not sim.pathfinder.is_loaded:
            raise RuntimeError(f'{name}: navmesh not loaded')
        rng = np.random.default_rng(seed)
        for attempt in range(64):
            state = hs.AgentState()
            state.position = sim.pathfinder.get_random_navigable_point()
            if not np.isfinite(np.asarray(state.position)).all():
                continue
            yaw = float(rng.uniform(0, 2*np.pi))
            state.rotation = quat_from_angle_axis(yaw, np.array([0., 1., 0.], np.float32))
            sim.get_agent(0).set_state(state)
            obs = sim.get_sensor_observations()
            depth = np.asarray(obs['depth'], dtype=np.float32).squeeze()
            rgb = np.asarray(obs['rgb'])[:, :, :3]
            if depth.shape != (height, width) or rgb.shape != (height, width, 3):
                raise RuntimeError('Unexpected sensor resolution')
            if camera_ok(depth):
                break
        else:
            raise RuntimeError(f'{name}: no valid camera among 64 deterministic candidates; do not substitute layout')
        # Habitat pinhole camera, axial z depth in metres, GL camera -Z forward.
        f = .5*width / np.tan(np.deg2rad(hfov)*.5)
        K = [[float(f), 0, (width-1)*.5], [0, float(f), (height-1)*.5], [0, 0, 1]]
        depth = np.where(valid_depth(depth), depth, 0).astype(np.float32)
        dst.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(dst / 'rgb.png')
        np.save(dst / 'gt_depth.npy', depth, allow_pickle=False)
        position = np.asarray(state.position, dtype=float)
        c, s = np.cos(yaw), np.sin(yaw)
        c2w = np.array([[c,0,s,position[0]], [0,1,0,position[1]+1.5], [-s,0,c,position[2]], [0,0,0,1]], float)
        save(dst / 'gt.json', {'protocol': PROTOCOL, 'scene_id': name, 'seed': seed,
             'camera_attempt': attempt, 'K': K, 'camera_to_world': c2w.tolist(),
             'image_size_wh': [width, height], 'depth_convention': 'axial_z_metres',
             'rgb_sha256': digest(dst/'rgb.png'), 'depth_sha256': digest(dst/'gt_depth.npy')})
    finally:
        sim.close()


def audit_room(dst):
    meta = read(dst/'gt.json')
    if meta['protocol'] != PROTOCOL or meta['depth_convention'] != 'axial_z_metres':
        raise ValueError(f'{dst}: wrong protocol')
    for file, key in [('rgb.png','rgb_sha256'), ('gt_depth.npy','depth_sha256')]:
        if digest(dst/file) != meta[key]:
            raise ValueError(f'{dst}: checksum mismatch: {file}')
    d = np.load(dst/'gt_depth.npy', allow_pickle=False)
    with Image.open(dst/'rgb.png') as im:
        if list(im.size) != meta['image_size_wh'] or d.shape != (im.height, im.width):
            raise ValueError('RGB/depth size mismatch')
    k = np.asarray(meta['K'], float)
    if k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0:
        raise ValueError('Invalid camera K')
    if not camera_ok(d):
        raise ValueError('Invalid depth or camera')
    return {'valid_depth_fraction': float(valid_depth(d).mean()), 'median_depth_m': float(np.median(d[valid_depth(d)]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--output', type=Path, default=INPUTS)
    p.add_argument('--count', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--hfov', type=float, default=85.)
    a = p.parse_args()
    data, out = a.data.resolve(), a.output.resolve()
    if not (data/'replicaCAD_baked.scene_dataset_config.json').is_file():
        p.error(f'Dataset not found: {data}')
    if a.count < 1 or min(a.width,a.height)<16 or not 0<a.hfov<180:
        p.error('Invalid camera/count')
    rooms = select_scenes(data, a.count, a.seed)
    doc = {'protocol': PROTOCOL, 'dataset': 'ReplicaCAD baked lighting', 'seed': a.seed,
           'rooms': rooms, 'width': a.width, 'height': a.height, 'hfov': a.hfov,
           'source': str(data), 'development_excluded': 'Baked_sc1_staging_00',
           'camera_rule': 'first of 64 seeded navmesh/yaw views with valid depth >=95%, p10>=0.2m, median>=0.8m, p90-p10>=0.8m',
           'config_sha256': digest(data/'replicaCAD_baked.scene_dataset_config.json'),
           'scene_sha256': {r: digest(data/'configs/scenes'/f'{r}.scene_instance.json') for r in rooms}}
    out.mkdir(parents=True, exist_ok=True)
    plan = out/'selection.json'
    if plan.exists() and read(plan) != doc:
        raise RuntimeError('Selection changed; choose new input directory')
    if not plan.exists():
        save(plan, doc)
    import habitat_sim as hs
    if not hs.built_with_bullet:
        raise RuntimeError('Use the existing replica-test Bullet build')
    for i, name in enumerate(rooms):
        dst = out/name
        if (dst/'gt.json').exists():
            audit_room(dst)
        else:
            render(data, dst, name, a.seed+i, a.width, a.height, a.hfov)
            audit_room(dst)
        print(f'Prepared {i+1}/{len(rooms)} {name}', flush=True)
    doc['samples'] = {r: digest(out/r/'gt.json') for r in rooms}
    save(out/'manifest.json', doc)


if __name__ == '__main__':
    main()
