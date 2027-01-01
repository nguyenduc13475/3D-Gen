"""Qualitative MuJoCo video of a selected prediction; no quantitative stability score."""

import argparse
import colorsys
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from evaluate import load_prediction
from prepare import save
from scipy.spatial.transform import Rotation


def vector(x):
    return " ".join(f"{float(v):.10g}" for v in x)


def up_rotation(up):
    up = np.asarray(up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("Provide a valid camera-space up direction")
    z = up / np.linalg.norm(up)
    x = np.eye(3)[np.argmin(abs(z))]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def collision_parts(mesh, method):
    if method == "hull":
        return [mesh.convex_hull]
    import coacd

    coacd.set_log_level("warn")
    result = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)
        ),
        seed=42,
    )
    if not result:
        raise ValueError(
            "CoACD returned no parts; inspect mesh or explicitly choose --collision hull"
        )
    return [trimesh.Trimesh(v, f, process=False).convex_hull for v, f in result]


def build(solids, structures, output, fixed, up, method, thickness):
    basis = up_rotation(up)
    root = ET.Element("mujoco", model="qualitative_scene")
    ET.SubElement(root, "compiler", angle="degree", autolimits="true")
    ET.SubElement(
        root, "option", timestep="0.002", gravity="0 0 -9.81", integrator="implicitfast"
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    all_vertices = []
    known = {str(aid) for aid, _ in solids}
    if not fixed <= known:
        raise ValueError(f"Unknown fixed solid IDs: {fixed - known}")
    if not solids:
        raise ValueError("No solid objects to simulate")
    for i, (aid, original) in enumerate(solids):
        mesh = original.copy()
        mesh.vertices = mesh.vertices @ basis.T
        all_vertices.append(mesh.vertices.copy())
        centre = mesh.bounds.mean(axis=0)
        mesh.vertices -= centre
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        body = ET.SubElement(world, "body", name=f"body_{i}", pos=vector(centre))
        if str(aid) not in fixed:
            ET.SubElement(body, "freejoint")
        rgba = (*colorsys.hsv_to_rgb((i * 0.61803398875) % 1, 0.5, 0.85), 1)
        for j, part in enumerate(collision_parts(mesh, method)):
            name = f"part_{i}_{j}"
            filename = name + ".stl"
            part.export(output / filename)
            ET.SubElement(asset, "mesh", name=name, file=filename)
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=name,
                density="500",
                friction="0.6 0.005 0.0001",
                rgba=vector(rgba),
            )
    # Reconstructed finite planes become thin static boxes, never infinite planes.
    # The boxes are centred on the original surface, not shifted to hide penetration.
    for i, (aid, original) in enumerate(structures):
        vertices = np.asarray(original.vertices) @ basis.T
        all_vertices.append(vertices)
        centre = vertices.mean(axis=0)
        _, _, vt = np.linalg.svd(vertices - centre, full_matrices=False)
        axes = vt.T
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        local = (vertices - centre) @ axes
        lo, hi = local.min(0), local.max(0)
        centre = centre + axes @ ((lo + hi) / 2)
        half = np.maximum((hi - lo) / 2, thickness / 2)
        q = Rotation.from_matrix(axes).as_quat()[[3, 0, 1, 2]]
        ET.SubElement(
            world,
            "geom",
            name=f"structure_{i}",
            type="box",
            pos=vector(centre),
            quat=vector(q),
            size=vector(half),
            rgba="0.72 0.74 0.77 1",
            friction="0.6 0.005 0.0001",
        )
    points = np.concatenate(all_vertices)
    lo, hi = points.min(0), points.max(0)
    ET.SubElement(
        world,
        "light",
        pos=vector((lo + hi) / 2 + [0, 0, max(2, hi[2] - lo[2])]),
        dir="0 0 -1",
    )
    xml = output / "scene.xml"
    ET.ElementTree(root).write(xml, encoding="unicode")
    return xml, (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)), 0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--fixed", nargs="*", default=[], help="Solid IDs to anchor (wall-mounted etc.)"
    )
    p.add_argument(
        "--up", type=float, nargs=3, help="Override predicted camera-space up"
    )
    p.add_argument("--collision", choices=["coacd", "hull"], default="coacd")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--plane-thickness", type=float, default=0.01)
    p.add_argument("--azimuth", type=float, default=135)
    p.add_argument("--elevation", type=float, default=-20)
    p.add_argument("--gl", choices=["egl", "osmesa", "glfw"], default="egl")
    a = p.parse_args()
    if a.seconds <= 0 or a.fps <= 0 or a.fps > 500 or a.plane_thickness <= 0:
        p.error("Invalid duration, FPS or plane thickness")
    os.environ["MUJOCO_GL"] = a.gl
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw

    doc, solids, structures = load_prediction(a.prediction.resolve())
    up = a.up if a.up is not None else doc.get("up")
    if up is None:
        p.error("No up vector in manifest; specify --up")
    if not structures:
        print("WARNING: no structural support supplied; no artificial floor is added.")
    a.output.mkdir(parents=True, exist_ok=False)
    xml, target, extent = build(
        solids, structures, a.output, set(a.fixed), up, a.collision, a.plane_thickness
    )
    save(
        a.output / "settings.json",
        {
            "prediction": str(a.prediction.resolve()),
            "fixed": a.fixed,
            "up": list(up),
            "collision": a.collision,
            "seconds": a.seconds,
            "fps": a.fps,
            "plane_thickness": a.plane_thickness,
            "timestep": 0.002,
            "density": 500,
            "friction": [0.6, 0.005, 0.0001],
            "azimuth": a.azimuth,
            "elevation": a.elevation,
            "solid_ids": [str(i) for i, _ in solids],
            "structure_ids": [str(i) for i, _ in structures],
            "visualization": "collision proxies only; no stability score",
        },
    )
    model = mujoco.MjModel.from_xml_path(str(xml.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance = extent * 1.6
    camera.azimuth = a.azimuth
    camera.elevation = a.elevation
    renderer = mujoco.Renderer(model, height=720, width=960)
    try:
        with imageio.get_writer(
            a.output / "simulation.mp4", fps=a.fps, codec="libx264"
        ) as writer:
            for frame in range(int(np.ceil(a.seconds * a.fps)) + 1):
                t = min(frame / a.fps, a.seconds)
                target_step = round(t / model.opt.timestep)
                # Fixed step count avoids a hang if the engine resets time.
                for _ in range(
                    max(0, target_step - round(data.time / model.opt.timestep))
                ):
                    mujoco.mj_step(model, data)
                    if (
                        not np.isfinite(data.qpos).all()
                        or not np.isfinite(data.qvel).all()
                    ):
                        raise RuntimeError("Simulation diverged")
                if (
                    abs(data.time - target_step * model.opt.timestep)
                    > model.opt.timestep / 2
                ):
                    raise RuntimeError("Simulation time reset or failed to advance")
                renderer.update_scene(data, camera=camera)
                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, 960, 32), fill="black")
                draw.text(
                    (10, 9),
                    f"t = {data.time:.2f} s | collision proxies | fixed solids: {len(a.fixed)}",
                    fill="white",
                )
                writer.append_data(np.asarray(im))
                if frame == 0:
                    im.save(a.output / "before.png")
            im.save(a.output / "after.png")
    finally:
        renderer.close()
    print(a.output / "simulation.mp4")


if __name__ == "__main__":
    main()
