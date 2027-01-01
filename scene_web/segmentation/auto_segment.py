"""Segment objects with RAM++ and SAM3, fit room planes, and export scene inputs."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

from scene_web.common.constants import (
    DEFAULT_CONTACT_DEPTH_RATIO,
    DEFAULT_CONTACT_EVIDENCE_THRESHOLD,
    DEFAULT_CONTACT_PIXEL_RATIO,
    DEFAULT_MASK_MAX_TRIM,
    DEFAULT_RESIDUAL_DENSITY_THRESHOLD,
    DEFAULT_RESIDUAL_MAX_QUERIES,
    DEFAULT_RESIDUAL_SIGMA,
    MAX_RESIDUAL_MASKS,
    MIN_MASK_PIXELS,
    RAM_CROP_FRACTION,
    RAM_CROP_GAIN_THRESHOLD,
    RAM_PATCH_DIVISOR,
    SURFACE_NAMES,
)
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.observations import prepare_observations
from scene_web.reconstruction.structural_planes import extract, polygon
from scene_web.segmentation.contact_evidence import collect_evidence
from scene_web.segmentation.ram_client import RamSession
from scene_web.segmentation.segmentation_debug import SegmentationDebug
from scene_web.segmentation.simple_masks import (
    claim,
    greedy_crop,
    largest_first,
    residual_peak,
    suppress_priority,
)

MIN_SAM_SCORE = 0.65
MAX_MASK_AREA_FRACTION = 0.95
MAX_RAM_CROP_ROUNDS = 5
SCENE_CONCEPT_BLACKLIST = {
    # Scene-level concepts
    "room",
    "interior",
    "scene",
    "indoor",
    "home",
    "home interior",
    "interior design",
    "living space",
    "architecture",
    "apartment",
    "house",
    "building",
    "residence",

    # Room types
    "living room",
    "bedroom",
    "bathroom",
    "dining room",
    "childs room",
    "guest room",
    "family room",
    "laundry room",
    "dressing room",
    "computer room",
    "meeting room",
    "hotel room",
    "home office",
    "kitchen",
    "hall",
    "hallway",
    "corridor",
    "entrance hall",
    "basement",
    "classroom",
    "dormitory",
    "garage",
    "loft",

    # Structural surface variants
    "hardwood floor",
    "wood floor",
    "kitchen floor",
    "glass floor",
    "tile flooring",
    "dance floor",
    "wood wall",
    "glass wall",
    "tile wall",
    "wallpaper",

    # Material / appearance concepts
    "hardwood",
    "wood",
    "concrete",
    "cement",
    "brickwork",
    "texture",
    "lighting",
}


def segment(spec, emit):
    """Entry point for the segmentation worker."""
    started = perf_counter()
    folder = Path(spec["directory"])
    opts = spec["options"]
    image, points, valid, k = prepare_observations(spec)
    with np.load(folder / "geometry.npz", allow_pickle=False) as data:
        normals = data["normal"]
    if normals.shape != points.shape:
        raise ValueError("MoGe normals must match the pointmap")
    debug = SegmentationDebug(folder, image)
    shape = (image.height, image.width)
    trim = opts.get("mask_max_trim", DEFAULT_MASK_MAX_TRIM)
    sigma = max(
        0.5, opts.get("residual_sigma", DEFAULT_RESIDUAL_SIGMA) * min(shape) / 384
    )
    threshold = opts.get(
        "residual_density_threshold", DEFAULT_RESIDUAL_DENSITY_THRESHOLD
    )
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )

    # RAM is needed only for text prompting and crop feedback.
    with RamSession(spec) as ram:
        tags, report = ram.query((0, 0, image.width, image.height), emit)
        sam = SamSession(spec, image)
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            sam.encode(image)
            selected, occupied, semantic, ram_stats = text_segmentation(
                sam, ram, tags, report, debug, trim, sigma, threshold, emit
            )

    # Plane fitting is CPU geometry, not SAM inference.
    rows, masks, structure, reserved, frame = fit_structures(
        semantic, occupied, points, normals, valid, k, debug
    )
    del semantic, normals
    emit(
        f"SAM3 surfaces: {len(SURFACE_NAMES)} prompts → {len(rows)} MoGe-fitted planes"
    )
    with torch.inference_mode():
        occupied |= torch.as_tensor(reserved, device=sam.device)
        with torch.autocast("cuda", dtype=dtype):
            residual_stats, search_maps = residual_segmentation(
                sam, selected, occupied, valid, debug, opts, trim, sigma, threshold, emit
            )
        del sam
        selected = [dict(c, mask=c["mask"].cpu().numpy()) for c in selected]

    export_scene(
        folder,
        image,
        points,
        valid,
        k,
        opts,
        debug,
        selected,
        rows,
        masks,
        structure,
        reserved,
        frame,
        ram_stats,
        residual_stats,
        search_maps,
        started,
    )


class SamSession:
    """One SAM3 model and one image encoding, reused across prompts."""

    def __init__(self, spec, image):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.shape = (image.height, image.width)
        self.device = "cuda"
        self.model = build_sam3_image_model(
            checkpoint_path=str(Path(spec["root"]) / "checkpoints/sam3/sam3.pt"),
            load_from_HF=False,
            device="cuda",
            eval_mode=True,
            enable_inst_interactivity=True,
            compile=False,
        )
        self.processor = Sam3Processor(
            self.model, device="cuda", confidence_threshold=MIN_SAM_SCORE
        )

    def encode(self, image):
        self.state = self.processor.set_image(image)

    def _masks(self, raw):
        return torch.as_tensor(raw, device="cuda").reshape(-1, *self.shape) > 0

    def text(self, name):
        self.processor.reset_all_prompts(self.state)
        result = self.processor.set_text_prompt(prompt=name, state=self.state)
        return self._masks(result["masks"]), torch.as_tensor(
            result["scores"], device="cuda"
        ).float().reshape(-1)

    def point(self, point):
        raw, scores, _ = self.model.predict_inst(
            self.state,
            point_coords=np.asarray([point], np.float32),
            point_labels=np.ones(1, np.int32),
            box=None,
            mask_input=None,
            multimask_output=True,
        )
        return self._masks(raw), torch.as_tensor(scores, device="cuda").float().reshape(
            -1
        )

    def reset(self):
        self.processor.reset_all_prompts(self.state)


def candidate_data(masks, scores, thumb_size):
    """Transfer only candidate statistics and small thumbnails to CPU."""
    tw, th = thumb_size
    if len(masks) != len(scores):
        raise ValueError("SAM3 returned different numbers of masks and scores")
    if not len(masks):
        return []
    areas = torch.count_nonzero(masks, dim=(1, 2)).tolist()
    thumbs = (
        interpolate(masks[:, None].float(), size=(th, tw), mode="nearest-exact")[:, 0]
        .bool()
        .cpu()
        .numpy()
    )
    return zip(masks, thumbs, scores.tolist(), areas)


def sweep_tags(sam, tags, queried, concepts, candidates, debug, emit):
    """Segment only previously unseen, non-structural RAM tags."""
    fresh = []
    for name in tags:
        key = name.strip().lower()
        if (
            key
            and key not in SURFACE_NAMES
            and key not in SCENE_CONCEPT_BLACKLIST
            and key not in queried
        ):
            queried.add(key)
            fresh.append(name)
    start = len(concepts)
    concepts.extend(fresh)
    for index, name in enumerate(fresh, start + 1):
        masks, scores = sam.text(name)
        source = "concept_" + name
        for mask, thumb, score, area in candidate_data(masks, scores, debug.thumb_size):
            scene_wide = area >= int(MAX_MASK_AREA_FRACTION * mask.numel())
            ok = (
                np.isfinite(score)
                and score >= MIN_SAM_SCORE
                and area >= MIN_MASK_PIXELS
                and not scene_wide
            )
            reason = (
                "scene_wide_mask"
                if scene_wide
                else "candidate"
                if ok
                else "low_score_or_small"
            )
            cid = debug.add(thumb, area, score, source, reason)
            if ok:
                candidates.append(
                    {
                        "mask": mask,
                        "area": area,
                        "score": score,
                        "source": source,
                        "candidate_id": cid,
                    }
                )
        emit(f"RAM → SAM3: {index}/{len(concepts)} tags")
    return fresh


def query_surfaces(sam):
    """Query the four structural labels once, independently of RAM tags."""
    semantic = {}
    stats = []
    for name in SURFACE_NAMES:
        masks, scores = sam.text(name)
        keep = torch.isfinite(scores) & (scores >= MIN_SAM_SCORE)
        semantic[name] = masks[keep]
        stats.append({"prompt": name, "accepted_masks": int(keep.sum())})
    sam.reset()
    return semantic, stats


def text_segmentation(sam, ram, tags, report, debug, trim, sigma, threshold, emit):
    """Full-image tags, global mask ownership, then up to five RAM crops."""
    shape = sam.shape
    candidates, concepts, queried = [], [], set()
    fresh = sweep_tags(sam, tags, queried, concepts, candidates, debug, emit)
    debug.report.tags(
        "ram-00", (0, 0, shape[1], shape[0]), report["views"][-1]["tags"], fresh
    )
    selected, occupied = largest_first(candidates, shape, trim, device=sam.device)
    semantic, surface_queries = query_surfaces(sam)
    surface_union = torch.stack([masks.any(dim=0) for masks in semantic.values()]).any(
        dim=0
    )
    debug.report.selected("ram-00-selected", selected)
    debug.report.mask("ram-00-semantic-union", surface_union)
    for name, masks in semantic.items():
        debug.report.mask("semantic-" + name.replace(" ", "-"), masks.any(dim=0))
    priority = torch.ones(shape, dtype=torch.float32, device=sam.device)
    history = []
    stop = "ram_round_budget"
    for round_index in range(1, MAX_RAM_CROP_ROUNDS + 1):
        available = ~(occupied | surface_union)
        peak, density = residual_peak(available, priority, sigma, threshold)
        prefix = f"ram-{round_index:02d}"
        if peak is None:
            debug.report.maps("ram-stop", available, priority, density)
            stop = "density_below_threshold"
            break
        point, value = peak
        growth = []
        box = greedy_crop(available, priority, density, point, trace=growth)
        debug.report.maps(prefix, available, priority, density, point, growth)
        x0, y0, x1, y1 = box
        priority[y0:y1, x0:x1] = 0
        debug.report.priority_after(prefix, priority)
        debug.query(point, list(box), "ram_crop")
        before = int(occupied.sum())
        tags, report = ram.query(box, emit)
        previous_count = len(candidates)
        fresh = sweep_tags(sam, tags, queried, concepts, candidates, debug, emit)
        # Ownership changes only if SAM3 produced new eligible candidates.
        if len(candidates) > previous_count:
            selected, occupied = largest_first(
                candidates, shape, trim, device=sam.device
            )
        debug.report.tags(prefix, box, report["views"][-1]["tags"], fresh)
        debug.report.selected(prefix + "-selected", selected)
        history.append(
            {
                "growth": growth,
                "view_tags": report["views"][-1]["tags"],
                "round": round_index,
                "point": point,
                "box": list(box),
                "density": value,
                "new_concepts": fresh,
                "object_pixels_before": before,
                "object_pixels_after": int(occupied.sum()),
            }
        )
        emit(
            f"RAM feedback {round_index}/{MAX_RAM_CROP_ROUNDS}: {len(fresh)} new concepts; "
            f"coverage={(occupied | surface_union).float().mean().item():.1%}"
        )
    debug.report.selected("ram-final-selected", selected)
    sam.reset()
    for row in surface_queries:
        name = row["prompt"]
        semantic[name] = semantic[name] & ~occupied
        row["pixels"] = int(semantic[name].any(dim=0).sum())
    stats = {
        "ram_history": history,
        "ram_stop_reason": stop,
        "ram_round_budget": MAX_RAM_CROP_ROUNDS,
        "ram_crop_max_fraction": RAM_CROP_FRACTION,
        "ram_patch_divisor": RAM_PATCH_DIVISOR,
        "ram_crop_gain_threshold": RAM_CROP_GAIN_THRESHOLD,
        "active_concepts": concepts,
        "vocabulary_processed": len(concepts),
        "vocabulary_complete": True,
        "semantic_queries": len(concepts) + len(SURFACE_NAMES),
        "surface_queries": surface_queries,
        "ram_tag_count": len(report["tags"]),
    }
    return selected, occupied, semantic, stats


def fit_structures(semantic, occupied, points, normals, valid, k, debug):
    """Fit geometric planes to semantic regions in observation coordinates."""
    semantic = {name: masks.cpu().numpy() for name, masks in semantic.items()}
    reserved = np.zeros(valid.shape, bool)
    for instances in semantic.values():
        reserved |= instances.any(axis=0)
    planes, gravity, world, xyz, bounds = extract(
        points, normals, valid, k, occupied.cpu().numpy(), semantic, debug
    )
    rows, masks = [], []
    frame = world[:3, :3].T
    for p in planes:
        rows.append(
            {
                "id": f"plane_{len(rows):03d}",
                "name": p["kind"],
                "kind": "plane",
                "semantic": p["kind"],
                "axis": p["axis"],
                "sign": p["sign"],
                "distance": p["distance"],
                "limits": p["limits"].tolist(),
                "back_limit": p["back_limit"],
                "normal": (frame[:, p["axis"]] * p["sign"]).tolist(),
                "centre": (-frame[:, p["axis"]] * p["sign"] * p["distance"]).tolist(),
                "cloud": polygon(p, frame).tolist(),
            }
        )
        masks.append(p["mask"])
    structure = np.logical_or.reduce(masks) if masks else np.zeros(valid.shape, bool)
    return (
        rows,
        masks,
        structure,
        reserved,
        {"gravity": gravity, "world": world, "xyz": xyz, "bounds": bounds},
    )


def residual_segmentation(
    sam, selected, occupied, valid, debug, opts, trim, sigma, threshold, emit
):
    """Append at most MAX_RESIDUAL_MASKS point masks without changing existing ownership."""
    budget = opts.get("residual_max_masks", MAX_RESIDUAL_MASKS)
    query_budget = opts.get("residual_max_queries", DEFAULT_RESIDUAL_MAX_QUERIES)
    tau = 8.0 * sigma
    priority = torch.ones(sam.shape, dtype=torch.float32, device=sam.device)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=sam.device)
    history = []
    added = calls = 0
    sam.reset()
    debug.report.mask("residual-initial-available", (~occupied & valid))
    debug.report.selected("residual-initial-selected", selected)
    reason = "residual_mask_budget"
    while added < budget and calls < query_budget:
        peak, density = residual_peak((~occupied & valid), priority, sigma, threshold)
        if peak is None:
            reason = "priority_score_below_threshold"
            break
        point, value = peak
        calls += 1
        prefix = f"residual-{calls:03d}"
        debug.report.maps(prefix, (~occupied & valid), priority, density, point)
        debug.query(point, None, "residual")
        masks, scores = sam.point(point)
        best = None
        best_key = None
        for mask, thumb, score, area in candidate_data(masks, scores, debug.thumb_size):
            # Reject raw point-prompt masks touching any original image edge.
            if bool(
                mask[0, :].any()
                | mask[-1, :].any()
                | mask[:, 0].any()
                | mask[:, -1].any()
            ):
                cid = debug.add(
                    thumb,
                    area,
                    score,
                    "residual",
                    "border_rejected",
                    point,
                    {"touches_image_border": True},
                )
                debug.report.mask(f"{prefix}-border-rejected-{cid:03d}", mask)
                continue
            kept, ok, ratio = claim(mask, occupied, area, trim)
            contains = bool(kept[point[1], point[0]])
            ok = (
                ok
                and contains
                and np.isfinite(score)
                and score >= MIN_SAM_SCORE
                and area < int(MAX_MASK_AREA_FRACTION * mask.numel())
            )
            cid = debug.add(
                thumb,
                area,
                score,
                "residual",
                "candidate" if ok else "residual_rejected",
                point,
                {"retained_fraction": ratio, "contains_prompt": contains},
            )
            if ok:
                # Recover integer kept area from the ratio computed by claim.
                key = (round(ratio * area), score)
                if best_key is None or key > best_key:
                    best_key = key
                    best = {
                        "mask": kept,
                        "score": score,
                        "source": "residual",
                        "candidate_id": cid,
                    }
        suppress_priority(priority, point, tau)
        debug.report.priority_after(prefix, priority)
        if best is not None:
            selected.append(best)
            occupied |= best["mask"]
            added += 1
            debug.report.mask(prefix + "-accepted-mask", best["mask"])
        debug.report.selected(prefix + "-selected", selected)
        coverage = occupied.float().mean().item()
        history.append(
            {
                "round": calls,
                "queries": calls,
                "objects": len(selected),
                "coverage": coverage,
                "residual_added": added,
                "point": point,
                "priority_score": value,
            }
        )
        emit(
            f"Residual: {added}/{budget} accepted; {calls} points; coverage={coverage:.1%}"
        )
    if calls >= query_budget and added < budget:
        reason = "residual_query_budget"
    _, density = residual_peak((~occupied & valid), priority, sigma, threshold)
    debug.report.maps("residual-final", (~occupied & valid), priority, density)
    maps = {
        "priority": priority.cpu().numpy(),
        "density": density.cpu().numpy(),
        "available": (~occupied & valid).cpu().numpy(),
    }
    stats = {
        "history": history,
        "stop_reason": reason,
        "queries": calls,
        "residual_added": added,
        "residual_budget": budget,
        "density_sigma": sigma,
        "density_threshold": threshold,
        "suppression_sigma": tau,
        "query_budget": query_budget,
        "mask_max_trim": trim,
    }
    return stats, maps


def export_scene(
    folder,
    image,
    points,
    valid,
    k,
    opts,
    debug,
    selected,
    rows,
    masks,
    structure,
    reserved,
    frame,
    ram_stats,
    residual_stats,
    search_maps,
    started,
):
    """Export native-resolution masks and diagnostic artifacts."""
    gravity = frame["gravity"]
    world, xyz, bounds = frame["world"], frame["xyz"], frame["bounds"]
    priority, density, available = (
        search_maps[key] for key in ("priority", "density", "available")
    )
    covered = structure.copy()
    objects = []
    for c in selected:
        m = c["mask"] & ~covered
        if m.sum() < 4:
            continue
        covered |= m
        row = {
            "id": f"object_{len(rows):03d}",
            "name": f"Object {len(rows) + 1}",
            "kind": "object",
            "mask_score": c["score"],
            "mask_source": c["source"],
            "candidate_id": c["candidate_id"],
        }
        rows.append(row)
        masks.append(m)
        objects.append((row, c))
    if not rows:
        raise ValueError("No object or room plane found")
    sky = np.zeros(valid.shape, bool)
    save_json(folder / "auto-objects.json", rows)
    np.savez_compressed(
        folder / "auto-masks.npz",
        masks=np.asarray(masks, bool),
        sky=sky,
        unresolved=~covered,
    )
    final_covered = covered
    if not benchmark_enabled():
        np.savez_compressed(
            folder / "residual-debug.npz",
            priority=priority,
            score=np.where(available, density * priority, 0.0),
            available=available,
            semantic_reserved=reserved,
            unresolved=~final_covered,
            density=density,
            sigma=residual_stats["density_sigma"],
            suppression_sigma=residual_stats["suppression_sigma"],
        )
        np.savez_compressed(
            folder / "aligned-pointcloud.npz",
            points=xyz @ world[:3, :3].T,
            valid=valid,
            camera_to_world=world,
        )
    debug.save_structural_report(
        rows, bounds, gravity, world, ram_stats["surface_queries"]
    )
    save_json(
        folder / "scene-frame.json",
        {"gravity": gravity, "camera_to_world": world.tolist()},
    )

    threshold = opts.get(
        "contact_evidence_threshold", DEFAULT_CONTACT_EVIDENCE_THRESHOLD
    )
    evidence = collect_evidence(
        rows,
        np.asarray(masks),
        points,
        valid,
        k,
        debug=debug,
        threshold=threshold,
        pixel_ratio=opts.get("contact_pixel_ratio", DEFAULT_CONTACT_PIXEL_RATIO),
        depth_ratio=opts.get("contact_depth_ratio", DEFAULT_CONTACT_DEPTH_RATIO),
    )
    save_json(folder / "contact-evidence.json", evidence)
    debug.save_contacts(rows, masks, threshold)
    save_json(
        folder / "segmentation.json",
        dict(
            **ram_stats,
            **residual_stats,
            instance_count=len(objects),
            object_count=len(rows),
            total_seconds=perf_counter() - started,
            final_coverage=float(covered.mean()),
            unresolved_pixels=int((~final_covered).sum()),
            structures=debug.plane_audit,
            query_policy="ram_greedy_crop_largest_first_then_gaussian_suppressed_points",
            note="RAM crops grow greedily by patch-width strips of available density times priority, with hard crop exclusion; residual points use density times accumulated Gaussian priority. Suppression does not alter coverage. Residual cap excludes text masks.",
        ),
    )
    if not benchmark_enabled():
        debug.report.mask("semantic-reserved", reserved)
        debug.report.mask("structure-fitted", structure)
        debug.save_structures(structure)
        debug.finish(rows, masks)
        Image.open(folder / "debug-selected.png").save(folder / "instances.png")
        Image.fromarray(np.uint8(~final_covered) * 255).save(folder / "unresolved.png")
        Image.fromarray(np.rint(255 * (1 - priority)).astype(np.uint8)).save(
            folder / "debug-residual-ignored.png"
        )
