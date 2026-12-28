"""Synthetic visible & amodal mask target derivation from CLEVR scene metadata (SUPERVISION / EVAL ONLY).

CRITICAL PROTOCOL GUARD:
- Every entry point in this module requires `allow_ground_truth=True` and raises `GroundTruthAccessError`
  if called without explicit supervision/evaluation authorization.
- Uses CLEVR 3D object poses (`3d_coords`, `size`, `shape`, `rotation`), camera direction vectors,
  and `pixel_coords` [px, py, depth] to calibrate per-scene perspective projection and render:
    1. Exact per-object unoccluded 2D amodal silhouette `amodal_mask`.
    2. Joint z-buffered 2D visible silhouette `visible_mask`.
    3. Occluded hidden region `occluded_mask = amodal_mask & ~visible_mask`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from graphspar3d.datasets.base import (
    DatasetFamily,
    ImageAmodalGroundTruth,
    ObjectAmodalAnnotation,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
)

# Official CLEVR Blender primitive scale parameters (Johnson et al., CVPR 2017):
# `large` scale r = 0.7, `small` scale r = 0.35 in Blender world units;
# Blender's Cube mesh is scaled by r / sqrt(2) in `render_images.py`.
_CLEVR_SIZE_RADIUS = {"large": 0.70, "small": 0.35}


def _build_camera_frame_from_clevr_scene(
    scene: Dict[str, Any],
    image_wh: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """
    Calibrate camera rotation R, translation t, and intrinsics (fx, fy, cx, cy) from CLEVR
    `directions` + `objects[*].3d_coords` and `objects[*].pixel_coords`.
    """
    w, h = float(image_wh[0]), float(image_wh[1])
    # Official CLEVR Blender camera: 35mm focal length on 32mm sensor width.
    fx_nominal = w * (35.0 / 32.0)
    fy_nominal = fx_nominal
    cx_nominal = 0.5 * w
    cy_nominal = 0.5 * h

    dirs = scene.get("directions", {})
    right = np.asarray(dirs.get("right", [1.0, 0.0, 0.0]), dtype=np.float64)
    front = np.asarray(dirs.get("front", [0.0, -1.0, 0.0]), dtype=np.float64)
    right = right / max(np.linalg.norm(right), 1e-9)
    # In CLEVR, `behind` points away from camera into the scene along horizontal plane.
    into_scene_horiz = -front / max(np.linalg.norm(front), 1e-9)

    objs = scene.get("objects", [])
    if len(objs) >= 3:
        # Fit affine/camera-space mapping X_cam = R X_world + t directly against CLEVR's exact
        # `pixel_coords = [u, v, z_cam]`, where (u - cx) * z_cam / fx = x_cam and (v - cy) * z_cam / fy = y_cam.
        world_pts = np.array([o["3d_coords"] for o in objs], dtype=np.float64)  # (N, 3)
        pix = np.array([o["pixel_coords"] for o in objs], dtype=np.float64)     # (N, 3)
        z_cam = pix[:, 2]
        x_cam = (pix[:, 0] - cx_nominal) * z_cam / fx_nominal
        y_cam = (pix[:, 1] - cy_nominal) * z_cam / fy_nominal
        target_cam = np.stack([x_cam, y_cam, z_cam], axis=1)                    # (N, 3)

        # Orthonormalize rotation via Procrustes SVD if rank >= 2, else fall back to nominal CLEVR elevation.
        wc = world_pts - world_pts.mean(axis=0, keepdims=True)
        cc = target_cam - target_cam.mean(axis=0, keepdims=True)
        if np.linalg.matrix_rank(wc) >= 2:
            h_mat = wc.T @ cc
            u_svd, _, vt_svd = np.linalg.svd(h_mat)
            r_mat = vt_svd.T @ u_svd.T
            if np.linalg.det(r_mat) < 0:
                vt_svd[-1, :] *= -1.0
                r_mat = vt_svd.T @ u_svd.T
            t_vec = target_cam.mean(axis=0) - (r_mat @ world_pts.mean(axis=0))
            return r_mat, t_vec, fx_nominal, fy_nominal, cx_nominal, cy_nominal

    # Fallback analytical CLEVR camera (~25.6 deg elevation, distance ~12.2).
    elev = math.radians(25.6)
    forward = math.cos(elev) * into_scene_horiz + np.array([0.0, 0.0, -math.sin(elev)])
    forward /= max(np.linalg.norm(forward), 1e-9)
    down = np.cross(forward, right)
    down /= max(np.linalg.norm(down), 1e-9)
    r_mat = np.stack([right, down, forward], axis=0)
    if objs:
        w0 = np.asarray(objs[0]["3d_coords"], dtype=np.float64)
        u0, v0, z0 = [float(v) for v in objs[0]["pixel_coords"]]
        c0 = np.array([(u0 - cx_nominal) * z0 / fx_nominal, (v0 - cy_nominal) * z0 / fy_nominal, z0])
        t_vec = c0 - r_mat @ w0
    else:
        t_vec = np.array([0.0, 0.0, 12.2], dtype=np.float64)
    return r_mat, t_vec, fx_nominal, fy_nominal, cx_nominal, cy_nominal


def _sample_primitive_surface_points(
    shape: str,
    radius: float,
    rotation_deg: float,
    center_world: Sequence[float],
    n_grid: int = 36,
) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
    """
    Generate dense 3D surface points (and convex polyhedral faces for cubes/cylinders)
    in CLEVR world coordinates.
    """
    cx, cy, cz = [float(v) for v in center_world[:3]]
    yaw = math.radians(float(rotation_deg))
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    center = np.array([cx, cy, cz], dtype=np.float64)

    s = shape.lower().strip()
    if s == "cube":
        half = radius / math.sqrt(2.0)
        corners_local = np.array([
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ], dtype=np.float64)
        corners_w = (corners_local @ rot_z.T) + center
        face_indices = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
        faces = [corners_w[idx] for idx in face_indices]
        return corners_w, faces

    if s == "cylinder":
        # Sample n_grid polygon rings at top and bottom caps + side quads for clean rasterization.
        thetas = np.linspace(0.0, 2.0 * math.pi, num=n_grid, endpoint=False)
        ring_x = radius * np.cos(thetas)
        ring_y = radius * np.sin(thetas)
        bot = np.stack([ring_x, ring_y, np.full_like(ring_x, -radius)], axis=1)
        top = np.stack([ring_x, ring_y, np.full_like(ring_x, radius)], axis=1)
        bot_w = (bot @ rot_z.T) + center
        top_w = (top @ rot_z.T) + center
        faces: List[np.ndarray] = [bot_w, top_w]
        for k in range(n_grid):
            kn = (k + 1) % n_grid
            faces.append(np.array([bot_w[k], bot_w[kn], top_w[kn], top_w[k]], dtype=np.float64))
        return np.concatenate([bot_w, top_w], axis=0), faces

    # Default: sphere (exact ray-sphere intersection used during rasterization; points returned for bounds).
    u = np.linspace(0.0, 2.0 * math.pi, num=n_grid, endpoint=False)
    v = np.linspace(0.0, math.pi, num=max(12, n_grid // 2))
    uu, vv = np.meshgrid(u, v)
    pts = np.stack(
        [radius * np.cos(uu) * np.sin(vv), radius * np.sin(uu) * np.sin(vv), radius * np.cos(vv)],
        axis=-1,
    ).reshape(-1, 3)
    return pts + center, None


def _rasterize_object_depth_buffer(
    obj: Dict[str, Any],
    r_mat: np.ndarray,
    t_vec: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    image_hw: Tuple[int, int],
) -> np.ndarray:
    """Render per-pixel front surface depth `z_cam(H, W)` (`inf` outside object's amodal silhouette)."""
    h, w = int(image_hw[0]), int(image_hw[1])
    fx, fy, cx, cy = intrinsics
    shape = str(obj.get("shape", "sphere")).lower()
    size_name = str(obj.get("size", "large")).lower()
    radius = _CLEVR_SIZE_RADIUS.get(size_name, 0.55)
    rot_deg = float(obj.get("rotation", 0.0))
    center_w = np.asarray(obj["3d_coords"], dtype=np.float64)
    center_c = (r_mat @ center_w) + t_vec

    # Align projected center exactly with CLEVR's recorded pixel_coords [px, py, pz] to eliminate residual drift.
    if "pixel_coords" in obj and len(obj["pixel_coords"]) >= 3:
        px, py, pz = [float(v) for v in obj["pixel_coords"][:3]]
        exact_c = np.array([(px - cx) * pz / fx, (py - cy) * pz / fy, pz], dtype=np.float64)
        delta_c = exact_c - center_c
    else:
        delta_c = np.zeros(3, dtype=np.float64)
    center_c = center_c + delta_c

    depth_buf = np.full((h, w), np.inf, dtype=np.float64)
    if center_c[2] <= 0.2:
        return depth_buf

    if shape == "sphere":
        # Exact analytical ray-sphere intersection in camera coordinates.
        margin = int(math.ceil(radius * fx / max(center_c[2] - radius, 0.2))) + 4
        uc = int(round(fx * center_c[0] / center_c[2] + cx))
        vc = int(round(fy * center_c[1] / center_c[2] + cy))
        u0, u1 = max(0, uc - margin), min(w, uc + margin + 1)
        v0, v1 = max(0, vc - margin), min(h, vc + margin + 1)
        if u1 <= u0 or v1 <= v0:
            return depth_buf

        uu, vv = np.meshgrid(
            np.arange(u0, u1, dtype=np.float64),
            np.arange(v0, v1, dtype=np.float64),
        )
        dirs = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        b_dot = np.sum(dirs * center_c[None, None, :], axis=-1)
        c_val = float(np.dot(center_c, center_c) - radius * radius)
        disc = b_dot * b_dot - c_val
        hit = disc >= 0.0
        if np.any(hit):
            t_hit = b_dot[hit] - np.sqrt(np.maximum(disc[hit], 0.0))
            z_hit = t_hit * dirs[hit, 2]
            valid_z = z_hit > 0.1
            sub = depth_buf[v0:v1, u0:u1]
            hit_coords = np.where(hit)
            sub[hit_coords[0][valid_z], hit_coords[1][valid_z]] = z_hit[valid_z]
        return depth_buf

    _, faces_w = _sample_primitive_surface_points(shape, radius, rot_deg, center_w)
    if not faces_w:
        return depth_buf

    for face_w in faces_w:
        face_c = (face_w @ r_mat.T) + t_vec[None, :] + delta_c[None, :]
        if np.any(face_c[:, 2] <= 0.1):
            continue
        # Plane equation n . X = d_plane in camera space for exact per-pixel depth interpolation.
        v1_f = face_c[1] - face_c[0]
        v2_f = face_c[2] - face_c[0]
        normal = np.cross(v1_f, v2_f)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-9:
            continue
        normal /= norm_len
        d_plane = float(np.dot(normal, face_c[0]))
        if abs(d_plane) < 1e-8:
            continue

        u_pts = fx * (face_c[:, 0] / face_c[:, 2]) + cx
        v_pts = fy * (face_c[:, 1] / face_c[:, 2]) + cy
        poly = np.stack([u_pts, v_pts], axis=1)
        x0 = max(0, int(math.floor(poly[:, 0].min())))
        x1 = min(w, int(math.ceil(poly[:, 0].max())) + 1)
        y0 = max(0, int(math.floor(poly[:, 1].min())))
        y1 = min(h, int(math.ceil(poly[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        poly_local = np.round(poly - np.array([[x0, y0]])).astype(np.int32)
        patch_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(patch_mask, poly_local, 1)
        ys, xs = np.where(patch_mask > 0)
        if xs.size == 0:
            continue

        ray_x = (xs.astype(np.float64) + x0 - cx) / fx
        ray_y = (ys.astype(np.float64) + y0 - cy) / fy
        denom = normal[0] * ray_x + normal[1] * ray_y + normal[2]
        valid = np.abs(denom) > 1e-7
        if not np.any(valid):
            continue
        z_face = d_plane / denom[valid]
        pos_z = z_face > 0.1
        yv = ys[valid][pos_z] + y0
        xv = xs[valid][pos_z] + x0
        zv = z_face[pos_z]
        depth_buf[yv, xv] = np.minimum(depth_buf[yv, xv], zv)

    return depth_buf


def derive_clevr_amodal_targets(
    *,
    image_path: Path,
    scene: Dict[str, Any],
    split: str,
    dataset_family: DatasetFamily = DatasetFamily.CLEVR,
    allow_ground_truth: bool = False,
) -> ImageAmodalGroundTruth:
    """
    Derive per-object amodal, visible, and occluded masks from a CLEVR scene dict.

    Strictly gated by `allow_ground_truth=True` for training supervision and evaluation only.
    """
    require_ground_truth_authorization(allow_ground_truth, "derive_clevr_amodal_targets")

    with Image.open(image_path) as im:
        w, h = im.size

    r_mat, t_vec, fx, fy, cx, cy = _build_camera_frame_from_clevr_scene(scene, (w, h))
    objs = scene.get("objects", [])
    if not objs:
        return ImageAmodalGroundTruth(
            image_id=image_path.stem,
            image_path=image_path,
            dataset_family=dataset_family,
            split=split,
            image_size=(h, w),
            objects=[],
            annotation_quality="analytic_projection",
        )

    depth_layers = [
        _rasterize_object_depth_buffer(obj, r_mat, t_vec, (fx, fy, cx, cy), (h, w))
        for obj in objs
    ]
    depth_stack = np.stack(depth_layers, axis=0)  # (N, H, W)
    min_depth = np.min(depth_stack, axis=0)
    nearest_idx = np.argmin(depth_stack, axis=0)
    any_hit = np.isfinite(min_depth)

    annotations: List[ObjectAmodalAnnotation] = []
    for idx, obj in enumerate(objs):
        amodal_mask = np.isfinite(depth_layers[idx])
        visible_mask = any_hit & (nearest_idx == idx) & amodal_mask
        occluded_mask = amodal_mask & (~visible_mask)
        px = obj.get("pixel_coords", [0.0, 0.0, 0.0])

        ann = ObjectAmodalAnnotation(
            object_id=f"gt_{idx:02d}",
            category_label=str(obj.get("shape", "object")),
            attributes={k: obj[k] for k in ("size", "color", "shape", "material") if k in obj},
            visible_mask=visible_mask,
            amodal_mask=amodal_mask,
            occluded_mask=occluded_mask,
            visible_bbox=mask_to_xyxy_bbox(visible_mask),
            amodal_bbox=mask_to_xyxy_bbox(amodal_mask),
            pixel_center=(float(px[0]), float(px[1])),
            pose_3d={
                "3d_coords": obj.get("3d_coords"),
                "rotation": obj.get("rotation"),
            },
            annotation_source="clevr_analytic_3d_projection",
        )
        _, _, ann.occlusion_ratio_gt = ann.compute_areas_and_ratio()
        annotations.append(ann)

    return ImageAmodalGroundTruth(
        image_id=image_path.stem,
        image_path=image_path,
        dataset_family=dataset_family,
        split=split,
        image_size=(h, w),
        objects=annotations,
        annotation_quality="analytic_projection",
    )
