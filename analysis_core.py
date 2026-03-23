#!/usr/bin/env python3
"""
Frame Fidelity Analysis Core
Reusable engine — called by both the Flask web app and the per-subfolder
standalone analyze.py scripts.
"""

import os, warnings
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
from scipy import stats
warnings.filterwarnings("ignore")

# Silence transformers / torch.hub download chatter in the web server context
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── Module-level model caches (survive between web requests) ──────────────────
_depth_anything_pipe = None
_midas_model = None
_midas_transform = None


def _get_depth_anything_pipe():
    global _depth_anything_pipe
    if _depth_anything_pipe is None:
        from transformers import pipeline as hf_pipeline
        import torch
        device = 0 if torch.cuda.is_available() else -1
        _depth_anything_pipe = hf_pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=device,
        )
    return _depth_anything_pipe


def _get_midas():
    global _midas_model, _midas_transform
    if _midas_model is None:
        import torch
        _midas_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _midas_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        _midas_model.to(_midas_device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        _midas_transform = transforms.small_transform
    return _midas_model, _midas_transform


def run_analysis(orig_bgr: np.ndarray, filt_bgr: np.ndarray, out_dir: str) -> dict:
    """
    Run all 7 fidelity metrics on an image pair.

    Parameters
    ----------
    orig_bgr : np.ndarray   Original rendered frame (H×W×3 uint8, BGR)
    filt_bgr : np.ndarray   AI-filtered frame (same or different size)
    out_dir  : str          Directory where artifact PNGs will be written

    Returns
    -------
    dict  Full metric report (mirrors report.json structure)
    """

    def save(name, img):
        cv2.imwrite(os.path.join(out_dir, name), img)

    # Resize filtered to match original if needed
    if orig_bgr.shape != filt_bgr.shape:
        filt_bgr = cv2.resize(
            filt_bgr,
            (orig_bgr.shape[1], orig_bgr.shape[0]),
            interpolation=cv2.INTER_LANCZOS4,
        )

    H, W = orig_bgr.shape[:2]
    report = {}

    # ══════════════════════════════════════════════════════════════════════════
    # 1. COLOR FIDELITY  (HSV histograms, dominant ΔH, mean ΔS)
    # ══════════════════════════════════════════════════════════════════════════
    orig_hsv = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    filt_hsv = cv2.cvtColor(filt_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    def hist_intersection(a, b, bins, vrange):
        ha, _ = np.histogram(a.ravel(), bins=bins, range=vrange, density=True)
        hb, _ = np.histogram(b.ravel(), bins=bins, range=vrange, density=True)
        return float(np.sum(np.minimum(ha, hb)) * ((vrange[1] - vrange[0]) / bins))

    h_inter = hist_intersection(orig_hsv[..., 0], filt_hsv[..., 0], 180, (0, 180))
    s_inter = hist_intersection(orig_hsv[..., 1], filt_hsv[..., 1], 256, (0, 256))
    v_inter = hist_intersection(orig_hsv[..., 2], filt_hsv[..., 2], 256, (0, 256))

    def dominant_hue(hsv_img):
        h_hist, edges = np.histogram(hsv_img[..., 0].ravel(), bins=180, range=(0, 180))
        return float(edges[np.argmax(h_hist)])

    dh_orig = dominant_hue(orig_hsv)
    dh_filt = dominant_hue(filt_hsv)
    delta_H_deg = abs(dh_orig - dh_filt) * 2.0

    mean_s_orig = float(np.mean(orig_hsv[..., 1]))
    mean_s_filt = float(np.mean(filt_hsv[..., 1]))
    delta_S_pct = abs(mean_s_orig - mean_s_filt) / 255.0 * 100.0

    report["color"] = {
        "hist_intersection_H": round(h_inter, 4),
        "hist_intersection_S": round(s_inter, 4),
        "hist_intersection_V": round(v_inter, 4),
        "dominant_hue_original_deg": round(dh_orig * 2, 2),
        "dominant_hue_filtered_deg": round(dh_filt * 2, 2),
        "delta_H_deg": round(delta_H_deg, 2),
        "mean_S_original": round(mean_s_orig, 2),
        "mean_S_filtered": round(mean_s_filt, 2),
        "delta_S_pct": round(delta_S_pct, 2),
        "flag_color_drift": bool(delta_H_deg > 20 or delta_S_pct > 15),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 2. EDGE FIDELITY  (Sobel gradient magnitude correlation)
    # ══════════════════════════════════════════════════════════════════════════
    orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    filt_gray = cv2.cvtColor(filt_bgr, cv2.COLOR_BGR2GRAY)

    def sobel_magnitude(gray):
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
        return mag

    edges_orig = sobel_magnitude(orig_gray)
    edges_filt = sobel_magnitude(filt_gray)

    save("edges_original.png", (edges_orig * 255).astype(np.uint8))
    save("edges_filtered.png", (edges_filt * 255).astype(np.uint8))

    _, orig_bin = cv2.threshold(
        (edges_orig * 255).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    _, filt_bin = cv2.threshold(
        (edges_filt * 255).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    orig_mask = orig_bin > 0
    filt_mask = filt_bin > 0

    edge_diff_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    edge_diff_rgb[orig_mask & ~filt_mask] = (220, 50, 50)    # red   — lost
    edge_diff_rgb[orig_mask & filt_mask]  = (50, 220, 50)    # green — preserved
    edge_diff_rgb[~orig_mask & filt_mask] = (50, 100, 220)   # blue  — hallucinated
    save("edges_diff.png", cv2.cvtColor(edge_diff_rgb, cv2.COLOR_RGB2BGR))

    edge_corr, _ = stats.pearsonr(edges_orig.ravel(), edges_filt.ravel())
    edge_corr = float(edge_corr)
    grad_mae = float(np.mean(np.abs(edges_orig - edges_filt)))

    report["edge"] = {
        "method": "sobel_gradient_correlation",
        "pearson_correlation": round(edge_corr, 4),
        "gradient_mae": round(grad_mae, 4),
        "flag_edge_loss": bool(edge_corr < 0.85),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 3. LUMINANCE  (SSIM + PSNR)
    # ══════════════════════════════════════════════════════════════════════════
    try:
        from skimage.metrics import (
            structural_similarity as ssim_fn,
            peak_signal_noise_ratio as psnr_fn,
        )
        ssim_val = float(ssim_fn(orig_gray, filt_gray, data_range=255))
        psnr_val = float(psnr_fn(orig_gray, filt_gray, data_range=255))
    except Exception:
        ssim_val = -1.0
        psnr_val = -1.0

    report["luminance"] = {
        "ssim": round(ssim_val, 4),
        "psnr_db": round(psnr_val, 2),
        "flag_detail_loss": bool(ssim_val < 0.85 or psnr_val < 28),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 4. DEPTH  (Depth Anything V2 → MiDaS → Sobel fallback)
    # ══════════════════════════════════════════════════════════════════════════
    def sobel_depth(gray):
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
        return mag

    def _depth_anything_v2(bgr_img):
        from PIL import Image as PILImage
        pipe = _get_depth_anything_pipe()
        pil = PILImage.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        result = pipe(pil)
        depth = np.array(result["depth"], dtype=np.float32)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth

    def _midas_depth(bgr_img):
        import torch
        model, transform = _get_midas()
        device = next(model.parameters()).device
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        inp = transform(rgb).to(device)
        with torch.no_grad():
            pred = model(inp)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=bgr_img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = pred.cpu().numpy().astype(np.float32)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth

    depth_method = "sobel_pseudo_depth"
    try:
        depth_orig = _depth_anything_v2(orig_bgr)
        depth_filt = _depth_anything_v2(filt_bgr)
        depth_method = "depth_anything_v2_small"
    except Exception:
        try:
            depth_orig = _midas_depth(orig_bgr)
            depth_filt = _midas_depth(filt_bgr)
            depth_method = "midas_small"
        except Exception:
            depth_orig = sobel_depth(orig_gray)
            depth_filt = sobel_depth(filt_gray)

    save("depth_original.png", (depth_orig * 255).astype(np.uint8))
    save("depth_filtered.png", (depth_filt * 255).astype(np.uint8))

    depth_corr, _ = stats.pearsonr(depth_orig.ravel(), depth_filt.ravel())
    report["depth"] = {
        "pearson_correlation": round(float(depth_corr), 4),
        "method": depth_method,
        "flag_depth_altered": bool(depth_corr < 0.90),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 5. SURFACE NORMALS
    # ══════════════════════════════════════════════════════════════════════════
    def depth_to_normals(depth):
        dz_dy, dz_dx = np.gradient(depth)
        ones = np.ones_like(dz_dx)
        norm = np.stack([-dz_dx, -dz_dy, ones], axis=-1)
        mag = np.linalg.norm(norm, axis=-1, keepdims=True)
        return norm / (mag + 1e-8)

    normals_orig = depth_to_normals(depth_orig)
    normals_filt = depth_to_normals(depth_filt)

    def normals_to_rgb(n):
        return ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)

    save("normals_original.png", cv2.cvtColor(normals_to_rgb(normals_orig), cv2.COLOR_RGB2BGR))
    save("normals_filtered.png", cv2.cvtColor(normals_to_rgb(normals_filt), cv2.COLOR_RGB2BGR))

    dot = np.clip(np.sum(normals_orig * normals_filt, axis=-1), -1.0, 1.0)
    mean_angular_dev = float(np.degrees(np.mean(np.arccos(dot))))

    report["normals"] = {
        "mean_angular_deviation_deg": round(mean_angular_dev, 2),
        "flag_surface_modified": bool(mean_angular_dev > 10.0),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 6. DIFFERENCE HEATMAP
    # ══════════════════════════════════════════════════════════════════════════
    diff = np.abs(orig_bgr.astype(np.float32) - filt_bgr.astype(np.float32)).mean(axis=2)
    diff_n = (diff / diff.max() * 255).astype(np.uint8)
    save("heatmap_diff.png", cv2.applyColorMap(diff_n, cv2.COLORMAP_JET))

    threshold = np.percentile(diff, 95)
    mask = (diff >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hotspots = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        x, y, w, h = cv2.boundingRect(cnt)
        hotspots.append({
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "area": int(cv2.contourArea(cnt)),
        })

    report["heatmap"] = {
        "mean_abs_diff": round(float(diff.mean()), 4),
        "max_abs_diff": round(float(diff.max()), 4),
        "top5pct_threshold": round(float(threshold), 4),
        "hotspot_bboxes": hotspots,
    }

    # ══════════════════════════════════════════════════════════════════════════
    # 7. OPTICAL FLOW  (Farnebäck dense flow)
    # ══════════════════════════════════════════════════════════════════════════
    flow = cv2.calcOpticalFlowFarneback(
        orig_gray, filt_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag_flow, ang_flow = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mean_flow = float(mag_flow.mean())
    max_flow = float(mag_flow.max())

    hist_ang, bins_ang = np.histogram(ang_flow.ravel(), bins=36, range=(0, 2 * np.pi))
    dominant_dir_deg = float(np.degrees(bins_ang[np.argmax(hist_ang)]))

    flow_vis = (
        np.clip(mag_flow / (np.percentile(mag_flow, 99) + 1e-8), 0, 1) * 255
    ).astype(np.uint8)
    save("flow_magnitude.png", cv2.applyColorMap(flow_vis, cv2.COLORMAP_INFERNO))

    report["optical_flow"] = {
        "mean_displacement_px": round(mean_flow, 4),
        "max_displacement_px": round(max_flow, 4),
        "dominant_direction_deg": round(dominant_dir_deg, 2),
        "flag_spatial_warping": bool(mean_flow > 3.0),
    }

    # ══════════════════════════════════════════════════════════════════════════
    # Overall verdict
    # ══════════════════════════════════════════════════════════════════════════
    flags = [
        report["color"]["flag_color_drift"],
        report["edge"]["flag_edge_loss"],
        report["luminance"]["flag_detail_loss"],
        report["depth"]["flag_depth_altered"],
        report["normals"]["flag_surface_modified"],
        report["optical_flow"]["flag_spatial_warping"],
    ]
    flag_count = sum(flags)
    verdicts = {0: "Excellent", 1: "Good", 2: "Moderate", 3: "Moderate"}
    overall = verdicts.get(flag_count, "Poor")

    report["overall"] = {"flag_count": flag_count, "verdict": overall}
    return report
