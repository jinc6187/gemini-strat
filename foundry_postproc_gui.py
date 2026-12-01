from __future__ import annotations

import csv
import re
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import (
    affine_transform,
    binary_erosion,
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
    uniform_filter,
)
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from sklearn.decomposition import NMF, PCA

try:
    import hyperspy.api as hs

    HAS_HYPERSPY = True
except ImportError:
    hs = None
    HAS_HYPERSPY = False

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False


UNIT_TO_NM: Dict[str, float] = {
    "pm": 1e-3,
    "a": 0.1,
    "å": 0.1,
    "angstrom": 0.1,
    "nm": 1.0,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "mm": 1e6,
    "m": 1e9,
}
SUPPORTED_IMAGE_EXTS = {".emd", ".ser", ".mrc", ".tif", ".tiff"}


def _norm_scale(scale: Optional[float], units: Optional[str]) -> Optional[float]:
    if scale is None or scale <= 0:
        return None
    if not units:
        return float(scale)
    factor = UNIT_TO_NM.get(units.strip().lower())
    return float(scale) * factor if factor is not None else None


def load_2d_with_scale(
    file_path: Path,
    fallback_scale_nm_per_px: float = 0.05,
) -> Tuple[np.ndarray, float, List[str]]:
    flags: List[str] = []
    arr_2d: Optional[np.ndarray] = None
    scale_nm: Optional[float] = None

    if file_path.suffix.lower() in {".emd", ".ser", ".mrc"} and HAS_HYPERSPY:
        sig = hs.load(str(file_path))
        data = np.asarray(sig.data, dtype=np.float64)
        while data.ndim > 2:
            data = data[0]
        arr_2d = data
        axes = sig.axes_manager.signal_axes
        if len(axes) >= 2:
            sx = _norm_scale(getattr(axes[0], "scale", None), getattr(axes[0], "units", None))
            sy = _norm_scale(getattr(axes[1], "scale", None), getattr(axes[1], "units", None))
            if sx and sy:
                if abs(sx - sy) / max(sx, sy) > 0.02:
                    flags.append("WARN_ANISOTROPIC_PIXEL_SCALE")
                scale_nm = 0.5 * (sx + sy)
            else:
                scale_nm = sx or sy
    else:
        if not HAS_PIL:
            raise RuntimeError("이미지 로드를 위해 pillow 패키지가 필요합니다.")
        with Image.open(file_path) as img:
            arr_2d = np.asarray(img, dtype=np.float64)
            if arr_2d.ndim == 3:
                arr_2d = arr_2d.mean(axis=-1)

    if scale_nm is None:
        scale_nm = float(fallback_scale_nm_per_px)
        flags.append("INFO_FALLBACK_SCALE_USED")

    if not np.all(np.isfinite(arr_2d)):
        flags.append("WARN_NON_FINITE_PIXELS")
        arr_2d = np.nan_to_num(arr_2d, nan=0.0, posinf=0.0, neginf=0.0)

    return arr_2d, scale_nm, flags


def _parse_filename_meta(file_path: Path) -> Dict[str, str]:
    stem = file_path.stem
    lot_m = re.search(r"(?:^|_)(L[A-Za-z0-9-]+)(?:_|$)", stem, re.IGNORECASE)
    wafer_m = re.search(r"(?:^|_)(W\d{1,2})(?:_|$)", stem, re.IGNORECASE)
    die_m = re.search(r"((?:X-?\d+\s*Y-?\d+)|(?:-?\d+,-?\d+))", stem, re.IGNORECASE)
    split_m = re.search(r"(?:^|_)(Split[A-Za-z0-9-]+|POR)(?:_|$)", stem, re.IGNORECASE)
    dev_m = re.search(r"(?:^|_)(DEV[A-Za-z0-9-]+|D\d+)(?:_|$)", stem, re.IGNORECASE)
    return {
        "lot_id": lot_m.group(1).upper() if lot_m else "UNKNOWN_LOT",
        "wafer_id": wafer_m.group(1).upper() if wafer_m else "UNKNOWN_WAFER",
        "die_xy": die_m.group(1).replace(" ", "") if die_m else "UNKNOWN_DIE",
        "split_group": split_m.group(1) if split_m else "UNKNOWN_SPLIT",
        "device_id": dev_m.group(1).upper() if dev_m else stem,
    }


def _detect_bands(image: np.ndarray, scale_nm: float) -> List[Tuple[int, int, int]]:
    h, w = image.shape
    proj_y = np.mean(image[:, int(w * 0.2) : max(int(w * 0.2) + 1, int(w * 0.8))], axis=1)
    proj_s = gaussian_filter1d(proj_y, sigma=max(1.0, 0.35 / max(scale_nm, 1e-4)))
    min_dist = max(5, int(round(2.0 / max(scale_nm, 1e-4))))
    prom = max(1e-6, 0.15 * (np.max(-proj_s) - np.min(-proj_s)))
    valleys, _ = find_peaks(-proj_s, distance=min_dist, prominence=prom)
    if len(valleys) == 0:
        cy = h // 2
        hw = max(15, int(round(12.0 / max(scale_nm, 1e-4))))
        return [(1, max(0, cy - hw), min(h, cy + hw))]
    vs = sorted(int(v) for v in valleys)
    bands: List[Tuple[int, int]] = []
    for i, vy in enumerate(vs):
        y0 = max(0, (vs[i - 1] + vy) // 2) if i > 0 else max(0, vy - int(1.5 * min_dist))
        y1 = min(h, (vy + vs[i + 1]) // 2) if i < len(vs) - 1 else min(h, vy + int(1.5 * min_dist))
        if y1 - y0 >= 8:
            bands.append((y0, y1))
    bands.sort(key=lambda b: b[1], reverse=True)
    return [(idx + 1, b[0], b[1]) for idx, b in enumerate(bands)]


def _extract_edge_y(
    image: np.ndarray,
    x_indices: np.ndarray,
    y_range: Tuple[int, int],
    direction: str,
    max_jump_px: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    y0, y1 = max(0, y_range[0]), min(image.shape[0], y_range[1])
    img_s = gaussian_filter1d(image, sigma=2.0, axis=1)
    y_out = np.full(len(x_indices), np.nan, dtype=np.float64)
    valid = np.zeros(len(x_indices), dtype=bool)
    cnrs: List[float] = []

    for i, x in enumerate(x_indices):
        xi = int(round(x))
        if not (0 <= xi < image.shape[1]):
            continue
        prof = img_s[y0:y1, xi]
        if len(prof) < 5:
            continue
        grad = gaussian_filter1d(prof, sigma=1.0, order=1)
        score = -grad if direction == "falling" else grad
        pk = int(np.argmax(score))
        if pk <= 0 or pk >= len(score) - 1:
            continue

        a_sl = prof[max(0, pk - 10) : max(1, pk - 1)]
        b_sl = prof[min(len(prof) - 1, pk + 2) : min(len(prof), pk + 11)]
        if len(a_sl) >= 2 and len(b_sl) >= 2:
            sd = np.sqrt(0.5 * (np.var(a_sl, ddof=1) + np.var(b_sl, ddof=1)))
            if sd > 1e-9:
                cnrs.append(float(abs(np.mean(a_sl) - np.mean(b_sl)) / sd))

        denom = score[pk - 1] - 2.0 * score[pk] + score[pk + 1]
        delta = (
            float(np.clip(0.5 * (score[pk - 1] - score[pk + 1]) / denom, -0.5, 0.5))
            if abs(denom) > 1e-12
            else 0.0
        )
        y_out[i] = float(y0 + pk) + delta
        valid[i] = True

    raw_cnt = int(np.sum(valid))
    v_idx = np.where(valid)[0]
    if len(v_idx) >= 3:
        jumps = np.where(np.abs(np.diff(y_out[v_idx])) > max_jump_px)[0] + 1
        for p in jumps:
            valid[v_idx[p]] = False

    jump_ratio = float((raw_cnt - np.sum(valid)) / raw_cnt) if raw_cnt > 0 else 0.0
    return y_out, valid, (float(np.mean(cnrs)) if cnrs else 0.0), jump_ratio


def _circle_r_rmse(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x**2 + y**2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c0 = sol
    r = float(np.sqrt(max(c0 + cx**2 + cy**2, 1e-12)))
    rmse = float(np.sqrt(np.mean((np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r) ** 2)))
    return r, rmse


def _calc_roughness_xi(x_nm: np.ndarray, y_nm: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    m = mask & np.isfinite(x_nm) & np.isfinite(y_nm)
    if np.sum(m) < 8:
        return float("nan"), float("nan")
    x, y = x_nm[m], y_nm[m]
    dx = float(np.median(np.diff(x)))
    if dx <= 0:
        return float("nan"), float("nan")
    xu = np.arange(x[0], x[-1] + 0.5 * dx, dx)
    yu = np.interp(xu, x, y)
    trend = np.polyval(np.polyfit(xu, yu, deg=1), xu)
    res = yu - trend
    ler_3sig = float(3.0 * np.sqrt(np.mean(res**2)))

    c = res - np.mean(res)
    n = len(c)
    corr = np.correlate(c, c, mode="full")[n - 1 :]
    acf = corr / corr[0] if corr[0] > 0 else np.zeros_like(corr)
    lags = np.arange(len(acf)) * dx
    sel = (lags > 0) & np.isfinite(acf)
    if np.sum(sel) < 4:
        return ler_3sig, float("nan")
    lx = lags[sel][: max(4, np.sum(sel) // 2)]
    ly = acf[sel][: max(4, np.sum(sel) // 2)]
    fit = least_squares(
        lambda p: np.exp(-lx / max(p[0], 1e-5)) - ly,
        x0=[max(float(lx[len(lx) // 3]), 0.5)],
        bounds=(1e-4, np.inf),
    )
    return ler_3sig, float(fit.x[0])


def execute_task_1_metrology(
    input_path: Optional[Path],
    out_dir: Path,
    scale_nm: float,
    progress_callback=None,
) -> Path:
    task_out = out_dir / "01_metrology_batch"
    overlay_dir = task_out / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    if input_path is None:
        if not HAS_PIL:
            raise RuntimeError("샘플 생성을 위해 pillow가 필요합니다.")
        sample_in = task_out / "sample_inputs"
        sample_in.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2026)
        h, w, sc = 420, 360, 0.05
        x_nm = np.arange(w) * sc
        _, Y = np.meshgrid(x_nm, np.arange(h) * sc)
        img = np.full((h, w), 210.0)
        for tsi, rms, cy_nm in [
            (5.5, 0.25, 0.25 * h * sc),
            (5.2, 0.30, 0.52 * h * sc),
            (4.8, 0.35, 0.78 * h * sc),
        ]:
            yt = cy_nm - 0.5 * tsi + rms * np.sin(2 * np.pi * x_nm / 5.0)
            yb = cy_nm + 0.5 * tsi + rms * np.cos(2 * np.pi * x_nm / 5.4)
            img[(Y >= yt[None, :]) & (Y <= yb[None, :])] = 75.0
        img += rng.normal(0.0, 10.0, size=(h, w))
        Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(sample_in / "L2402_W03_X1Y1_POR_DEV01.tif")
        files = sorted(sample_in.glob("*"))
    elif input_path.is_dir():
        files = sorted([p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS])
    else:
        files = [input_path]

    rows: List[dict] = []
    total = max(len(files), 1)
    for idx, fpath in enumerate(files, start=1):
        if progress_callback:
            progress_callback(idx - 1, total, f"계측 처리 중: {fpath.name}")
        meta = _parse_filename_meta(fpath)
        try:
            img, sc, base_flags = load_2d_with_scale(fpath, scale_nm)
            h, w = img.shape
            x_px = np.arange(w)
            x_nm = x_px * sc
            bands = _detect_bands(img, sc)
            ov_items = []
            for s_idx, y0, y1 in bands:
                ym = (y0 + y1) // 2
                yt_px, vt, cnr_t, j_t = _extract_edge_y(img, x_px, (y0, max(y0 + 4, ym + 2)), "falling")
                yb_px, vb, cnr_b, j_b = _extract_edge_y(img, x_px, (max(y0 + 2, ym - 2), y1), "rising")
                both = vt & vb & np.isfinite(yt_px) & np.isfinite(yb_px)
                if np.sum(both) < 5:
                    continue
                xv = x_nm[both]
                yt_nm = yt_px[both] * sc
                yb_nm = yb_px[both] * sc
                thick = np.abs(yb_nm - yt_nm)
                mid = 0.5 * (yt_nm + yb_nm)
                n = len(xv)
                s_i, e_i = int(n * 0.15), max(int(n * 0.15) + 1, int(n * 0.85))
                tsi_mean = float(np.mean(thick[s_i:e_i]))
                tsi_std = float(np.std(thick[s_i:e_i], ddof=1)) if (e_i - s_i) > 1 else 0.0
                edge_k = max(2, int(round(n * 0.10)))
                u_l = float(np.hypot(np.mean(thick[:edge_k]) - tsi_mean, np.mean(mid[:edge_k]) - np.median(mid[s_i:e_i])))
                u_r = float(np.hypot(np.mean(thick[-edge_k:]) - tsi_mean, np.mean(mid[-edge_k:]) - np.median(mid[s_i:e_i])))
                ck = min(12, max(4, n // 4))
                rl, rm_l = _circle_r_rmse(xv[:ck], yt_nm[:ck])
                rr, rm_r = _circle_r_rmse(xv[-ck:], yt_nm[-ck:])
                ler_t, xi_t = _calc_roughness_xi(x_nm, yt_px * sc, vt)
                ler_b, xi_b = _calc_roughness_xi(x_nm, yb_px * sc, vb)

                flags = list(base_flags)
                if min(cnr_t, cnr_b) < 3.0:
                    flags.append("WARN_LOW_CNR")
                if max(j_t, j_b) > 0.05:
                    flags.append("WARN_EDGE_JUMP")
                if 0.5 * (rm_l + rm_r) > 0.35:
                    flags.append("WARN_CORNER_FIT")
                if not any(f.startswith("WARN_") for f in flags):
                    flags.append("PASS")

                ov_items.append((s_idx, yt_px, vt, yb_px, vb))
                rows.append(
                    {
                        "file_name": fpath.name,
                        "lot_id": meta["lot_id"],
                        "wafer_id": meta["wafer_id"],
                        "die_xy": meta["die_xy"],
                        "split_group": meta["split_group"],
                        "device_id": meta["device_id"],
                        "sheet_idx": f"Sheet_{s_idx}",
                        "scale_nm_per_px": round(sc, 5),
                        "tsi_mean_nm": round(tsi_mean, 4),
                        "tsi_std_nm": round(tsi_std, 4),
                        "undercut_left_nm": round(u_l, 4),
                        "undercut_right_nm": round(u_r, 4),
                        "corner_r_left_nm": round(rl, 4),
                        "corner_r_right_nm": round(rr, 4),
                        "ler_top_3sigma_nm": round(ler_t, 4) if np.isfinite(ler_t) else "",
                        "ler_bot_3sigma_nm": round(ler_b, 4) if np.isfinite(ler_b) else "",
                        "corr_len_top_nm": round(xi_t, 4) if np.isfinite(xi_t) else "",
                        "corr_len_bot_nm": round(xi_b, 4) if np.isfinite(xi_b) else "",
                        "qc_flags": "|".join(flags),
                    }
                )

            if HAS_MATPLOTLIB and ov_items:
                vmin, vmax = np.percentile(img, [1.0, 99.0])
                fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
                ax.imshow(
                    img,
                    cmap="gray",
                    vmin=vmin,
                    vmax=vmax if vmax > vmin else vmin + 1.0,
                    extent=[0, w * sc, h * sc, 0],
                    aspect="auto",
                )
                for s_idx, yt_p, vt, yb_p, vb in ov_items:
                    ax.plot(x_nm[vt], yt_p[vt] * sc, lw=1.3, label=f"Sheet_{s_idx}_Top")
                    ax.plot(x_nm[vb], yb_p[vb] * sc, lw=1.3, ls="--", label=f"Sheet_{s_idx}_Bot")
                ax.set_title(f"{fpath.stem} (Sheets={len(ov_items)})", fontsize=9)
                ax.legend(fontsize=7, loc="upper right", ncol=2)
                fig.tight_layout()
                fig.savefig(overlay_dir / f"{fpath.stem}_overlay.png")
                plt.close(fig)
        except Exception as exc:
            rows.append({"file_name": fpath.name, **meta, "qc_flags": f"FAIL_EXCEPTION:{type(exc).__name__}:{exc}"})

        if progress_callback:
            progress_callback(idx, total, f"계측 완료 ({idx}/{total})")

    out_csv = task_out / "metrology_master.csv"
    keys = [
        "file_name", "lot_id", "wafer_id", "die_xy", "split_group", "device_id", "sheet_idx",
        "scale_nm_per_px", "tsi_mean_nm", "tsi_std_nm", "undercut_left_nm", "undercut_right_nm",
        "corner_r_left_nm", "corner_r_right_nm", "ler_top_3sigma_nm", "ler_bot_3sigma_nm",
        "corr_len_top_nm", "corr_len_bot_nm", "qc_flags",
    ]
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return out_csv


def execute_task_2_gds_bias(
    tem_path: Optional[Path],
    mask_path: Optional[Path],
    out_dir: Path,
    scale_nm: float,
    progress_callback=None,
) -> Path:
    task_out = out_dir / "02_gds_tem_bias"
    task_out.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback(1, 3, "GDS-TEM 정합 최적화 중...")

    if tem_path is None or not tem_path.is_file():
        h, w, sc = 220, 300, 0.05
        rng = np.random.default_rng(7)
        design_mask = np.zeros((h, w), dtype=bool)
        design_mask[75:145, 90:210] = True
        actual_mask = np.zeros((h, w), dtype=bool)
        actual_mask[76:146, 78:222] = True
        tem_clean = np.where(actual_mask, 75.0, 210.0)
        th = np.deg2rad(1.3)
        c, s = np.cos(th), np.sin(th)
        ctr = np.array([h * 0.5, w * 0.5])
        inv_r = np.array([[c, s], [-s, c]])
        tem_img = affine_transform(
            tem_clean, matrix=inv_r, offset=ctr - inv_r @ (ctr + np.array([1.5, -2.0])), order=1, mode="nearest"
        )
        tem_img += rng.normal(0.0, 10.0, size=(h, w))
    else:
        tem_img, sc, _ = load_2d_with_scale(tem_path, scale)
        if mask_path is not None and mask_path.is_file() and HAS_PIL:
            with Image.open(mask_path) as m_img:
                m_res = m_img.convert("L").resize((tem_img.shape[1], tem_img.shape[0]), Image.Resampling.NEAREST)
                design_mask = np.asarray(m_res, dtype=np.float64) > 127.0
        else:
            design_mask = gaussian_filter(tem_img, sigma=1.5) < np.percentile(tem_img, 35.0)

    tem_mask = gaussian_filter(tem_img, sigma=1.5) < (
        np.percentile(tem_img, 5.0) + 0.5 * (np.percentile(tem_img, 95.0) - np.percentile(tem_img, 5.0))
    )
    src_pts = np.argwhere(tem_mask & (~binary_erosion(tem_mask, border_value=0))).astype(np.float64)
    dst_pts = np.argwhere(design_mask & (~binary_erosion(design_mask, border_value=0))).astype(np.float64)
    if len(src_pts) > 1200:
        src_pts = src_pts[np.linspace(0, len(src_pts) - 1, 1200, dtype=int)]
    if len(dst_pts) > 1200:
        dst_pts = dst_pts[np.linspace(0, len(dst_pts) - 1, 1200, dtype=int)]

    sc_c, dc_c = np.mean(src_pts, axis=0), np.mean(dst_pts, axis=0)

    def res_fn(p: np.ndarray) -> np.ndarray:
        th, dy, dx = p
        r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tr = (src_pts - sc_c) @ r.T + dc_c + np.array([dy, dx])
        return np.min(np.linalg.norm(tr[:, None, :] - dst_pts[None, :, :], axis=2), axis=1)

    sol = least_squares(res_fn, x0=np.array([0.0, dc_c[0] - sc_c[0], dc_c[1] - sc_c[1]]), max_nfev=80)
    th_o, dy_o, dx_o = sol.x
    r_mat = np.array([[np.cos(th_o), -np.sin(th_o)], [np.sin(th_o), np.cos(th_o)]])
    inv_r = r_mat.T
    tot_shift = (dc_c - sc_c) + np.array([dy_o, dx_o])
    off = sc_c - inv_r @ (dc_c + tot_shift)
    aligned_mask = (
        affine_transform(tem_mask.astype(np.float64), matrix=inv_r, offset=off, order=0, mode="constant", cval=0.0) > 0.5
    )
    aligned_img = affine_transform(tem_img, matrix=inv_r, offset=off, order=1, mode="nearest")

    if progress_callback:
        progress_callback(2, 3, "공정 바이어스 계산 및 저장 중...")

    inter = np.logical_and(aligned_mask, design_mask)
    union = np.logical_or(aligned_mask, design_mask)
    iou = float(np.sum(inter) / np.sum(union)) if np.sum(union) > 0 else 0.0

    top_d, bot_d = [], []
    for x in range(design_mask.shape[1]):
        dys, tys = np.where(design_mask[:, x])[0], np.where(aligned_mask[:, x])[0]
        if len(dys) and len(tys):
            top_d.append((dys[0] - tys[0]) * sc)
            bot_d.append((tys[-1] - dys[-1]) * sc)

    left_d, right_d = [], []
    for y in range(design_mask.shape[0]):
        dxs, txs = np.where(design_mask[y, :])[0], np.where(aligned_mask[y, :])[0]
        if len(dxs) and len(txs):
            left_d.append((dxs[0] - txs[0]) * sc)
            right_d.append((txs[-1] - dxs[-1]) * sc)

    summary = {
        "iou": round(iou, 4),
        "rotation_deg": round(float(np.rad2deg(th_o)), 3),
        "shift_x_nm": round(float(tot_shift[1] * sc), 4),
        "shift_y_nm": round(float(tot_shift[0] * sc), 4),
        "bias_top_nm": round(float(np.mean(top_d)) if top_d else 0.0, 4),
        "bias_bottom_nm": round(float(np.mean(bot_d)) if bot_d else 0.0, 4),
        "bias_left_nm": round(float(np.mean(left_d)) if left_d else 0.0, 4),
        "bias_right_nm": round(float(np.mean(right_d)) if right_d else 0.0, 4),
    }

    out_csv = task_out / "gds_tem_bias.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w_csv.writeheader()
        w_csv.writerow(summary)

    if HAS_MATPLOTLIB:
        h_i, w_i = aligned_img.shape
        fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
        vmin, vmax = np.percentile(aligned_img, [1.0, 99.0])
        ax.imshow(
            aligned_img,
            cmap="gray",
            vmin=vmin,
            vmax=vmax if vmax > vmin else vmin + 1.0,
            extent=[0, w_i * sc, h_i * sc, 0],
            aspect="auto",
        )
        dyx = np.argwhere(design_mask & (~binary_erosion(design_mask, border_value=0)))
        tyx = np.argwhere(aligned_mask & (~binary_erosion(aligned_mask, border_value=0)))
        if len(dyx):
            ax.scatter(dyx[:, 1] * sc, dyx[:, 0] * sc, s=3, c="#00E5FF", label="Design")
        if len(tyx):
            ax.scatter(tyx[:, 1] * sc, tyx[:, 0] * sc, s=3, c="#FF5252", label="TEM Aligned")
        ax.set_title(
            f"IoU={summary['iou']:.3f} | Top={summary['bias_top_nm']:+.2f}nm | L={summary['bias_left_nm']:+.2f}nm | R={summary['bias_right_nm']:+.2f}nm",
            fontsize=9,
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(task_out / "gds_tem_overlay.png")
        plt.close(fig)

    if progress_callback:
        progress_callback(3, 3, "GDS-TEM 정합 완료")
    return out_csv


def execute_task_3_lowdose_si(
    emd_path: Optional[Path],
    out_dir: Path,
    nmf_k: int = 3,
    progress_callback=None,
) -> Path:
    task_out = out_dir / "03_lowdose_si_pca_nmf"
    task_out.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback(1, 3, "PCA/NMF 스펙트럼 복원 중...")

    if emd_path is not None and emd_path.is_file() and HAS_HYPERSPY:
        sig = hs.load(str(emd_path))
        if getattr(sig.axes_manager, "signal_dimension", 1) != 1:
            sig = sig.to_signal1D()
        yxe = np.maximum(np.asarray(sig.data, dtype=np.float64), 0.0)
        n_e = yxe.shape[-1]
        s_ax = sig.axes_manager.signal_axes[0]
        e_axis = s_ax.offset + np.arange(n_e, dtype=np.float64) * s_ax.scale
        e_unit = getattr(s_ax, "units", None) or "keV/eV"
    else:
        rng = np.random.default_rng(123)
        h, w, n_e = 48, 48, 256
        e_axis = np.linspace(0.2, 10.2, n_e)
        e_unit = "keV"
        bg = 0.4 * np.exp(-0.25 * e_axis) + 0.05
        specs = np.stack(
            [
                bg + 6.0 * np.exp(-0.5 * ((e_axis - 1.74) / 0.08) ** 2),
                bg + 5.5 * np.exp(-0.5 * ((e_axis - 4.51) / 0.09) ** 2),
                bg + 3.2 * np.exp(-0.5 * ((e_axis - 6.40) / 0.10) ** 2),
            ],
            axis=0,
        )
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        wa = np.clip((h * 0.55 - yy) / 8.0, 0.0, 1.0)
        wb = 1.0 - wa
        wc = 0.25 * np.exp(-0.5 * ((yy - h * 0.55) / 3.0) ** 2) + 0.65 * np.exp(
            -0.5 * (((yy - h * 0.35) / 5.0) ** 2 + ((xx - w * 0.70) / 6.0) ** 2)
        )
        clean = np.stack([wa, wb, wc], axis=-1) @ specs
        clean *= 160.0 / max(float(np.mean(np.sum(clean, axis=-1))), 1e-9)
        yxe = rng.poisson(lam=np.maximum(clean, 0.0)).astype(np.float64)

    h, w, n_e = yxe.shape
    z_mat = (2.0 * np.sqrt(yxe + 3.0 / 8.0)).reshape(h * w, n_e)
    n_comp = min(10, h * w - 1, n_e - 1)
    pca = PCA(n_components=n_comp, random_state=42)
    scores = pca.fit_transform(z_mat)
    k_pca = max(2, min(int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1), n_comp))
    kept = []
    for idx in range(k_pca):
        m2 = scores[:, idx].reshape(h, w)
        lm = uniform_filter(m2, size=3, mode="nearest")
        den = np.linalg.norm((m2 - np.mean(m2)).ravel()) * np.linalg.norm((lm - np.mean(lm)).ravel())
        coh = (
            float(np.clip(np.dot((m2 - np.mean(m2)).ravel(), (lm - np.mean(lm)).ravel()) / den, 0.0, 1.0))
            if den > 1e-12
            else 0.0
        )
        if idx < 2 or coh >= 0.35:
            kept.append(idx)
    if not kept:
        kept = [0, 1]

    rec_z = pca.mean_[None, :] + scores[:, kept] @ pca.components_[kept, :]
    denoised = np.maximum((0.5 * rec_z) ** 2 - 3.0 / 8.0, 0.0).reshape(h, w, n_e)
    snr_gain = float(
        np.clip((np.std(np.diff(yxe, axis=-1)) + 1e-9) / (np.std(np.diff(denoised, axis=-1)) + 1e-9), 1.0, 20.0)
    )

    if progress_callback:
        progress_callback(2, 3, "NMF 상 분리 및 맵 생성 중...")

    k_n = max(2, min(nmf_k, n_comp))
    nmf = NMF(n_components=k_n, init="nndsvda", max_iter=400, random_state=42)
    w_ab = nmf.fit_transform(denoised.reshape(h * w, n_e)).reshape(h, w, -1)

    if HAS_MATPLOTLIB:
        e_mid = 0.5 * (e_axis[0] + e_axis[-1])
        roi_m = np.abs(e_axis - e_mid) <= 0.1 * (e_axis[-1] - e_axis[0])
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=140)
        axes[0].imshow(np.sum(yxe[:, :, roi_m], axis=-1), cmap="inferno")
        axes[0].set_title(f"Raw ROI ({e_unit})")
        axes[1].imshow(np.sum(denoised[:, :, roi_m], axis=-1), cmap="inferno")
        axes[1].set_title(f"PCA Denoised (est. x{snr_gain:.1f})")
        axes[2].imshow(w_ab[:, :, 0], cmap="viridis")
        axes[2].set_title("NMF Component #1 Map")
        fig.tight_layout()
        fig.savefig(task_out / "pca_nmf_summary.png")
        plt.close(fig)

    out_csv = task_out / "lowdose_si_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w_csv = csv.DictWriter(f, fieldnames=["shape_yxe", "pca_kept_components", "est_snr_gain", "nmf_components"])
        w_csv.writeheader()
        w_csv.writerow(
            {
                "shape_yxe": f"{h}x{w}x{n_e}",
                "pca_kept_components": len(kept),
                "est_snr_gain": round(snr_gain, 2),
                "nmf_components": w_ab.shape[-1],
            }
        )

    if progress_callback:
        progress_callback(3, 3, "저선량 스펙트럼 복원 완료")
    return out_csv


def execute_task_4_hr_stem_strain(
    hr_path: Optional[Path],
    out_dir: Path,
    scale_nm: float,
    a0_nm: float = 0.384,
    progress_callback=None,
) -> Path:
    task_out = out_dir / "04_hr_stem_strain"
    task_out.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback(1, 3, "원자 기둥 서브픽셀 피팅 중...")

    if hr_path is None or not hr_path.is_file():
        h, w, sc = 240, 240, min(scale_nm, 0.025)
        rng = np.random.default_rng(99)
        nx = int(np.floor((w * sc) / a0_nm)) + 2
        ny = int(np.floor((h * sc) / a0_nm)) + 2
        ix, iy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
        x_nm, y_nm = ix * a0_nm, iy * a0_nm
        in_ch = (y_nm >= 1.2) & (y_nm <= 3.0)
        x_px, y_px = np.where(in_ch, x_nm * 1.025, x_nm) / sc, y_nm / sc
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        img = np.full((h, w), 30.0)
        sig_px = max(1.2, 0.22 * a0_nm / sc)
        for ax, ay in zip(x_px.ravel(), y_px.ravel()):
            if -5 <= ax < w + 5 and -5 <= ay < h + 5:
                img += 180.0 * np.exp(-0.5 * (((xx - ax) / sig_px) ** 2 + ((yy - ay) / sig_px) ** 2))
        img += rng.normal(0.0, 12.0, size=(h, w))
    else:
        img, sc, _ = load_2d_with_scale(hr_path, min(scale_nm, 0.025))
        h, w = img.shape

    sp_px = max(4.0, float(a0_nm / sc))
    img_s = gaussian_filter(img, sigma=1.0)
    min_sep = max(3, int(round(0.55 * sp_px)))
    cands = np.argwhere((img_s == maximum_filter(img_s, size=min_sep)) & (img_s >= np.percentile(img_s, 65.0)))
    rad = max(2, int(round(0.35 * sp_px)))
    atoms = []
    for cy, cx in cands:
        x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
        if (x1 - x0) < 4 or (y1 - y0) < 4:
            continue
        patch = img[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sol = least_squares(
            lambda p: (
                p[5] + p[0] * np.exp(-0.5 * (((xx - p[1]) / p[3]) ** 2 + ((yy - p[2]) / p[4]) ** 2)) - patch
            ).ravel(),
            x0=np.array(
                [max(float(np.max(patch) - np.min(patch)), 1.0), float(cx), float(cy), 0.2 * sp_px, 0.2 * sp_px, float(np.min(patch))]
            ),
            bounds=(
                [0.0, float(x0), float(y0), 0.3, 0.3, -np.inf],
                [np.inf, float(x1 - 1), float(y1 - 1), rad * 1.5, rad * 1.5, np.inf],
            ),
            max_nfev=35,
        )
        if abs(sol.x[1] - cx) <= rad and abs(sol.x[2] - cy) <= rad:
            atoms.append((float(sol.x[1]), float(sol.x[2])))

    if progress_callback:
        progress_callback(2, 3, "변형률 및 격자 회전 텐서 계산 중...")

    atoms_xy = np.asarray(atoms, dtype=np.float64)
    atoms_nm = atoms_xy * sc
    ref_m = atoms_nm[:, 1] >= np.percentile(atoms_nm[:, 1], 65.0)
    rem_x = atoms_nm[:, 0] - np.round(atoms_nm[:, 0] / a0_nm) * a0_nm
    rem_y = atoms_nm[:, 1] - np.round(atoms_nm[:, 1] / a0_nm) * a0_nm
    ux_a = rem_x - float(np.median(rem_x[ref_m]))
    uy_a = rem_y - float(np.median(rem_y[ref_m]))

    g_step = 0.4
    gx, gy = np.meshgrid(np.arange(0.5 * g_step, w * sc, g_step), np.arange(0.5 * g_step, h * sc, g_step))
    ux_g = griddata(atoms_nm, ux_a, (gx, gy), method="linear")
    uy_g = griddata(atoms_nm, uy_a, (gx, gy), method="linear")
    ux_g = gaussian_filter(np.where(np.isfinite(ux_g), ux_g, griddata(atoms_nm, ux_a, (gx, gy), method="nearest")), sigma=1.0)
    uy_g = gaussian_filter(np.where(np.isfinite(uy_g), uy_g, griddata(atoms_nm, uy_a, (gx, gy), method="nearest")), sigma=1.0)

    duy_dy, duy_dx = np.gradient(uy_g, g_step, g_step)
    dux_dy, dux_dx = np.gradient(ux_g, g_step, g_step)
    eps_xx_pct = dux_dx * 100.0
    eps_yy_pct = duy_dy * 100.0
    omega_deg = np.rad2deg(0.5 * (duy_dx - dux_dy))

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=140)
        ext = [0, w * sc, h * sc, 0]
        axes[0].imshow(img, cmap="gray", extent=ext, aspect="auto")
        axes[0].scatter(atoms_nm[:, 0], atoms_nm[:, 1], s=4, c="#00E5FF")
        axes[0].set_title(f"Atoms ({len(atoms_xy)})")
        ve = max(1.0, float(np.percentile(np.abs(eps_xx_pct), 98.0)))
        im1 = axes[1].imshow(eps_xx_pct, cmap="RdBu_r", vmin=-ve, vmax=ve, extent=ext, aspect="auto")
        axes[1].set_title("eps_xx (%)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)
        vr = max(0.5, float(np.percentile(np.abs(omega_deg), 98.0)))
        im2 = axes[2].imshow(omega_deg, cmap="coolwarm", vmin=-vr, vmax=vr, extent=ext, aspect="auto")
        axes[2].set_title("omega_xy (deg)")
        fig.colorbar(im2, ax=axes[2], fraction=0.046)
        fig.tight_layout()
        fig.savefig(task_out / "hr_stem_strain_map.png")
        plt.close(fig)

    out_csv = task_out / "hr_stem_strain_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w_csv = csv.DictWriter(
            f, fieldnames=["fitted_atoms", "eps_xx_min_pct", "eps_xx_max_pct", "eps_yy_max_pct", "omega_max_deg"]
        )
        w_csv.writeheader()
        w_csv.writerow(
            {
                "fitted_atoms": len(atoms_xy),
                "eps_xx_min_pct": round(float(np.min(eps_xx_pct)), 3),
                "eps_xx_max_pct": round(float(np.max(eps_xx_pct)), 3),
                "eps_yy_max_pct": round(float(np.max(np.abs(eps_yy_pct))), 3),
                "omega_max_deg": round(float(np.max(np.abs(omega_deg))), 3),
            }
        )

    if progress_callback:
        progress_callback(3, 3, "HR-STEM 응력 매핑 완료")
    return out_csv


TASK_MAP = {
    "1위: 다중 나노시트 치수/거칠기 일괄 계측": "metrology",
    "2위: GDS 설계 단면 - TEM 정합 및 바이어스": "gds_bias",
    "3위: PCA/NMF 저선량 EDS/EELS 복원": "lowdose_si",
    "4위: HR-STEM 채널 응력/격자 뒤틀림": "hr_stem_strain",
}


class FoundryPostProcApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Foundry STEM/TEM Post-Processing Suite")
        self.geometry("760x620")
        self.resizable(False, False)

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        self.configure(fg_color="#ffffff")

        self.current_step = 0
        self.pages: List[ctk.CTkFrame] = []
        self.last_output_path: Optional[Path] = None

        self._build_all_pages()
        self._show_page(0)

    def _make_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        self.pages.append(page)
        return page

    def _step_center(self, page: ctk.CTkFrame, step_label: str, title_text: str) -> ctk.CTkFrame:
        wrapper = ctk.CTkFrame(page, fg_color="transparent")
        wrapper.place(relx=0.5, rely=0.38, anchor="center")
        ctk.CTkLabel(
            wrapper,
            text=f"{step_label}   {title_text}",
            font=("", 34, "bold"),
            text_color="#1f6feb",
        ).pack(pady=(0, 18))
        return wrapper

    def _show_page(self, index: int) -> None:
        for p in self.pages:
            p.pack_forget()
        self.pages[index].pack(fill="both", expand=True)
        self.current_step = index

    def _nav_buttons(self, page: ctk.CTkFrame, next_text: str = "다음 ->", show_back: bool = True) -> None:
        nav = ctk.CTkFrame(page, fg_color="transparent")
        nav.pack(side="bottom", pady=65)
        if show_back:
            ctk.CTkButton(
                nav,
                text="<- 이전",
                width=110,
                font=("", 18, "bold"),
                fg_color="#6c757d",
                hover_color="#5a6268",
                command=self._go_back,
            ).pack(side="left", padx=10)
        ctk.CTkButton(
            nav,
            text=next_text,
            width=140,
            font=("", 18, "bold"),
            command=self._go_next,
        ).pack(side="left", padx=10)

    def _build_all_pages(self) -> None:
        page0 = self._make_page()
        ctk.CTkLabel(page0, text="Foundry STEM/TEM Post-Processing", font=("", 34, "bold"), text_color="#111827").pack(
            pady=(130, 8)
        )
        ctk.CTkLabel(
            page0,
            text="1위 일괄 계측 · 2위 GDS 정합 · 3위 PCA/NMF 복원 · 4위 HR-STEM 응력",
            font=("", 16, "bold"),
            text_color="#4b5563",
        ).pack(pady=(0, 20))
        ctk.CTkButton(
            page0,
            text="▶  시작하기",
            width=220,
            height=52,
            font=("", 24, "bold"),
            command=lambda: self._show_page(1),
        ).pack(pady=30)

        page1 = self._make_page()
        c1 = self._step_center(page1, "Step 1", "분석 과제 선택")
        self.task_combo = ctk.CTkComboBox(
            c1,
            values=list(TASK_MAP.keys()),
            width=480,
            height=38,
            font=("", 15),
        )
        self.task_combo.set(list(TASK_MAP.keys())[0])
        self.task_combo.pack(pady=10)
        ctk.CTkLabel(
            c1,
            text="우선순위 순으로 4개 후처리 파이프라인 중 하나를 선택하세요.",
            font=("", 13),
            text_color="#6b7280",
        ).pack(pady=(4, 0))
        self._nav_buttons(page1)

        page2 = self._make_page()
        c2 = self._step_center(page2, "Step 2", "입력 데이터 선택")
        row_in = ctk.CTkFrame(c2, fg_color="transparent")
        row_in.pack(fill="x", pady=6)
        self.input_entry = ctk.CTkEntry(
            row_in,
            placeholder_text="비워두면 내장 합성 샘플로 자동 테스트 실행",
            placeholder_text_color="#6b7280",
            width=360,
        )
        self.input_entry.pack(side="left", padx=(0, 8))
        ctk.CTkButton(row_in, text="파일 선택", width=95, command=self._browse_input_file).pack(side="left", padx=(0, 6))
        ctk.CTkButton(row_in, text="폴더 선택", width=95, command=self._browse_input_dir).pack(side="left")

        row_aux = ctk.CTkFrame(c2, fg_color="transparent")
        row_aux.pack(fill="x", pady=6)
        self.aux_entry = ctk.CTkEntry(
            row_aux,
            placeholder_text="(2위 GDS 과제용) 설계 마스크 이미지 경로 (선택)",
            placeholder_text_color="#6b7280",
            width=460,
        )
        self.aux_entry.pack(side="left", padx=(0, 8))
        ctk.CTkButton(row_aux, text="마스크 선택", width=95, command=self._browse_aux_file).pack(side="left")
        self._nav_buttons(page2)

        page3 = self._make_page()
        c3 = self._step_center(page3, "Step 3", "스케일 및 파라미터")
        ctk.CTkLabel(c3, text="기본 픽셀 스케일 (nm/px, 메타데이터 없을 때 사용):", font=("", 14)).pack(anchor="w")
        self.scale_entry = ctk.CTkEntry(c3, width=460)
        self.scale_entry.insert(0, "0.05")
        self.scale_entry.pack(pady=(4, 12))

        ctk.CTkLabel(c3, text="상세 파라미터 (격자상수 a0 nm / NMF 성분 수):", font=("", 14)).pack(anchor="w")
        self.param_entry = ctk.CTkEntry(c3, width=460)
        self.param_entry.insert(0, "a0=0.384, nmf_k=3")
        self.param_entry.pack(pady=(4, 0))
        self._nav_buttons(page3)

        page4 = self._make_page()
        c4 = self._step_center(page4, "Step 4", "출력 경로 및 실행")
        row_out = ctk.CTkFrame(c4, fg_color="transparent")
        row_out.pack(fill="x", pady=6)
        self.out_entry = ctk.CTkEntry(row_out, width=460)
        self.out_entry.insert(0, str(Path.cwd() / "outputs"))
        self.out_entry.pack(side="left", padx=(0, 8))
        ctk.CTkButton(row_out, text="출력 폴더", width=95, command=self._browse_out_dir).pack(side="left")
        self._nav_buttons(page4, next_text="▶ 실행")

        page5 = self._make_page()
        c5 = self._step_center(page5, "Step 5", "분석 완료")
        self.result_label = ctk.CTkLabel(
            c5,
            text="결과 파일이 생성되었습니다.",
            font=("", 16),
            text_color="#111827",
            wraplength=540,
            justify="center",
        )
        self.result_label.pack(pady=10)

        end_row = ctk.CTkFrame(page5, fg_color="transparent")
        end_row.pack(pady=20)
        ctk.CTkButton(
            end_row,
            text="처음으로",
            width=130,
            height=44,
            font=("", 18, "bold"),
            fg_color="#00bee0",
            hover_color="#00a5c4",
            command=self._restart,
        ).pack(side="left", padx=12)
        ctk.CTkButton(
            end_row,
            text="종료",
            width=130,
            height=44,
            font=("", 18, "bold"),
            fg_color="#2e52a0",
            hover_color="#233f7c",
            command=self.destroy,
        ).pack(side="left", padx=12)

    def _go_back(self) -> None:
        if self.current_step > 0:
            self._show_page(self.current_step - 1)

    def _go_next(self) -> None:
        step = self.current_step
        if step in (1, 2):
            self._show_page(step + 1)
            return

        if step == 3:
            try:
                sc = float(self.scale_entry.get().strip())
                if sc <= 0:
                    raise ValueError()
            except ValueError:
                messagebox.showwarning("입력 오류", "유효한 양수 픽셀 스케일(nm/px)을 입력하세요.")
                return
            self._show_page(4)
            return

        if step == 4:
            self._start_pipeline_execution()

    def _parse_params(self) -> Tuple[float, int]:
        a0_val = 0.384
        nmf_k = 3
        raw = self.param_entry.get().strip()
        for part in re.split(r"[,;]", raw):
            if "=" in part:
                k, v = [x.strip().lower() for x in part.split("=", 1)]
                try:
                    if k in ("a0", "a0_nm", "lattice"):
                        a0_val = float(v)
                    elif k in ("nmf_k", "nmf", "k"):
                        nmf_k = int(float(v))
                except ValueError:
                    pass
        return a0_val, max(2, nmf_k)

    def _start_pipeline_execution(self) -> None:
        task_key = TASK_MAP.get(self.task_combo.get(), "metrology")
        in_str = self.input_entry.get().strip()
        aux_str = self.aux_entry.get().strip()
        out_str = self.out_entry.get().strip() or str(Path.cwd() / "outputs")
        scale_nm = float(self.scale_entry.get().strip())
        a0_nm, nmf_k = self._parse_params()

        in_path = Path(in_str) if in_str else None
        aux_path = Path(aux_str) if aux_str else None
        out_dir = Path(out_str)

        self._show_progress_bar()

        def worker() -> None:
            try:
                if task_key == "metrology":
                    res_path = execute_task_1_metrology(in_path, out_dir, scale_nm, self._update_progress)
                elif task_key == "gds_bias":
                    res_path = execute_task_2_gds_bias(in_path, aux_path, out_dir, scale_nm, self._update_progress)
                elif task_key == "lowdose_si":
                    res_path = execute_task_3_lowdose_si(in_path, out_dir, nmf_k, self._update_progress)
                else:
                    res_path = execute_task_4_hr_stem_strain(in_path, out_dir, scale_nm, a0_nm, self._update_progress)
                self.after(0, lambda: self._on_done(res_path))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda: self._on_error(err_msg))

        threading.Thread(target=worker, daemon=True).start()

    def _show_progress_bar(self) -> None:
        self._hide_progress_bar()
        page = self.pages[self.current_step]
        self.progress_frame = ctk.CTkFrame(page, fg_color="transparent")
        self.progress_frame.place(relx=0.5, rely=0.68, anchor="center")

        self.progress_label = ctk.CTkLabel(self.progress_frame, text="실행 준비 중...", font=("", 14))
        self.progress_label.pack(pady=(0, 6))

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame, width=420, height=18, progress_color="#1f6feb")
        self.progress_bar.pack()
        self.progress_bar.set(0.0)

        self.percent_label = ctk.CTkLabel(self.progress_frame, text="0%", font=("", 12), text_color="#6b7280")
        self.percent_label.pack(pady=(4, 0))

    def _hide_progress_bar(self) -> None:
        if hasattr(self, "progress_frame") and self.progress_frame.winfo_exists():
            self.progress_frame.destroy()

    def _update_progress(self, current: int, total: int, message: str = "") -> None:
        ratio = current / total if total > 0 else 0.0

        def apply_ui() -> None:
            if hasattr(self, "progress_bar") and self.progress_bar.winfo_exists():
                self.progress_bar.set(ratio)
                self.percent_label.configure(text=f"{int(ratio * 100)}% ({current}/{total})")
                if message:
                    self.progress_label.configure(text=message)

        self.after(0, apply_ui)

    def _on_done(self, res_path: Path) -> None:
        self._hide_progress_bar()
        self.last_output_path = res_path
        self.result_label.configure(text=f"완료되었습니다.\n저장 경로:\n{res_path}")
        self._show_page(5)

    def _on_error(self, err_msg: str) -> None:
        self._hide_progress_bar()
        messagebox.showerror("실행 오류", err_msg)

    def _restart(self) -> None:
        self.input_entry.delete(0, "end")
        self.aux_entry.delete(0, "end")
        self._show_page(0)

    def _browse_input_file(self) -> None:
        p = filedialog.askopenfilename(
            title="데이터 파일 선택",
            filetypes=[("STEM/TEM files", "*.emd *.ser *.mrc *.tif *.tiff"), ("All files", "*.*")],
        )
        if p:
            self.input_entry.delete(0, "end")
            self.input_entry.insert(0, p)

    def _browse_input_dir(self) -> None:
        d = filedialog.askdirectory(title="이미지 배치 폴더 선택")
        if d:
            self.input_entry.delete(0, "end")
            self.input_entry.insert(0, d)

    def _browse_aux_file(self) -> None:
        p = filedialog.askopenfilename(
            title="설계 마스크 이미지 선택",
            filetypes=[("Image files", "*.png *.tif *.tiff *.bmp"), ("All files", "*.*")],
        )
        if p:
            self.aux_entry.delete(0, "end")
            self.aux_entry.insert(0, p)

    def _browse_out_dir(self) -> None:
        d = filedialog.askdirectory(title="출력 폴더 선택")
        if d:
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, d)


if __name__ == "__main__":
    app = FoundryPostProcApp()
    app.mainloop()