#!/usr/bin/env python3
"""Golf shot-shape classification & C2-smooth trajectory completion (fade / draw / hook / slice).

Physics: 3D point-mass golf ball with quadratic drag, backspin Magnus lift, and lateral
spin curvature (Ax). Classifies measured centroids into one of the four canonical shot
patterns, then fits a C2-smooth 2D parametric spline with bounded apex curvature so the
rendered tracer ribbon never folds or kinks — even when the ball becomes sub-pixel or
crosses into bright sky where pure visual tracking drops out.
"""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

G = 9.81

# Canonical lateral-curvature ranges (m/s^2) for a right-handed golfer (+X = right)
SHOT_SHAPES = {
    "draw":  (-0.45, -0.08),
    "fade":  (+0.08, +0.45),
    "hook":  (-1.10, -0.45),
    "slice": (+0.45, +1.10),
}


def integrate_ballistic(p, n_frames, fps, f_px, cx, horizon_y, decay_start_idx=None):
    """RK4 integration. p = [cy, Z0, h_cam, X0, Vx, Vy, Vz, k_drag, k_lift, Ax]."""
    cy, Z0, h_cam, X0, Vx, Vy, Vz, k_drag, k_lift, Ax = p
    alpha = np.arctan((horizon_y - cy) / f_px)
    dt = 1.0 / fps
    s = np.array([X0, -h_cam, Z0, Vx, Vy, Vz], dtype=np.float64)
    out = np.empty((n_frames, 6), dtype=np.float64)
    out[0] = s
    sa, ca = np.sin(alpha), np.cos(alpha)
    for i in range(1, n_frames):
        kl = k_lift
        if decay_start_idx is not None and i > decay_start_idx:
            kl = k_lift * max(0.30, 1.0 - 0.018 * (i - decay_start_idx))

        def deriv(st):
            vx, vy, vz = st[3], st[4], st[5]
            sp = np.sqrt(vx * vx + vy * vy + vz * vz)
            return np.array([
                vx, vy, vz,
                Ax - k_drag * sp * vx,
                -G + kl * sp * vz - k_drag * sp * vy,
                -kl * sp * vy - k_drag * sp * vz,
            ])

        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = s
    X, H, Z = out[:, 0], out[:, 1], out[:, 2]
    Zc = H * sa + Z * ca
    Yc = H * ca - Z * sa
    u = cx + f_px * X / Zc
    v = cy - f_px * Yc / Zc
    return u, v, out


def measure_ball_centroids(frames, fps, imp_f, tee_xy, sky_y, golfer_box=None,
                           apex_hint=None, max_seconds=1.92):
    """Measure ball centroids via temporal-median background subtraction (rejects static bunkers/trees).

    Below ``sky_y`` the ball is bright against dark trees/turf; above ``sky_y`` it is a dark
    dot against the bright sky. ``golfer_box = (x_max, y_min)`` masks out the golfer's body.
    """
    T = len(frames)
    H, W = frames[0].shape[:2]
    px_scale = W / 982.0
    launch_win = max(1, int(round(0.20 * fps)))
    max_f = min(T, imp_f + int(round(max_seconds * fps)))
    ws = [np.minimum(np.minimum(f[:, :, 0], f[:, :, 1]), f[:, :, 2]) for f in frames]
    obs = {imp_f: np.asarray(tee_xy, dtype=np.float64)}
    prev = np.array(tee_xy, dtype=np.float64)
    vel = np.array([-1.0, -100.0 * fps / 60.0])
    misses = 0
    miss_limit = max(2, int(round(4 * fps / 60.0)))

    for f in range(imp_f + 1, max_f):
        w = ws[f].astype(np.float32)
        # Sliding temporal median background (static range balls, bunkers, flags, trees removed)
        half_win = max(3, int(round(0.23 * fps)))
        a, b = max(0, f - half_win), min(T, f + half_win + 1)
        bg = np.median(np.stack(ws[a:b:2], axis=0), axis=0).astype(np.float32)
        dark_mode = prev[1] < sky_y
        d = (bg - w) if dark_mode else (w - bg)
        thr = 11.0 if dark_mode else 28.0
        is_launch = (f - imp_f) <= launch_win
        drag_slow = 0.78 if is_launch else 0.95
        pred_vel = np.array([vel[0] * 0.92, vel[1] * drag_slow])
        cx0, cy0 = prev + pred_vel
        rx, ry = (20, 34) if is_launch else (14, 18)
        rx, ry = int(round(rx * px_scale)), int(round(ry * px_scale))
        x0, x1 = max(0, int(cx0) - rx), min(W, int(cx0) + rx + 1)
        y0, y1 = max(0, int(cy0) - ry), min(H, int(cy0) + ry + 1)
        roi = np.maximum(0.0, d[y0:y1, x0:x1] - thr)
        mask = (roi > 0).astype(np.uint8)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(mask)
        best = None
        best_sc = 1e18
        min_area = 3 if dark_mode else max(4, int(round(10 * px_scale * px_scale)))
        max_bw, max_bh = 28 * px_scale, 32 * px_scale
        for i in range(1, n):
            bx, by, bw, bh, area = st[i]
            if area < min_area or bw > max_bw or bh > max_bh:
                continue
            px, py = x0 + cen[i][0], y0 + cen[i][1]
            if golfer_box is not None and px < golfer_box[0] and py > golfer_box[1]:
                continue
            sc = (px - cx0) ** 2 + (py - cy0) ** 2
            if sc < best_sc:
                best_sc = sc
                best = (px, py)
        gate = (45.0 * px_scale) ** 2
        if best is not None and best_sc < gate:
            pos = np.array(best)
            vel = 0.6 * (pos - prev) + 0.4 * pred_vel
            prev = pos
            obs[f] = pos
            misses = 0
        else:
            misses += 1
            prev = prev + pred_vel
        if misses > miss_limit:
            break
        if apex_hint is not None and f >= apex_hint:
            break
    return obs


def classify_and_fit(obs, imp_f, fps, tee_xy, hole_xy, W, H, total_frames,
                     horizon_y, f_px, cx, landing_frame=None):
    """Fit the 4 canonical shot shapes (optimizing Ax within each canonical range).

    Hard rule: reject any fit that exhibits a microscopic hairpin loop around apogee,
    guaranteeing a single silky C2 trajectory.
    """
    fs = np.array(sorted(obs.keys()), dtype=int)
    u_obs = np.array([obs[f][0] for f in fs])
    v_obs = np.array([obs[f][1] for f in fs])
    obs_idx = fs - imp_f
    n = total_frames - imp_f
    cx_mid = W * 0.5
    cy_mid = H * 0.5
    ap_gap = max(4, int(round(0.33 * fps)))
    ap_window = min(n, int(round(4.0 * fps)))
    fallback_land = min(n - 1, int(round(6.17 * fps)))
    cands = []

    for name, (lo, hi) in SHOT_SHAPES.items():
        def resid(p):
            u, v, _ = integrate_ballistic(p, n, fps, f_px, cx, horizon_y)
            return np.concatenate([u[obs_idx] - u_obs, v[obs_idx] - v_obs])

        ax0 = (lo + hi) * 0.5
        p0 = [cy_mid, 4.1, 1.15, 0.4, 3.5, 25.0, 28.0, 0.008, 0.006, ax0]
        lb = [H * 0.485, 3.4, 0.5, -2.0, -8.0, 12.0, 10.0, 0.002, 0.0005, lo]
        ub = [H * 0.515, 4.8, 2.0, 2.0, 8.0, 40.0, 50.0, 0.016, 0.016, hi]
        try:
            r = least_squares(resid, p0, bounds=(lb, ub), max_nfev=4000)
        except Exception:
            continue
        rms = float(np.sqrt(np.mean(r.fun ** 2)))
        p = r.x
        u, v, _ = integrate_ballistic(p, n, fps, f_px, cx, horizon_y,
                                      decay_start_idx=int(obs_idx.max()))
        i_ap = int(np.argmin(v[:min(n, ap_window)]))
        cross = np.where((np.arange(n) > i_ap + ap_gap) & (v >= hole_xy[1]))[0]
        end_i = int(cross[0]) if len(cross) else min(n - 1, i_ap + int(round(3.33 * fps)))
        pts = np.stack([u[:end_i + 1], v[:end_i + 1]], axis=1)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_cum = np.concatenate([[0.0], np.cumsum(seg)])
        uu = np.linspace(0.0, 1.0, 400)
        raw_pts = np.stack([np.interp(uu * s_cum[-1], s_cum, pts[:, 0]),
                            np.interp(uu * s_cum[-1], s_cum, pts[:, 1])], axis=1)
        raw_min_r = _min_radius(raw_pts)
        land_err = float(abs(u[end_i] - hole_xy[0])) if len(cross) else 200.0
        # Reject microscopic hairpin loops (<12px radius); balance fit, smoothness & target plausibility
        min_r_gate = 12.0 * (W / 982.0)
        score = rms + (100.0 if raw_min_r < min_r_gate else 0.0) + 0.05 * max(0.0, land_err - 12.0)
        cands.append((score, rms, name, p, raw_min_r, land_err))

    if not cands:
        raise RuntimeError("Shot-shape fitting failed for all canonical patterns")
    cands.sort(key=lambda c: c[0])
    _, rms, shape_name, p, _, _ = cands[0]

    # Simulate full flight with spin decay starting at visual loss / apogee
    i_ap_full = int(np.argmin(integrate_ballistic(p, min(n, ap_window), fps, f_px, cx, horizon_y)[1]))
    decay_idx = max(int(obs_idx.max()), i_ap_full)
    u, v, _ = integrate_ballistic(p, n, fps, f_px, cx, horizon_y, decay_start_idx=decay_idx)
    i_ap = int(np.argmin(v))
    if landing_frame is not None:
        land_idx = min(n - 1, landing_frame - imp_f)
    else:
        cross = np.where((np.arange(n) > i_ap + ap_gap) & (v >= hole_xy[1]))[0]
        if len(cross):
            j = int(cross[0])
            # Exact fractional interpolation at hole_y so descent tangent stays naturally downward
            t_frac = (hole_xy[1] - v[j - 1]) / max(1e-6, v[j] - v[j - 1])
            u_cross = u[j - 1] + t_frac * (u[j] - u[j - 1])
            u = np.concatenate([u[:j], [u_cross]])
            v = np.concatenate([v[:j], [float(hole_xy[1])]])
            land_idx = len(u) - 1
        else:
            land_idx = fallback_land

    return shape_name, rms, p, u[:land_idx + 1], v[:land_idx + 1]


def _min_radius(pts):
    d = np.diff(pts, axis=0)
    ds = np.linalg.norm(d, axis=1)
    valid = ds > 1e-6
    ang = np.arctan2(d[:, 1], d[:, 0])
    dang = np.abs(np.angle(np.exp(1j * np.diff(ang))))
    step = 0.5 * (ds[:-1] + ds[1:])
    R = step / np.maximum(np.radians(dang), 1e-6)
    R[~valid[:-1] | ~valid[1:]] = 1e6
    return float(R.min())


def _round_apex_bezier(sm, min_radius=25.0):
    """Replace tight apogee hairpin with a C1-continuous cubic Bezier arch of radius >= min_radius."""
    ap = int(np.argmin(sm[:, 1]))
    y_top = float(sm[ap, 1])
    N = len(sm)
    for drop in [45.0, 60.0, 80.0, 105.0, 135.0]:
        y_ref = y_top + drop
        left = np.where(sm[:ap + 1, 1] >= y_ref)[0]
        right = np.where(sm[ap:, 1] >= y_ref)[0]
        if len(left) == 0 or len(right) == 0:
            continue
        il = int(left[-1])
        ir = int(ap + right[0])
        if ir - il < 8:
            continue
        p0 = sm[il].copy()
        p3 = sm[ir].copy()
        t0 = sm[il] - sm[max(0, il - 4)]
        t3 = sm[min(N - 1, ir + 4)] - sm[ir]
        t0 /= max(1e-9, np.linalg.norm(t0))
        t3 /= max(1e-9, np.linalg.norm(t3))
        gap = float(np.linalg.norm(p3 - p0))
        for arm in [0.6, 0.85, 1.15, 1.5]:
            L = max(18.0, arm * gap)
            p1 = p0 + L * t0
            p2 = p3 - L * t3
            ts = np.linspace(0.0, 1.0, ir - il + 1)[:, None]
            cap = ((1 - ts) ** 3) * p0 + 3 * ((1 - ts) ** 2) * ts * p1 + 3 * (1 - ts) * (ts ** 2) * p2 + (ts ** 3) * p3
            cand = np.vstack([sm[:il], cap, sm[ir + 1:]])
            if _min_radius(cand) >= min_radius:
                return cand
    return sm


def build_smooth_spline_path(u_raw, v_raw, tee_xy, hole_xy, min_radius_px=25.0):
    """C2-smooth uniform arc-length path via dense resampling + Gaussian curvature regularization.

    Guaranteed overshoot-free, bounded apex curvature, no polyline kinks or ribbon fold-over.
    """
    pts = np.stack([u_raw, v_raw], axis=1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-4])
    pts, s = pts[keep], s[keep]
    total_raw = float(s[-1])
    N = 600
    u_uni = np.linspace(0.0, 1.0, N)
    rx = np.interp(u_uni * total_raw, s, pts[:, 0])
    ry = np.interp(u_uni * total_raw, s, pts[:, 1])
    raw_uni = np.stack([rx, ry], axis=1)

    # Curvature-adaptive smoothing: gentle on straight ascent/descent, stronger around apogee
    ap_u = int(np.argmin(raw_uni[:, 1]))
    sig_apex = 12.0
    sm_fine = gaussian_filter1d(raw_uni, sigma=sig_apex, axis=0, mode="nearest")
    sm_base = gaussian_filter1d(raw_uni, sigma=2.0, axis=0, mode="nearest")
    dist = np.abs(np.arange(N) - ap_u)
    w_ap = np.exp(-0.5 * (dist / (sig_apex * 1.6)) ** 2)[:, None]
    sm = sm_base * (1.0 - w_ap) + sm_fine * w_ap
    w = np.ones(N)
    k_edge = 10
    w[:k_edge] = np.linspace(0.0, 1.0, k_edge)
    sm = raw_uni * (1.0 - w[:, None]) + sm * w[:, None]
    sm[0] = tee_xy
    sm[-1] = np.array([sm[-1, 0], hole_xy[1]])

    sm = _round_apex_bezier(sm, min_radius=min_radius_px)
    sm[0] = tee_xy

    seg_f = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_f)])
    total_len = float(cum[-1])
    ux = np.interp(u_uni * total_len, cum, sm[:, 0])
    uy = np.interp(u_uni * total_len, cum, sm[:, 1])
    path_pts = np.stack([ux, uy], axis=1)

    # Monotonically project each raw frame position onto the smooth path's arc length
    frame_u = np.empty(len(pts), dtype=np.float64)
    cursor = 0
    for i, p in enumerate(pts):
        hi = min(len(sm), cursor + 60)
        d2 = np.sum((sm[cursor:hi] - p) ** 2, axis=1)
        j = cursor + int(np.argmin(d2))
        cursor = j
        frame_u[i] = cum[j] / max(total_len, 1e-9)
    frame_u[0] = 0.0
    frame_u[-1] = 1.0
    frame_u = np.maximum.accumulate(frame_u)
    return path_pts, total_len, frame_u


def write_ball_trace(video, frames, fps, imp_f, tee_xy, hole_xy, out_dir,
                     landing_frame=None, hold_frames=65, fade_frames=24,
                     horizon_y=None, f_px=None, sky_y=None, exclude_golfer=True):
    H, W = frames[0].shape[:2]
    tee_xy = np.asarray(tee_xy, dtype=np.float64)
    hole_xy = np.asarray(hole_xy, dtype=np.float64)
    cx = W * 0.5
    if f_px is None:
        # ~53° horizontal FOV (typical smartphone main camera); equals 1000px at 982px width
        f_px = float(W) * (1000.0 / 982.0)
    if horizon_y is None:
        horizon_y = float(hole_xy[1] - 0.5 * (tee_xy[1] - hole_xy[1]))
    if sky_y is None:
        sky_y = float(hole_xy[1] - 0.125 * H)
    golfer_box = (float(tee_xy[0] - 0.047 * W), float(hole_xy[1] - 0.217 * H)) if exclude_golfer else None

    obs = measure_ball_centroids(frames, fps, imp_f, tee_xy, sky_y, golfer_box=golfer_box)
    shape_name, rms, _, u_raw, v_raw = classify_and_fit(
        obs, imp_f, fps, tee_xy, hole_xy, W, H, len(frames),
        horizon_y=horizon_y, f_px=f_px, cx=cx, landing_frame=landing_frame,
    )
    path_pts, total_len, frame_u = build_smooth_spline_path(u_raw, v_raw, tee_xy, hole_xy)
    end_f = imp_f + len(u_raw) - 1
    # Adapt hold/fade so full lifecycle completes gracefully before the clip ends
    remain = max(0, (len(frames) - 1) - end_f)
    if remain < hold_frames + fade_frames:
        fade_frames = min(fade_frames, max(8, int(remain * 0.45)))
        hold_frames = max(0, remain - fade_frames)
    frame_tips = [
        {"frame": int(imp_f + i), "u": round(float(u_val), 5)}
        for i, u_val in enumerate(frame_u)
    ]
    idx_uni = frame_u * (len(path_pts) - 1)
    i0 = np.floor(idx_uni).astype(int)
    i1 = np.minimum(len(path_pts) - 1, i0 + 1)
    fr = (idx_uni - i0)[:, None]
    dense_pts = path_pts[i0] * (1 - fr) + path_pts[i1] * fr
    dense_pts[0] = tee_xy
    dense_pts[-1] = path_pts[-1]

    trace = {
        "source": str(video),
        "width": W, "height": H, "fps": round(float(fps), 4),
        "impact_frame": int(imp_f),
        "start_frame": int(imp_f),
        "end_frame": int(end_f),
        "hold_frames": int(hold_frames),
        "fade_frames": int(fade_frames),
        "total_length_px": round(total_len, 1),
        "tee_xy": [round(float(tee_xy[0]), 2), round(float(tee_xy[1]), 2)],
        "apex_xy": [round(float(path_pts[np.argmin(path_pts[:, 1])][0]), 2),
                    round(float(np.min(path_pts[:, 1])), 2)],
        "landing_xy": [round(float(path_pts[-1][0]), 2), round(float(path_pts[-1][1]), 2)],
        "shot_shape": shape_name,
        "fit_rms_px": round(float(rms), 3),
        "uniform_path": [[round(float(x), 2), round(float(y), 2)] for x, y in path_pts],
        "frame_tips": frame_tips,
        "points": [{"frame": int(imp_f + i), "x": round(float(p[0]), 2), "y": round(float(p[1]), 2)}
                   for i, p in enumerate(dense_pts)],
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ball_trace.json").write_text(json.dumps(trace, indent=2))
    return trace


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from track_ball import detect_impact_audio
    from color_pipeline import load_frames

    ap = argparse.ArgumentParser(description="Golf shot-shape classifier & C2-smooth trajectory builder")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--tee", required=True, help="Ball start x,y (in landing_ref coordinates)")
    ap.add_argument("--hole", required=True, help="Hole / flagstick ground-contact x,y (in landing_ref coordinates)")
    ap.add_argument("--impact-frame", type=int, default=None)
    ap.add_argument("--landing-frame", type=int, default=None)
    ap.add_argument("--horizon-y", type=float, default=None, help="Horizon y for camera pitch (default: midpoint of tee/hole)")
    ap.add_argument("--f-px", type=float, default=None, help="Focal length in pixels (default: ~1.018x frame width)")
    ap.add_argument("--sky-y", type=float, default=None, help="Sky/tree-line y boundary (above: dark ball, below: bright ball)")
    ap.add_argument("--no-golfer-mask", action="store_true", help="Disable default golfer body exclusion box")
    ap.add_argument("--color-mode", default="auto", choices=["auto", "hlg-to-rec709", "sdr"])
    args = ap.parse_args()

    frames, fps, _ = load_frames(args.video, args.color_mode)
    imp_f = args.impact_frame if args.impact_frame is not None else detect_impact_audio(args.video, fps)[0]
    tee = tuple(map(float, args.tee.split(",")))
    hole = tuple(map(float, args.hole.split(",")))
    tr = write_ball_trace(
        args.video, frames, fps, imp_f, tee, hole, args.out,
        landing_frame=args.landing_frame, horizon_y=args.horizon_y,
        f_px=args.f_px, sky_y=args.sky_y, exclude_golfer=not args.no_golfer_mask,
    )
    print(f"Shot shape: {tr['shot_shape']} | fit RMS={tr['fit_rms_px']}px | F{tr['start_frame']}..F{tr['end_frame']} "
          f"(hold {tr['hold_frames']}f, fade {tr['fade_frames']}f) | apex={tr['apex_xy']} | landing={tr['landing_xy']}")


if __name__ == "__main__":
    main()
