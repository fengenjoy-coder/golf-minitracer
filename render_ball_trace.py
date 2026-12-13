#!/usr/bin/env python3
"""PGA / ESPN 风格锥形渐变球飞行追踪线渲染器（含地面透视投影 + 全时段世界锁定）
读取 track_ball.py 生成的 ball_trace.json，输出:
  1. 叠加原片的 MP4 成片 (带原声)
  2. 可选 ProRes 4444 透明通道 MOV (供 DaVinci Resolve V2 轨道)
  3. 关键帧 PNG 静帧
用法:
  python -I render_ball_trace.py <video> <ball_trace.json> -o <out_dir> [--alpha-mov]
"""
import argparse, json, subprocess
from pathlib import Path
import cv2
import numpy as np

# PGA / ESPN 直播蓝 (RGB)
C_BASE = np.array([26, 92, 170], dtype=np.float32)    # #1A5CAA 根部皇家蓝
C_MID  = np.array([46, 123, 214], dtype=np.float32)   # #2E7BD6 中段钴蓝
C_TIP  = np.array([130, 175, 220], dtype=np.float32)  # #82AFDC 远端浅钴蓝
SHADOW_TINT = np.array([0.10, 0.22, 0.36], dtype=np.float32)  # 投影冷蓝环境光色

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def alpha_at(u):
    """随距离增加透明度逐渐降低：球座 0.96 -> 落点 0.40"""
    return 0.96 - 0.56 * np.clip(u, 0.0, 1.0)

def build_ribbon(path_pts, u_tip, w_base, min_w=1.6, taper=0.75, tip_round=0.10):
    """根据弧长路径与生长进度 u_tip，生成由粗到细、颜色与透明度渐变的丝带"""
    pts = np.asarray(path_pts, dtype=np.float64)
    N = len(pts)
    if u_tip <= 0.002:
        return None
    u_all = np.linspace(0, 1, N)
    idx = max(2, min(N, int(np.searchsorted(u_all, u_tip)) + 1))
    sub = pts[:idx].copy()
    if idx < N:
        t = (u_tip - u_all[idx - 1]) / (u_all[idx] - u_all[idx - 1] + 1e-9)
        sub[-1] = pts[idx - 1] + (pts[idx] - pts[idx - 1]) * t
        u_sub = np.concatenate([u_all[:idx - 1], [u_tip]])
    else:
        u_sub = u_all[:idx]

    tang = np.gradient(sub, axis=0)
    tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    # 宽度：主体随距离逐渐变细 + 前端椭圆收尖 + 根部淡入
    body = w_base * (1.0 - taper * u_sub)
    tz = tip_round * max(u_tip, 0.05)
    dist_tip = np.maximum(0.0, u_tip - u_sub)
    tip_factor = np.sqrt(np.clip(1.0 - np.power(1.0 - np.minimum(1.0, dist_tip / tz), 2.0), 0.0, 1.0))
    base_fade = smoothstep(0.0, 0.025 * max(u_tip, 0.05), u_sub)
    w = np.maximum(body * tip_factor * base_fade, min_w * tip_factor * base_fade)

    half = (w * 0.5)[:, None]
    left, right = sub + nrm * half, sub - nrm * half
    rel = u_sub / max(u_tip, 1e-6)
    alpha = alpha_at(u_sub) * smoothstep(0.0, 0.02, rel)

    col = np.empty((len(rel), 3), dtype=np.float32)
    for c in range(3):
        col[:, c] = np.where(
            rel < 0.85,
            C_BASE[c] + (C_MID[c] - C_BASE[c]) * (rel / 0.85),
            C_MID[c] + (C_TIP[c] - C_MID[c]) * ((rel - 0.85) / 0.15),
        )
    return left, right, col, alpha

def pin_path_endpoints(path_pts, tee_xy, hole_xy, frac=0.06, exited_top=False, w_base=17.25):
    """钉扎路径端点：
    - 画面内落地：起点=球位，终点=球洞触地点；
    - 过顶出画：仅钉扎起点，末端沿出射切线延伸至画面顶边之外，避免边框折钩与圆头。
    """
    pts = np.asarray(path_pts, dtype=np.float64).copy()
    N = len(pts)
    k = max(2, int(N * frac))
    tee = np.asarray(tee_xy, dtype=np.float64)
    for i in range(k):
        w = 1.0 - smoothstep(0.0, 1.0, i / k)
        pts[i] = pts[i] * (1.0 - w) + tee * w
    pts[0] = tee
    if exited_top:
        # 用最后 8 个有效点的平均方向外推出画面顶边（y = -2*w_base）
        m = min(8, N - 1)
        p_a, p_b = pts[-1 - m], pts[-1]
        direction = p_b - p_a
        if direction[1] >= -1e-3:
            direction = np.array([0.0, -1.0])
        direction /= (np.linalg.norm(direction) + 1e-9)
        target_y = -2.0 * w_base
        dist = max(0.0, (target_y - p_b[1]) / min(-1e-3, direction[1]))
        ext_tip = p_b + direction * dist
        for i in range(m + 1):
            t = i / m
            pts[N - 1 - m + i] = p_a + (ext_tip - p_a) * t
        pts[-1] = ext_tip
    else:
        hole = np.asarray(hole_xy, dtype=np.float64)
        for i in range(k):
            w = 1.0 - smoothstep(0.0, 1.0, i / k)
            j = N - 1 - i
            pts[j] = pts[j] * (1.0 - w) + hole * w
        pts[-1] = hole
    return pts

def compute_ground_projection(path_pts, apex_u, tee_xy, hole_xy, W, H, horizon_y=None, s_apex=0.45, exited_top=False):
    """紧贴地面的单调透视投影：与飞行路径索引 1:1 对齐（不独立重采样）。
    画面内落地时终点=球洞触地点；过顶出画时终点=出画点正下方的球道/果岭前沿。
    """
    from scipy.ndimage import gaussian_filter1d
    pts = np.asarray(path_pts, dtype=np.float64)
    tee = np.asarray(tee_xy, dtype=np.float64)
    hole = np.asarray(hole_xy, dtype=np.float64)
    apex_idx = int(round(apex_u * (len(pts) - 1)))
    y_tee, y_hole = tee[1], hole[1]

    if horizon_y is None:
        horizon_y = y_hole - 0.115 * (y_tee - y_hole)
    y_h = float(horizon_y)
    R = (y_tee - y_h) / max(1.0, (y_hole - y_h))

    y_b = pts[:, 1]
    y_gnd = np.empty_like(y_b)
    if exited_top:
        # 出画点近似位于弹道顶点（垂直速度近零），对应水平进度约 0.55
        y_end = min(-1.0, y_b[-1])
        y_gnd_end = y_h + (y_tee - y_h) / (1.0 + (R - 1.0) * 0.55)
        t_up = np.clip((y_b - y_end) / max(1.0, y_tee - y_end), 0.0, 1.0)
        y_gnd[:] = y_gnd_end + (y_tee - y_gnd_end) * np.power(t_up, 1.4)
    else:
        y_apex = pts[apex_idx, 1]
        y_gnd_apex = y_h + (y_tee - y_h) / (1.0 + (R - 1.0) * s_apex)
        up = np.arange(len(pts)) <= apex_idx
        t_up = np.clip((y_b[up] - y_apex) / max(1.0, y_tee - y_apex), 0.0, 1.0)
        y_gnd[up] = y_gnd_apex + (y_tee - y_gnd_apex) * np.power(t_up, 1.4)
        dn = ~up
        t_dn = np.clip((y_b[dn] - y_apex) / max(1.0, y_hole - y_apex), 0.0, 1.0)
        y_gnd[dn] = y_gnd_apex + (y_hole - y_gnd_apex) * np.power(t_dn, 1.4)

    # 同一深度 Z 下，垂直 3D 投影朝地底灭点汇聚（保持与 pts[i] 严格同索引）
    x_nadir, y_nadir = W * 0.5, H * 2.4
    x_gnd = pts[:, 0] + (x_nadir - pts[:, 0]) * (y_gnd - pts[:, 1]) / np.maximum(1.0, y_nadir - pts[:, 1])

    gx = gaussian_filter1d(x_gnd, sigma=2.0, mode="nearest")
    gy = gaussian_filter1d(y_gnd, sigma=2.0, mode="nearest")
    gnd_pts = np.stack([gx, gy], axis=1)
    gnd_pts[0] = tee
    if not exited_top:
        gnd_pts[-1] = hole
    return gnd_pts, y_h

def build_anchor_camera_track(frames, end_f, tee_ref, hole_ref, start_f=0):
    """持续刚性物体参考系双向追踪（start_f .. T-1，统一映射到 end_f 参考系）：
    1) 在参考帧 end_f 选取静态树干/草地/球座与洞口周围的高对比刚性特征（排除球手、树叶与旗面）；
    2) 从 end_f 同时向后追踪至 start_f、向前追踪至 T-1，持续追踪同一批物理点（正反向误差>0.5px 才淘汰）；
    3) 球座与洞口特征 3 倍加权 + 确定性 LMEDS 拟合 4DOF 相似变换（无随机 RANSAC 抖动）；
    4) 双锚点残差校正 + 17帧三次 Savitzky-Golay 低通，输出丝滑无抽动的 zoom/pan 矩阵。
    """
    from scipy.signal import savgol_filter
    T = len(frames)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    H, W = grays[0].shape
    start_f = max(0, min(int(start_f), end_f))
    out = {end_f: np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)}

    A_ref = np.array(tee_ref, dtype=np.float64)
    B_ref = np.array(hole_ref, dtype=np.float64)

    # 1. 参考帧刚性区域掩码（严格限定在树干与草地，排除上方树叶）
    m = np.zeros((H, W), np.uint8)
    y_top = max(0, int(B_ref[1] - 0.135 * H))
    y_bot = min(H, int(A_ref[1] + 0.03 * H))
    m[y_top:y_bot, :] = 255
    # 排除球手区域（球座左下方及挥杆空间）
    m[int(B_ref[1] + 0.10 * H):, :int(A_ref[0] - 0.04 * W)] = 0
    m[int(B_ref[1] + 0.02 * H):, :int(A_ref[0] - 0.14 * W)] = 0
    # 排除洞口上方飘动的旗面（保留旗杆与树干）
    fx, fy = int(B_ref[0]), int(B_ref[1])
    m[max(0, fy - 105):max(0, fy - 68), max(0, fx - 28):min(W, fx + 12)] = 0

    p_base = cv2.goodFeaturesToTrack(grays[end_f], maxCorners=110, qualityLevel=0.015, minDistance=14, mask=m)
    pts_list = [p_base] if p_base is not None else []
    # 球座与洞口参照物周围加密特征
    for cx, cy in [A_ref, B_ref]:
        mm = np.zeros((H, W), np.uint8)
        ix, iy = int(cx), int(cy)
        mm[max(0, iy - 60):min(H, iy + 60), max(0, ix - 60):min(W, ix + 60)] = 255
        pe = cv2.goodFeaturesToTrack(grays[end_f], maxCorners=15, qualityLevel=0.01, minDistance=8, mask=mm)
        if pe is not None:
            pts_list.append(pe)
    if not pts_list:
        return {f: out[end_f].copy() for f in range(start_f, T)}
    p0 = np.vstack(pts_list).astype(np.float32)
    n_anchor_pts = sum(len(p) for p in pts_list[1:])
    n_total = len(p0)
    anchor_start = n_total - n_anchor_pts

    lk_rig = dict(winSize=(35, 35), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.005))
    raw_M = {end_f: np.eye(2, 3, dtype=np.float64)}

    def track_direction(f_begin, f_end, step):
        p_prev = p0.copy()
        alive = np.ones(n_total, dtype=bool)
        M_acc = np.eye(2, 3, dtype=np.float64)
        rng = range(end_f + 1, T) if step > 0 else range(end_f - 1, start_f - 1, -1)
        for f in rng:
            g_src, g_dst = (grays[f - 1], grays[f]) if step > 0 else (grays[f + 1], grays[f])
            p_next, st, _ = cv2.calcOpticalFlowPyrLK(g_src, g_dst, p_prev, None, **lk_rig)
            p_back, st2, _ = cv2.calcOpticalFlowPyrLK(g_dst, g_src, p_next, None, **lk_rig)
            fb = np.linalg.norm((p_prev - p_back).reshape(-1, 2), axis=1)
            in_b = (p_next[:, 0, 0] > 15) & (p_next[:, 0, 0] < W - 15) & (p_next[:, 0, 1] > 15) & (p_next[:, 0, 1] < H - 15)
            ok = alive & (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5) & in_b
            if ok.sum() >= 6:
                rep = np.where(np.arange(n_total) >= anchor_start, 3, 1)
                idx_rep = np.repeat(ok, rep)
                sp = np.repeat(p_prev.reshape(-1, 2), rep, axis=0)[idx_rep]
                dp = np.repeat(p_next.reshape(-1, 2), rep, axis=0)[idx_rep]
                M_step, _ = cv2.estimateAffinePartial2D(sp, dp, method=cv2.LMEDS)
                if M_step is not None:
                    M_acc = (M_step.astype(np.float64) @ np.vstack([M_acc, [0, 0, 1]]))[:2]
            p_prev = p_next
            alive = ok
            raw_M[f] = M_acc.copy()

    if end_f < T - 1:
        track_direction(end_f + 1, T - 1, +1)
    if end_f > start_f:
        track_direction(end_f - 1, start_f, -1)

    # 2. 17帧三次 Savitzky-Golay 低通：平滑 log(scale)、旋转与参考点映射位置
    fs = sorted(raw_M.keys())
    S = np.array([np.hypot(raw_M[f][0, 0], raw_M[f][1, 0]) for f in fs])
    R = np.array([np.arctan2(raw_M[f][1, 0], raw_M[f][0, 0]) for f in fs])
    ref_pt = np.array([W * 0.5, H * 0.25])
    P = np.array([raw_M[f][:, :2] @ ref_pt + raw_M[f][:, 2] for f in fs])
    win = min(17, len(fs) if len(fs) % 2 == 1 else len(fs) - 1)
    if win >= 5:
        S_s = np.exp(savgol_filter(np.log(np.maximum(S, 1e-6)), win, 3, mode="interp"))
        R_s = savgol_filter(R, win, 3, mode="interp")
        P_s = savgol_filter(P, win, 3, axis=0, mode="interp")
    else:
        S_s, R_s, P_s = S, R, P

    for i, f in enumerate(fs):
        c, sn = np.cos(R_s[i]) * S_s[i], np.sin(R_s[i]) * S_s[i]
        M = np.array([[c, -sn], [sn, c]], dtype=np.float64)
        t = P_s[i] - M @ ref_pt
        out[f] = np.hstack([M, t[:, None]])
    return out

def render_flight_roi(frame_shape, geom, global_alpha=1.0, blur_sigma=1.2, margin=32):
    """ROI 内渲染飞行蓝线（正常 alpha 混合）"""
    H, W = frame_shape[:2]
    left, right, col, alpha = geom
    all_pts = np.vstack([left, right])
    x0, x1 = max(0, int(all_pts[:, 0].min()) - margin), min(W, int(all_pts[:, 0].max()) + margin + 1)
    y0, y1 = max(0, int(all_pts[:, 1].min()) - margin), min(H, int(all_pts[:, 1].max()) + margin + 1)
    off = np.array([x0, y0])
    L, R = left - off, right - off
    h, w = y1 - y0, x1 - x0

    # 4x supersampled rasterization: sub-pixel vertex precision + zero segment seams
    SS = 4
    hi_a = np.zeros((h * SS, w * SS), dtype=np.float32)
    hi_rgb = np.zeros((h * SS, w * SS, 3), dtype=np.float32)
    for i in range(len(L) - 1):
        quad = np.round(np.array([L[i], L[i + 1], R[i + 1], R[i]]) * SS).astype(np.int32)
        a = float((alpha[i] + alpha[i + 1]) * 0.5)
        c = (col[i] + col[i + 1]) * 0.5
        cv2.fillConvexPoly(hi_a, quad, a, lineType=cv2.LINE_AA)
        # LINE_8 at 4x scale shares exact integer vertices -> no AA black seams between segments
        cv2.fillConvexPoly(hi_rgb, quad, (float(c[0]), float(c[1]), float(c[2])), lineType=cv2.LINE_8)

    acc_a = cv2.resize(hi_a, (w, h), interpolation=cv2.INTER_AREA)
    acc_rgb = cv2.resize(hi_rgb, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        k = int(blur_sigma * 4) | 1
        acc_a = cv2.GaussianBlur(acc_a, (k, k), blur_sigma)
        acc_rgb = cv2.GaussianBlur(acc_rgb, (k, k), blur_sigma)
    glow = cv2.GaussianBlur(acc_a, (0, 0), blur_sigma * 4.5) * 0.20
    out_a = np.clip(acc_a + glow * (1 - acc_a), 0, 1) * global_alpha
    gm = np.clip(glow / (out_a + 1e-6), 0, 1)[..., None]
    out_rgb = acc_rgb * (1 - gm) + (C_MID * 0.85 + C_TIP * 0.15) * gm
    return x0, y0, out_rgb, out_a

def render_shadow_roi(frame_shape, gnd_left, gnd_right, gnd_alpha, blur_sigma=0.7, margin=24):
    """ROI 内渲染地面投影线（4x 超采样亚像素边缘 + 冷蓝正片叠底，保留草皮纹理）"""
    H, W = frame_shape[:2]
    all_pts = np.vstack([gnd_left, gnd_right])
    x0, x1 = max(0, int(all_pts[:, 0].min()) - margin), min(W, int(all_pts[:, 0].max()) + margin + 1)
    y0, y1 = max(0, int(all_pts[:, 1].min()) - margin), min(H, int(all_pts[:, 1].max()) + margin + 1)
    off = np.array([x0, y0])
    L, R = gnd_left - off, gnd_right - off
    h, w = y1 - y0, x1 - x0

    SS = 4
    hi = np.zeros((h * SS, w * SS), dtype=np.float32)
    for i in range(len(L) - 1):
        quad = np.round(np.array([L[i], L[i + 1], R[i + 1], R[i]]) * SS).astype(np.int32)
        cv2.fillConvexPoly(hi, quad, float((gnd_alpha[i] + gnd_alpha[i + 1]) * 0.5), lineType=cv2.LINE_AA)
    mask = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        k = int(blur_sigma * 4) | 1
        mask = cv2.GaussianBlur(mask, (k, k), blur_sigma)
    return x0, y0, np.clip(mask, 0, 0.85)

def composite_roi(frame_bgr, ov):
    if ov is None:
        return frame_bgr
    x0, y0, ov_rgb, ov_a = ov
    h, w = ov_a.shape
    roi = frame_bgr[y0:y0 + h, x0:x0 + w]
    a = ov_a[..., None].astype(np.float32)
    base = roi[:, :, ::-1].astype(np.float32)
    out = ov_rgb * a + base * (1 - a)
    roi[:] = out[:, :, ::-1].astype(np.uint8)
    return frame_bgr

def composite_shadow(frame_bgr, sh):
    if sh is None:
        return frame_bgr
    x0, y0, sa = sh
    h, w = sa.shape
    roi_f = frame_bgr[y0:y0 + h, x0:x0 + w].astype(np.float32)
    # Multiply 混合：保留草皮纹理，阴影偏冷蓝
    factor = 1.0 - sa[..., None] * (1.0 - SHADOW_TINT[None, None, :])
    frame_bgr[y0:y0 + h, x0:x0 + w] = np.clip(roi_f * factor, 0, 255).astype(np.uint8)
    return frame_bgr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("trace")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--w-base", type=float, default=17.25, help="底部线宽(px, 原分辨率)，较初版+50%%")
    ap.add_argument("--hold-frames", type=int, default=65, help="落地后完整线条停留帧数")
    ap.add_argument("--fade-frames", type=int, default=24, help="停留后余弦减淡帧数")
    ap.add_argument("--tee", default=None, help="高尔夫球起始位置 x,y（默认取 ball_trace.json 的 tee_xy）")
    ap.add_argument("--hole", default=None, help="球洞及旗杆与地面接触点 x,y（默认取 landing_xy）")
    ap.add_argument("--horizon-y", type=float, default=None, help="手动指定地平线 y 坐标（用于地面投影）")
    ap.add_argument("--no-shadow", action="store_true", help="关闭地面投影")
    ap.add_argument("--alpha-mov", action="store_true", help="同时输出 ProRes4444 透明 MOV")
    ap.add_argument("--color-mode", default="auto", choices=["auto", "hlg-to-rec709", "sdr"],
                    help="auto: 自动检测 HLG/BT.2020 并转换为 Rec.709 SDR；sdr: 原样直通")
    ap.add_argument("--lock-mode", default="full", choices=["full", "landing"],
                    help="full: 从击球帧起全时段世界锁定（消除飞行段水平游动）；landing: 仅落地后锁定（旧版行为）")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import color_pipeline as cp

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = json.loads(Path(args.trace).read_text())
    W, H = tr["width"], tr["height"]
    imp_f = tr["impact_frame"]
    end_f = tr["end_frame"]
    tee_xy = np.array(list(map(float, args.tee.split(","))) if args.tee else tr["tee_xy"], dtype=np.float64)
    hole_xy = np.array(list(map(float, args.hole.split(","))) if args.hole else tr["landing_xy"], dtype=np.float64)

    # 0. 色彩管理解码（HLG/BT.2020 -> Rec.709 SDR，或 SDR 直通）
    frames, fps, color_used = cp.load_frames(args.video, args.color_mode)
    T = len(frames)
    W, H = frames[0].shape[1], frames[0].shape[0]
    print(f"色彩管线: {color_used} | {W}x{H} @ {fps:.3f}fps ({T} 帧)")

    # 1. 双向刚性物体世界锁定（参考系 = end_f）
    lock_start = imp_f if args.lock_mode == "full" else end_f
    cam_track = build_anchor_camera_track(frames, end_f, tee_xy, hole_xy, start_f=lock_start)

    # 2. 将逐帧轨迹统一变换到 end_f 参考系（消除飞行段镜头平移/缩放造成的相对滑动）
    pts_in = tr.get("points", [])
    if args.lock_mode == "full" and len(pts_in) > 10:
        xy_in = np.array([[p["x"], p["y"]] for p in pts_in], dtype=np.float64)
        fs_in = np.array([int(p["frame"]) for p in pts_in], dtype=int)
        xy_ref = np.empty_like(xy_in)
        for i, f in enumerate(fs_in):
            Mf = cam_track.get(int(f))
            if Mf is not None and f != end_f:
                Minv = cv2.invertAffineTransform(Mf)
                xy_ref[i] = Minv[:, :2] @ xy_in[i] + Minv[:, 2]
            else:
                xy_ref[i] = xy_in[i]
        seg = np.linalg.norm(np.diff(xy_ref, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        tot = float(cum[-1])
        uu = np.linspace(0.0, 1.0, 480)
        raw_path = np.stack([np.interp(uu * tot, cum, xy_ref[:, 0]),
                             np.interp(uu * tot, cum, xy_ref[:, 1])], axis=1)
        frame_tips = [{"frame": int(f), "u": round(float(s_arc / max(tot, 1e-9)), 5)}
                      for f, s_arc in zip(fs_in, cum)]
    else:
        raw_path = np.asarray(tr["uniform_path"], dtype=np.float64)
        frame_tips = tr["frame_tips"]

    exited_top = bool(raw_path[-1, 1] < H * 0.08)
    path_pts = pin_path_endpoints(raw_path, tee_xy, hole_xy, exited_top=exited_top, w_base=args.w_base)
    tip_map = {d["frame"]: d["u"] for d in frame_tips}
    apex_u = float(np.argmin(path_pts[:, 1]) / (len(path_pts) - 1))

    # 3. 地面投影轨迹（起点=球位，终点=球洞触地点，与飞行路径 1:1 同索引）
    gnd_path, y_h = compute_ground_projection(path_pts, apex_u, tee_xy, hole_xy, W, H, args.horizon_y, exited_top=exited_top)
    print(f"模式={'过顶出画' if exited_top else '画面内落地'} | 锁定={args.lock_mode}(F{lock_start}起) | "
          f"地面投影: 起点={gnd_path[0].round(1)}，末端={gnd_path[-1].round(1)}，地平线 y={y_h:.1f}")

    # 导出 Remotion 配套 props
    rem_props = {
        "uniformPath": path_pts.tolist(),
        "frameTips": frame_tips,
        "groundPath": [[round(float(x), 2), round(float(y), 2)] for x, y in gnd_path],
        "frameGrounds": [{"frame": d["frame"], "s": d["u"]} for d in frame_tips],
        "cameraMatrices": [
            {"frame": int(f), "matrix": [round(float(v), 7) for v in (
                cam_track[f][0, 0], cam_track[f][1, 0],
                cam_track[f][0, 1], cam_track[f][1, 1],
                cam_track[f][0, 2], cam_track[f][1, 2],
            )]}
            for f in sorted(cam_track.keys()) if f >= lock_start and f != end_f
        ],
        "sourceWidth": W, "sourceHeight": H,
        "impactFrame": imp_f, "endFrame": end_f, "startFrame": 0,
        "referenceFrame": end_f, "lockStartFrame": lock_start, "lockMode": args.lock_mode,
        "colorMode": color_used, "shotShape": tr.get("shot_shape"),
        "holdFrames": args.hold_frames, "fadeFrames": args.fade_frames,
        "wBase": args.w_base,
    }
    (out_dir / "remotion_props.json").write_text(json.dumps(rem_props, ensure_ascii=False, indent=2))

    # 4. 预生成整条地面投影的丝带几何（随 u_tip 同步揭示）
    gnd_N = len(gnd_path)
    gnd_u_all = np.linspace(0, 1, gnd_N)
    gnd_tang = np.gradient(gnd_path, axis=0)
    gnd_tang /= (np.linalg.norm(gnd_tang, axis=1, keepdims=True) + 1e-9)
    gnd_nrm = np.stack([-gnd_tang[:, 1], gnd_tang[:, 0]], axis=1)
    gnd_w = args.w_base * 0.80 * (1.0 - 0.70 * gnd_u_all)
    gnd_alpha_full = 0.62 * (1.0 - 0.68 * gnd_u_all)  # 随距离逐渐淡化：球座 0.62 -> 远端洞杯 0.20

    # 5. 单 pass 编码器（raw BGR -> Rec.709 H.264；raw RGBA -> Rec.709 ProRes4444）
    final_mp4 = out_dir / "tracer_final.mp4"
    enc_cmd = (["ffmpeg", "-y", "-v", "error"]
               + cp.x264_rec709_args(W, H, fps)
               + ["-i", str(args.video), "-map", "0:v:0", "-map", "1:a:0?"]
               + cp.x264_rec709_output_args(fps)
               + ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(final_mp4)])
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    mov_out = out_dir / "tracer_overlay_prores4444.mov"
    enc_a = None
    if args.alpha_mov:
        acmd = (["ffmpeg", "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
                + cp.prores_rec709_output_args(fps) + [str(mov_out)])
        enc_a = subprocess.Popen(acmd, stdin=subprocess.PIPE)

    still_frames = {imp_f + 20: "still_climb.png", max(imp_f, end_f - 30): "still_descent.png",
                    end_f: "still_landing.png", min(T - 1, end_f + 55): "still_zoom_hold.png"}

    try:
        for f in range(T):
            fr = frames[f]
            write_alpha = None
            if f >= imp_f:
                fade_in = float(smoothstep(0.0, 3.0, f - imp_f))
                if f <= end_f:
                    u_tip = tip_map.get(f, tip_map.get(f - 1, 1.0))
                    g_alpha = fade_in
                else:
                    u_tip = 1.0
                    dt = f - end_f
                    if dt <= args.hold_frames:
                        g_alpha = 1.0
                    else:
                        t_out = min(1.0, (dt - args.hold_frames) / max(1, args.fade_frames))
                        g_alpha = 0.5 * (1.0 + float(np.cos(np.pi * t_out)))

                if g_alpha > 0.002:
                    # 全时段世界锁定：将 end_f 参考系下的叠加层 warp 到当前帧 f
                    M_fwd = cam_track.get(f) if (f != end_f and f in cam_track) else None

                    def warp_full(arr, x0, y0, channels):
                        full = np.zeros((H, W) + ((channels,) if channels > 1 else ()), dtype=np.float32)
                        hh, ww = arr.shape[:2]
                        full[y0:y0 + hh, x0:x0 + ww] = arr
                        return cv2.warpAffine(full, M_fwd.astype(np.float32), (W, H), flags=cv2.INTER_LINEAR)

                    def composite_full(rgb, a):
                        nonlocal fr
                        af = a[..., None].astype(np.float32)
                        base = fr[:, :, ::-1].astype(np.float32)
                        fr = (rgb * af + base * (1 - af))[:, :, ::-1].astype(np.uint8)

                    # A. 地面投影（与飞行线共用 u_tip，1:1 零延迟同步生长，同步淡入淡出）
                    sh_full = None
                    if not args.no_shadow and u_tip > 0.003:
                        gnd_reveal = float(np.clip(u_tip, 0.0, 1.0))
                        idx_g = max(2, min(gnd_N, int(np.searchsorted(gnd_u_all, gnd_reveal)) + 1))
                        gw = gnd_w[:idx_g].copy()
                        ga = gnd_alpha_full[:idx_g].copy()
                        tz = 0.10 * max(gnd_reveal, 0.05)
                        dist_tip = np.maximum(0.0, gnd_reveal - gnd_u_all[:idx_g])
                        tip_f = np.sqrt(np.clip(1.0 - np.power(1.0 - np.minimum(1.0, dist_tip / tz), 2.0), 0.0, 1.0))
                        base_f = smoothstep(0.0, 0.025 * max(gnd_reveal, 0.05), gnd_u_all[:idx_g])
                        gw = np.maximum(gw * tip_f * base_f, 1.2)
                        ga *= smoothstep(0.0, 0.02, gnd_u_all[:idx_g] / max(gnd_reveal, 1e-6)) * g_alpha
                        gL = gnd_path[:idx_g] + gnd_nrm[:idx_g] * (gw * 0.5)[:, None]
                        gR = gnd_path[:idx_g] - gnd_nrm[:idx_g] * (gw * 0.5)[:, None]
                        sh = render_shadow_roi((H, W), gL, gR, ga)
                        if sh is not None:
                            sx0, sy0, sa = sh
                            if M_fwd is not None:
                                sh_full = warp_full(sa, sx0, sy0, 1)
                            else:
                                fr = composite_shadow(fr.copy(), sh)

                    # B. 飞行追踪蓝线
                    geom = build_ribbon(path_pts, u_tip, args.w_base)
                    ov_rgb_full, ov_a_full = None, None
                    if geom is not None:
                        ov = render_flight_roi((H, W), geom, global_alpha=g_alpha)
                        x0, y0, ov_rgb, ov_a = ov
                        if M_fwd is not None:
                            ov_rgb_full = warp_full(ov_rgb, x0, y0, 3)
                            ov_a_full = warp_full(ov_a, x0, y0, 1)
                        else:
                            ov_rgb_full = np.zeros((H, W, 3), dtype=np.float32)
                            ov_a_full = np.zeros((H, W), dtype=np.float32)
                            hh, ww = ov_a.shape
                            ov_rgb_full[y0:y0 + hh, x0:x0 + ww] = ov_rgb
                            ov_a_full[y0:y0 + hh, x0:x0 + ww] = ov_a

                    if sh_full is not None:
                        fr = composite_shadow(fr.copy(), (0, 0, sh_full))
                    if ov_rgb_full is not None:
                        composite_full(ov_rgb_full, ov_a_full)

                    if enc_a is not None:
                        a_flight = ov_a_full if ov_a_full is not None else np.zeros((H, W), dtype=np.float32)
                        rgb_flight = ov_rgb_full if ov_rgb_full is not None else np.zeros((H, W, 3), dtype=np.float32)
                        a_sh = sh_full if sh_full is not None else np.zeros((H, W), dtype=np.float32)
                        a_out = a_flight + a_sh * (1.0 - a_flight)
                        sh_rgb = SHADOW_TINT[None, None, :] * 255.0
                        premul = rgb_flight * a_flight[..., None] + sh_rgb * (a_sh * (1.0 - a_flight))[..., None]
                        rgb_out = premul / np.maximum(a_out[..., None], 1e-5)
                        write_alpha = np.dstack([np.clip(rgb_out[:, :, ::-1], 0, 255),
                                                 np.clip(a_out * 255.0, 0, 255)]).astype(np.uint8)

            out_fr = fr
            enc.stdin.write(out_fr.tobytes())
            if f in still_frames:
                cv2.imwrite(str(out_dir / still_frames[f]), out_fr)
            if enc_a is not None:
                if write_alpha is None:
                    write_alpha = np.zeros((H, W, 4), dtype=np.uint8)
                enc_a.stdin.write(write_alpha.tobytes())
    finally:
        enc.stdin.close()
        ret_v = enc.wait()
        if enc_a is not None:
            enc_a.stdin.close()
            ret_a = enc_a.wait()

    if ret_v != 0:
        raise RuntimeError(f"ffmpeg H.264 encode failed (exit {ret_v})")
    print("成片:", final_mp4)
    if enc_a is not None:
        if ret_a != 0:
            raise RuntimeError(f"ffmpeg ProRes encode failed (exit {ret_a})")
        print("透明叠加层:", mov_out)

if __name__ == "__main__":
    main()
