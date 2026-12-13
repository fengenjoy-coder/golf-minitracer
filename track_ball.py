#!/usr/bin/env python3
"""高尔夫飞行追踪线 - 视觉追踪与弹道拟合
用法:
  python -I track_ball.py <video> -o <out_dir> [--start x,y] [--impact-frame N] [--debug]
输出:
  ball_trace.json      逐帧拟合轨迹契约（供 Remotion / 预览渲染）
  raw_track.json       原始 CV 检测点
  debug_track.mp4      带原始点(红)与拟合线(绿)的调试预览
"""
import argparse, json, subprocess, tempfile, wave
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline

def load_video(src):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # VFR 容器 avg_frame_rate 可能有 0.004 级舍入误差，吸附到标准帧率避免 NLE 重采样
    if abs(fps - round(fps)) < 0.05:
        fps = float(round(fps))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps

def detect_impact_audio(src, fps):
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-ac", "1", "-ar", "16000", tf.name], check=True)
            with wave.open(tf.name) as w:
                sr = w.getframerate()
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if len(pcm) < sr * 2:
            raise ValueError("音频过短")
        win = int(sr * 0.005)
        n = len(pcm) // win
        rms = np.sqrt((pcm[:n * win].reshape(n, win) ** 2).mean(axis=1))
        lo, hi = int(1.0 / 0.005), min(len(rms) - 1, int((len(pcm) / sr - 1.0) / 0.005))
        peak = lo + int(np.argmax(rms[lo:hi]))
        t_audio = peak * 0.005
        return int(np.floor(t_audio * fps)), t_audio
    except Exception:
        # 无音轨或音频解析失败时回退到 2 秒处（可手动 --impact-frame 覆盖）
        return int(round(2.0 * fps)), 2.0

def to_whiteness(frame_bgr):
    """白色度 = min(B,G,R)：白球三通道均高，黄绿草地 B 低，抗阳光草皮隐身"""
    return np.minimum(np.minimum(frame_bgr[:, :, 0], frame_bgr[:, :, 1]), frame_bgr[:, :, 2])

_K3 = np.ones((3, 3), np.uint8)
_TOphat_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

def build_temporal_background(ws, center_f, radius=10):
    """仅在击球飞行窗口内计算滑动时域中值背景（长窗口隔帧采样加速，不影响飞行段精度）"""
    T = len(ws)
    bg = np.empty_like(ws, dtype=np.uint8)
    lo_f = max(0, center_f - 3)
    hi_f = min(T - 1, center_f + int(radius * 2.2))
    for t in range(lo_f, hi_f + 1):
        a, b = max(0, t - radius), min(T, t + radius + 1)
        step = 2 if (b - a) > 15 else 1
        bg[t] = np.median(np.stack(ws[a:b:step], axis=0), axis=0).astype(np.uint8)
    for t in range(0, lo_f):
        bg[t] = bg[lo_f]
    for t in range(hi_f + 1, T):
        bg[t] = bg[hi_f]
    return bg

def novelty_gate(ws, f):
    """3x3 膨胀的前两帧最大亮度：抑制云台微抖引起的静态石墙/窗框/沙坑边缘假响应"""
    p1 = ws[max(0, f - 1)]
    p2 = ws[max(0, f - 2)]
    return cv2.dilate(np.maximum(p1, p2), _K3).astype(np.float32)

def local_response(w_img, w_bg, prev_max, x0, y0, x1, y1, nov_strength=1.0):
    g = w_img[y0:y1, x0:x1].astype(np.float32)
    b = w_bg[y0:y1, x0:x1].astype(np.float32)
    fg = np.maximum(0, g - b)
    th = cv2.morphologyEx(w_img[y0:y1, x0:x1], cv2.MORPH_TOPHAT, _TOphat_KERNEL).astype(np.float32)
    resp = np.minimum(fg, th * 1.4)
    if nov_strength > 0.0:
        nov = np.maximum(0, g - prev_max[y0:y1, x0:x1])
        # 低速时球与前几帧自身重叠，需减弱新亮度门控以免误杀真球
        resp = np.minimum(resp, (1.0 - nov_strength) * 255.0 + nov_strength * (nov * 1.2))
    return fg, resp

def find_ball(ws, w_bg, f, center, radius_px=45, dist_penalty=0.5, nov_strength=1.0):
    """紧窗口局部搜索 + 速度自适应静态边缘门控 + 相对距离权重 + 亚像素质心"""
    w_img = ws[f]
    H, W = w_img.shape
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0, x1 = max(0, cx - radius_px), min(W, cx + radius_px + 1)
    y0, y1 = max(0, cy - radius_px), min(H, cy + radius_px + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None, 0.0
    fg, resp = local_response(w_img, w_bg[f], novelty_gate(ws, f), x0, y0, x1, y1, nov_strength)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - center[0], yy - center[1])
    weight = np.clip(1.0 - dist_penalty * (dist / max(1.0, radius_px)), 0.0, 1.0)
    score = np.where(dist <= radius_px, resp * weight, 0)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    peak = float(score[iy, ix])
    bx, by = x0 + ix, y0 + iy
    if peak < 14:
        return None, peak
    py0, py1 = max(y0, by - 3), min(y1, by + 4)
    px0, px1 = max(x0, bx - 3), min(x1, bx + 4)
    w = np.maximum(0, fg[py0 - y0:py1 - y0, px0 - x0:px1 - x0] - 10)
    if w.sum() < 1e-3:
        return (float(bx), float(by)), peak
    wy, wx = np.mgrid[py0:py1, px0:px1]
    return (float((wx * w).sum() / w.sum()), float((wy * w).sum() / w.sum())), peak

def get_candidates(ws, w_bg, f, x_lo, x_hi, y_lo, y_hi):
    fg, resp = local_response(ws[f], w_bg[f], novelty_gate(ws, f), x_lo, y_lo, x_hi, y_hi)
    mask = (resp > 35).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if w <= 30 and h <= 40:
            cx, cy = cen[i]
            core = (lab == i) & (fg > 25)
            s = float(resp[core].max()) if core.sum() else 0.0
            cands.append((x_lo + float(cx), y_lo + float(cy), s))
    return cands

def acquire_seed(ws, w_bg, imp_f, tee_xy):
    """在击球后第2帧(imp_f+2)锥形区选种子：要求后3帧持续上升且水平漂移小"""
    sx, sy = tee_xy
    f0 = imp_f + 2
    cands = get_candidates(ws, w_bg, f0, int(sx - 260), int(sx + 260), int(sy - 680), int(sy - 90))
    best, best_sc = None, -1e9
    for a in cands:
        pos = np.array([a[0], a[1]])
        vel = np.array([(a[0] - sx) * 0.5, -140.0])
        pts = [pos.copy()]
        acc = a[2]
        for k in range(1, 4):
            pred = pos + vel
            p, s = find_ball(ws, w_bg, f0 + k, pred, radius_px=75, dist_penalty=0.5)
            if p is None:
                break
            pts.append(np.array(p))
            acc += s
            if len(pts) >= 2:
                v = pts[-1] - pts[-2]
                vel = 0.5 * v + 0.5 * vel
            pos = np.array(p)
        if len(pts) == 4:
            dy = pts[0][1] - pts[-1][1]
            dx = abs(pts[-1][0] - pts[0][0])
            if dy > 120 and dx < 95:
                sc = acc - dx * 1.5
                if sc > best_sc:
                    best_sc, best = sc, (a, pts)
    return best, best_sc

def fit_smooth_trajectory(tracks):
    """9帧中值剔除连续平台噪点 + 平滑样条拟合丝滑球路"""
    from scipy.ndimage import median_filter
    fs = np.array(sorted(tracks.keys()), dtype=float)
    xs = np.array([tracks[f][0] for f in fs])
    ys = np.array([tracks[f][1] for f in fs])
    mx, my = median_filter(xs, 9, mode="nearest"), median_filter(ys, 9, mode="nearest")
    good = (np.abs(xs - mx) < 8) & (np.abs(ys - my) < 12)
    good[0] = good[-1] = True
    fs, xs, ys = fs[good], xs[good], ys[good]
    # 首尾点高权重：保证曲线严格起始于球位、终止于落点，不被平滑拉偏
    wts = np.ones(len(fs))
    wts[0] = 50.0
    wts[-1] = 50.0
    sx_spl = UnivariateSpline(fs, xs, w=wts, s=len(fs) * 3.0, k=3)
    sy_spl = UnivariateSpline(fs, ys, w=wts, s=len(fs) * 6.0, k=3)
    dense_f = np.arange(int(fs[0]), int(fs[-1]) + 1)
    dense = np.stack([sx_spl(dense_f), sy_spl(dense_f)], axis=1)
    return dense_f, dense, (fs, xs, ys)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--impact-frame", type=int, default=None)
    ap.add_argument("--start", default=None, help="击球瞬间球位 x,y")
    ap.add_argument("--seed", default=None, help="直接指定 F(imp+2) 球位 x,y 跳过自动捕获")
    ap.add_argument("--land-y", type=float, default=None, help="可选：过顶点后到达该 y 高度即判定落地")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, fps = load_video(args.video)
    T, H, W = len(frames), frames[0].shape[0], frames[0].shape[1]
    print(f"视频: {W}x{H} @ {fps:.3f}fps, 共 {T} 帧")

    imp_f, t_audio = detect_impact_audio(args.video, fps)
    if args.impact_frame is not None:
        imp_f = args.impact_frame
    print(f"击球帧: {imp_f} (音频瞬态 {t_audio:.3f}s)")

    ws = [to_whiteness(f) for f in frames]
    fps_scale = max(0.5, fps / 30.0)
    w_bg = build_temporal_background(ws, imp_f, radius=int(round(10 * fps_scale)))
    max_miss = int(round(6 * fps_scale))
    max_fall = 18.0 * fps_scale

    tracks = {}
    if args.seed:
        sx0, sy0 = map(float, args.seed.split(","))
        tracks[imp_f + 2] = (sx0, sy0)
    else:
        if not args.start:
            raise RuntimeError("请提供 --start x,y (击球点) 或 --seed x,y")
        tee = tuple(map(float, args.start.split(",")))
        seed, sc = acquire_seed(ws, w_bg, imp_f, tee)
        if not seed:
            raise RuntimeError("自动捕获失败，请用 --seed x,y 指定 F(imp+2) 球位")
        a, _ = seed
        tracks[imp_f + 2] = (a[0], a[1])
        print(f"自动捕获种子 F{imp_f+2}: ({a[0]:.1f}, {a[1]:.1f}) score={sc:.1f}")

    # 1. 向后回放至击球帧 (拿到 F203 和球座 F202)
    f_seed = imp_f + 2
    pos = np.array(tracks[f_seed])
    # 初速估算：用 F(seed) 与 F(seed+1)
    p_next, _ = find_ball(ws, w_bg, f_seed + 1, pos + np.array([0.0, -150.0 * fps_scale]), radius_px=int(70 * fps_scale))
    if p_next:
        vel = np.array(p_next) - pos
        tracks[f_seed + 1] = p_next
    else:
        vel = np.array([0.0, -200.0])
    tee_anchor = tuple(map(float, args.start.split(","))) if args.start else None
    for f in range(f_seed - 1, imp_f - 1, -1):
        if f == imp_f and tee_anchor:
            tracks[f] = tee_anchor
            pos = np.array(tee_anchor)
            continue
        pred = pos - vel
        r_back = 115 if f == f_seed - 1 else 70
        if f == imp_f + 1 and tee_anchor:
            # 刚离杆速度最快，首帧约覆盖前两帧总位移的 55%，避开上方白帽
            pred = np.array(tee_anchor) - 0.55 * (np.array(tracks[f_seed]) - np.array(tee_anchor))
            r_back = 50
        p, s = find_ball(ws, w_bg, f, pred, radius_px=r_back, dist_penalty=0.5)
        # 有球座锚点时，限制在 tee->seed 连线 ±25px 走廊内，排除白帽/手套
        if p is not None and tee_anchor:
            t0, t1 = np.array(tee_anchor), np.array(tracks[f_seed])
            line_v = t1 - t0
            tt = np.dot(np.array(p) - t0, line_v) / (np.dot(line_v, line_v) + 1e-6)
            proj = t0 + np.clip(tt, 0, 1) * line_v
            if np.linalg.norm(np.array(p) - proj) > 25:
                p = None
        if p is not None:
            new_pos = np.array(p)
            vel = 0.5 * (pos - new_pos) + 0.5 * vel
            pos = new_pos
            tracks[f] = (float(pos[0]), float(pos[1]))
            print(f"回放 F{f}: ({pos[0]:.1f}, {pos[1]:.1f}) score={s:.1f}")
        else:
            # 沿连线按时间比例回退
            t0, t1 = np.array(tee_anchor), np.array(tracks[f_seed])
            alpha = (f_seed - f) / (f_seed - imp_f)
            pos = t1 + (t0 - t1) * alpha
            tracks[f] = (float(pos[0]), float(pos[1]))
            print(f"回放 F{f}: 沿球座连线内插 ({pos[0]:.1f}, {pos[1]:.1f})")

    # 2. 向前追踪至落地
    f_start = max(tracks.keys())
    pos = np.array(tracks[f_start])
    vel = pos - np.array(tracks[f_start - 1])
    miss = 0
    apex_f = None
    min_y_seen = pos[1]
    land_y = args.land_y
    fall_speeds = []
    vy_hist = []
    y_tee_ref = float(tracks[imp_f][1]) if imp_f in tracks else float(pos[1])
    for f in range(f_start + 1, T):
        # 上升段透视/重力减速预估，减少高速爬升时的预测超前
        if apex_f is None and vel[1] < -20:
            vel[1] += 1.5 / fps_scale
        pred = pos + vel
        if pred[1] < 5 or pred[0] < 5 or pred[0] >= W - 5:
            print(f"F{f}: 飞出画面 {pred}")
            break
        # 顶点判定：垂直速度由负转正
        if apex_f is None and vel[1] > 1.5 and f > imp_f + int(12 * fps_scale):
            apex_f = f - 1
            print(f"F{apex_f}: 到达最高点 y={min_y_seen:.1f}，切换下落段单调约束")
        radius = int(np.clip(0.32 * np.linalg.norm(vel) + 20, 26, 90))
        spd30 = float(np.linalg.norm(vel)) / fps_scale  # 归一化到 30fps 的每帧位移
        nov_strength = float(np.clip((spd30 - 10.0) / 15.0, 0.0, 1.0))
        dist_pen = float(np.clip(1.4 - (spd30 - 10.0) * 0.06, 0.5, 1.4))
        if apex_f is not None:
            # 下落段：重力加速预估，且禁止向上回跳
            vel[1] = min(vel[1] + 0.35 / fps_scale, max_fall)
            pred = pos + vel
            p, s = find_ball(ws, w_bg, f, pred, radius_px=radius, dist_penalty=dist_pen, nov_strength=nov_strength)
            if p is not None and p[1] < pos[1] + 1.0:
                p = None  # 拒绝树叶/天空静止斑
        else:
            p, s = find_ball(ws, w_bg, f, pred, radius_px=radius, dist_penalty=dist_pen, nov_strength=nov_strength)

        if p is None:
            miss += 1
            if apex_f is not None:
                vel[1] = min(max(vel[1], 3.0 * fps_scale), max_fall)
            pos = pred
            if miss > max_miss:
                print(f"F{f}: 连续丢失 {miss} 帧，结束追踪")
                break
            continue
        miss = 0
        new_pos = np.array(p)
        inst_v = new_pos - pos
        if np.linalg.norm(inst_v - vel) > 120 * fps_scale:
            miss += 1
            pos = pred
            continue
        vel = 0.55 * inst_v + 0.45 * vel
        if apex_f is not None:
            vel[1] = max(vel[1], 1.2 * fps_scale)
        pos = new_pos
        min_y_seen = min(min_y_seen, pos[1])
        tracks[f] = (float(pos[0]), float(pos[1]))
        if f % 6 == 0 or f < imp_f + 12 or f > T - 30:
            print(f"F{f}: ({pos[0]:6.1f}, {pos[1]:6.1f}) v=({vel[0]:6.1f},{vel[1]:6.1f}) score={s:5.1f}")
        # 落地判定：--land-y 手动高度，或自动检测触地（近地面 + 近5帧均速显著低于下落期前5大速度中位数）
        if apex_f is not None and f > apex_f + int(10 * fps_scale):
            fall_speeds.append(max(0.0, float(inst_v[1])))
            vy_hist.append(float(inst_v[1]))
            win_n = max(3, int(round(5 * fps_scale)))
            if len(vy_hist) > win_n:
                vy_hist.pop(0)
            near_ground = pos[1] > min_y_seen + 0.40 * max(1.0, y_tee_ref - min_y_seen)
            if land_y is not None and pos[1] >= land_y:
                print(f"F{f}: 到达指定落点高度 y={land_y} ({pos[0]:.1f}, {pos[1]:.1f})，停止追踪")
                break
            if near_ground and len(fall_speeds) >= win_n * 2 and len(vy_hist) == win_n:
                ref_v = float(np.median(sorted(fall_speeds, reverse=True)[:win_n]))
                cur_v = float(np.mean(vy_hist))
                if ref_v > 5.0 * fps_scale and cur_v < 0.72 * ref_v:
                    print(f"F{f-1}: 检测到触地滚动 (下落基准vy {ref_v:.1f} -> 近{win_n}帧均值 {cur_v:.1f})，停止追踪")
                    tracks.pop(f, None)
                    break
            if land_y is None and pos[1] > H * 0.85:
                print(f"F{f}: 到达画面下部落点 ({pos[0]:.1f}, {pos[1]:.1f})，停止追踪")
                break

    # 3. 平滑拟合
    dense_f, dense, (gfs, gxs, gys) = fit_smooth_trajectory(tracks)
    print(f"有效检测 {len(gfs)} 帧，拟合区间 F{int(dense_f[0])}~F{int(dense_f[-1])}")

    raw = [{"frame": int(f), "x": round(float(x), 2), "y": round(float(y), 2)} for f, x, y in zip(gfs, gxs, gys)]
    (out_dir / "raw_track.json").write_text(json.dumps({"fps": fps, "impact_frame": imp_f, "points": raw}, indent=2))

    # 等弧长重采样（供锥形宽度丝带与生长动画使用）
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total_len = float(cum[-1])
    u_samples = np.linspace(0, 1, 240)
    ux = np.interp(u_samples * total_len, cum, dense[:, 0])
    uy = np.interp(u_samples * total_len, cum, dense[:, 1])
    uniform_path = [[round(float(x), 2), round(float(y), 2)] for x, y in zip(ux, uy)]
    frame_tips = []
    for f, p in zip(dense_f, dense):
        idx = int(np.argmin(np.hypot(ux - p[0], uy - p[1])))
        frame_tips.append({"frame": int(f), "u": round(float(u_samples[idx]), 5)})

    trace = {
        "source": str(args.video),
        "width": W, "height": H, "fps": round(fps, 4),
        "impact_frame": imp_f,
        "start_frame": int(dense_f[0]),
        "end_frame": int(dense_f[-1]),
        "hold_frames": 30,
        "fade_frames": 20,
        "total_length_px": round(total_len, 1),
        "tee_xy": [round(float(dense[0][0]), 2), round(float(dense[0][1]), 2)],
        "apex_xy": [round(float(dense[np.argmin(dense[:, 1])][0]), 2), round(float(np.min(dense[:, 1])), 2)],
        "landing_xy": [round(float(dense[-1][0]), 2), round(float(dense[-1][1]), 2)],
        "uniform_path": uniform_path,
        "frame_tips": frame_tips,
        "points": [{"frame": int(f), "x": round(float(p[0]), 2), "y": round(float(p[1]), 2)}
                   for f, p in zip(dense_f, dense)],
    }
    (out_dir / "ball_trace.json").write_text(json.dumps(trace, indent=2))

    # 4. 调试可视化
    if args.debug:
        dw = 720
        dh = int(H * dw / W)
        sx, sy = dw / W, dh / H
        vw = cv2.VideoWriter(str(out_dir / "debug_track.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (dw, dh))
        path_pts = [(int(x * sx), int(y * sy)) for x, y in dense]
        raw_map = {int(f): (int(x * sx), int(y * sy)) for f, x, y in zip(gfs, gxs, gys)}
        f_end = min(T - 1, int(dense_f[-1]) + 35)
        for f in range(imp_f - 8, f_end + 1):
            im = cv2.resize(frames[f], (dw, dh)).copy()
            # 已飞过的拟合路径 (绿色)
            idx = int(np.searchsorted(dense_f, f))
            if idx > 1:
                cv2.polylines(im, [np.array(path_pts[:idx], np.int32)], False, (0, 255, 0), 2, cv2.LINE_AA)
            for pf, (rx, ry) in raw_map.items():
                if pf <= f:
                    cv2.circle(im, (rx, ry), 3, (0, 0, 255), -1)
            if 0 <= idx < len(path_pts):
                hx, hy = path_pts[idx]
                cv2.circle(im, (hx, hy), 7, (0, 255, 255), 2)
            cv2.putText(im, f"F{f}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            vw.write(im)
        vw.release()
        print("调试视频:", out_dir / "debug_track.mp4")

if __name__ == "__main__":
    main()
