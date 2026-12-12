#!/usr/bin/env python3
"""golf-tracer v1.0.0 - PGA/ESPN 风格球飞行追踪线（冻结基线版）
一条命令完成：音频定位击球帧 -> 视觉追踪与样条拟合 -> 锥形蓝线/贴地投影/刚性物体锁定渲染

用法:
  # 1. 新素材先抽网格帧，读取球位与洞口在【落地参考帧】下的坐标
  python -I golf_tracer.py <video> -o <out_dir> --dump-frames

  # 2. 正式渲染（坐标统一取落地参考帧 end_f 画面）
  python -I golf_tracer.py <video> -o <out_dir> --tee 685,1916 --hole 713,1119 --alpha-mov
"""
import argparse, json, subprocess, sys
from pathlib import Path

VERSION = "golf-tracer-v1.1.0"
SCRIPT_DIR = Path(__file__).resolve().parent

def run_py(script, args):
    cmd = [sys.executable, "-I", str(SCRIPT_DIR / script)] + args
    print("→", " ".join(cmd))
    subprocess.run(cmd, check=True)

def dump_frames(video, out_dir):
    import cv2
    sys.path.insert(0, str(SCRIPT_DIR))
    # 仅导入纯函数，不修改冻结逻辑
    from track_ball import load_video, detect_impact_audio
    frames, fps = load_video(video)
    imp_f, t_audio = detect_impact_audio(video, fps)
    # 落地参考帧：击球后约 3.6 秒（或片尾前 2.7 秒）
    end_f = min(len(frames) - 1, imp_f + 109)
    grid_dir = Path(out_dir)
    grid_dir.mkdir(parents=True, exist_ok=True)
    for tag, fno in [("impact", imp_f), ("landing_ref", end_f)]:
        im = frames[fno].copy()
        H, W = im.shape[:2]
        step = 100
        for x in range(0, W, step):
            cv2.line(im, (x, 0), (x, H), (0, 200, 0), 1)
            cv2.putText(im, str(x), (x + 3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for y in range(0, H, step):
            cv2.line(im, (0, y), (W, y), (0, 200, 0), 1)
            cv2.putText(im, str(y), (5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(im, f"{tag} F{fno} ({fps:.2f}fps)", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        p = grid_dir / f"grid_{tag}_F{fno}.png"
        cv2.imwrite(str(p), im)
        print(f"已导出网格帧: {p} (F{fno})")
    print("提示：--tee 与 --hole 请统一读取 landing_ref 帧中的球座击球点与旗杆触地点坐标。")

def main():
    ap = argparse.ArgumentParser(description=f"{VERSION} PGA 球飞行追踪线")
    ap.add_argument("video", help="输入视频路径")
    ap.add_argument("-o", "--out", required=True, help="输出目录")
    ap.add_argument("--dump-frames", action="store_true", help="仅导出带坐标网格的击球帧与落地参考帧")
    ap.add_argument("--tee", default=None, help="球起始位置 x,y（落地参考帧坐标系）")
    ap.add_argument("--hole", default=None, help="球洞及旗杆与地面接触点 x,y（落地参考帧坐标系）")
    ap.add_argument("--impact-frame", type=int, default=None, help="手动指定击球帧（默认音频瞬态自动检测）")
    ap.add_argument("--seed", default=None, help="直接指定击球后第2帧球位 x,y（跳过自动捕获）")
    ap.add_argument("--land-y", type=float, default=None, help="可选：手动指定触地停止的实时帧 y 高度（默认自动检测触地减速）")
    ap.add_argument("--w-base", type=float, default=17.25, help="底部线宽(px, 原分辨率)")
    ap.add_argument("--hold-frames", type=int, default=65, help="落地后完整线条停留帧数")
    ap.add_argument("--fade-frames", type=int, default=24, help="余弦减淡帧数")
    ap.add_argument("--horizon-y", type=float, default=None, help="地平线 y 坐标")
    ap.add_argument("--no-shadow", action="store_true", help="关闭地面投影")
    ap.add_argument("--alpha-mov", action="store_true", help="同时输出 ProRes4444 透明 MOV")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dump_frames:
        dump_frames(args.video, out_dir)
        return

    if not args.tee:
        ap.error("正式渲染需要 --tee x,y（或先用 --dump-frames 读取坐标）；若已有 ball_trace.json 中的 tee_xy 可显式传入")

    t_args = [args.video, "-o", str(out_dir), "--start", args.tee]
    if args.impact_frame is not None:
        t_args += ["--impact-frame", str(args.impact_frame)]
    if args.seed:
        t_args += ["--seed", args.seed]
    if args.land_y is not None:
        t_args += ["--land-y", str(args.land_y)]
    run_py("track_ball.py", t_args)

    r_args = [
        args.video, str(out_dir / "ball_trace.json"), "-o", str(out_dir),
        "--tee", args.tee,
        "--w-base", str(args.w_base),
        "--hold-frames", str(args.hold_frames),
        "--fade-frames", str(args.fade_frames),
    ]
    if args.hole:
        r_args += ["--hole", args.hole]
    if args.horizon_y is not None:
        r_args += ["--horizon-y", str(args.horizon_y)]
    if args.no_shadow:
        r_args.append("--no-shadow")
    if args.alpha_mov:
        r_args.append("--alpha-mov")
    run_py("render_ball_trace.py", r_args)
    print(f"✓ {VERSION} 渲染完成: {out_dir / 'tracer_final.mp4'}")

if __name__ == "__main__":
    main()
