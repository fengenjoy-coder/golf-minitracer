# Golf Shot Tracer (`golf-tracer`)

[English](#english) | [中文说明](#中文说明)

---

## English

PGA Tour / ESPN **Toptracer-style ball flight tracer** for single-camera golf videos — fully automated, CPU/Apple-Silicon friendly, and NLE-ready (DaVinci Resolve / Premiere / Final Cut / Remotion).

Given a golf swing clip, `golf-tracer` detects the club-ball impact, tracks the ball through its ascent, apex, and descent, fits a smooth trajectory, and renders a **tapered cobalt-blue gradient tracer** with a **perspective ground projection** that stays locked to the scene even during camera zooms and pans.

### Features

- **Automatic impact detection** via high-frequency audio transient analysis (with optional manual frame override).
- **Robust small-ball tracking** using RGB whiteness (`min(B, G, R)`) + sliding temporal-median background modeling + top-hat filtering — works against dark trees, sunlit fairways, sand bunkers, and blue sky.
- **Frame-rate adaptive** kinematic gating (30 / 60 / 120 fps) with apex-aware descent constraints and outlier-resistant spline fitting.
- **Broadcast look**:
  - Tapered cobalt-blue ribbon (`#1A5CAA → #2E7BD6 → #82AFDC`), thick at launch and narrowing with distance.
  - Distance-based opacity falloff for natural aerial perspective.
  - Flush **ground projection** from the ball's starting position to the hole/flagstick contact point, fading into the distance.
- **Drift-free zoom & pan lock**: persistent rigid-object KLT tracking (tree trunks, turf marks, tee & hole patches) + deterministic LMEDS similarity fit + Savitzky–Golay low-pass filtering — no jitter or scale collapse during digital zooms.
- **Broadcast timing**: smooth fade-in on impact, speed-matched progressive reveal, hold after landing, and cosine dissolve (fade-out).
- **Flexible output**:
  - Burned-in H.264 MP4 (with original audio).
  - Transparent **ProRes 4444 (`yuva444p10le`) MOV** for NLE V2 tracks.
  - Deterministic JSON contract + **Remotion** React/SVG component (`BallTrace.tsx`).

### Requirements

- Python 3.10+
- `ffmpeg` / `ffprobe` in `PATH`
- Python packages: `numpy`, `opencv-python`, `scipy`

```bash
pip install -r requirements.txt
```

### Quick Start

#### 1. Dump coordinate-grid reference frames

```bash
python -I golf_tracer.py your_swing.mov -o output/test1 --dump-frames
```

This detects the impact audio peak and exports two gridded PNGs:
- `grid_impact_F*.png`
- `grid_landing_ref_F*.png` (**reference frame** for `--tee` and `--hole`)

#### 2. Render the tracer

Read the **ball's starting position** (`--tee x,y`) and the **hole / flagstick ground-contact point** (`--hole x,y`) from the **`landing_ref` frame**, then run:

```bash
python -I golf_tracer.py your_swing.mov -o output/test1 \
  --tee 685,1916 --hole 713,1119 --alpha-mov
```

> **Important:** Always read `--tee` and `--hole` in the **`landing_ref` frame's coordinate system**. Handheld/gimbal cameras often drift during the swing; mixing impact-frame and landing-frame coordinates will detach the ground projection.

#### Outputs

- `tracer_final.mp4` — final video with original audio.
- `tracer_overlay_prores4444.mov` — transparent overlay (with `--alpha-mov`).
- `ball_trace.json` / `remotion_props.json` — trajectory & camera-motion contracts.
- `still_climb.png`, `still_descent.png`, `still_landing.png`, `still_zoom_hold.png` — QA stills.

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--tee x,y` | required | Ball start position (in `landing_ref` coordinates) |
| `--hole x,y` | `landing_xy` | Hole / flagstick ground-contact point (in `landing_ref` coordinates) |
| `--impact-frame N` | auto (audio) | Override impact frame index |
| `--seed x,y` | auto | Manually seed ball position at `impact+2` |
| `--w-base PX` | `17.25` | Base ribbon width in source pixels |
| `--hold-frames N` | `65` | Frames to hold the full arc after landing |
| `--fade-frames N` | `24` | Cosine dissolve duration |
| `--horizon-y Y` | auto | Horizon y-coordinate for ground-plane perspective |
| `--no-shadow` | off | Disable ground projection |
| `--alpha-mov` | off | Also export ProRes 4444 transparent MOV |

### Remotion Integration

1. Copy `remotion/BallTrace.tsx` into your Remotion `src/` directory.
2. Register the `BallTrace` composition in `Root.tsx`.
3. Pass `remotion_props.json` via `--props`:

```bash
npx remotion render BallTrace out/overlay.mov \
  --props=output/test1/remotion_props.json \
  --codec=prores --prores-profile=4444 --pixel-format=yuva444p10le --image-format=png
```

### How It Works

1. **Impact localization**: RMS high-frequency transient peak in the audio track.
2. **Ball tracking**: RGB whiteness (`min(B,G,R)`) suppresses yellow-green grass while preserving the neutral white ball; temporal-median background subtraction removes static range balls, flags, and clothing logos. Track-before-detect seeding + relative-distance-weighted local centroid tracking follow the ball through perspective deceleration.
3. **Trajectory smoothing**: 9-frame median outlier rejection (kills multi-frame plateau glitches) + endpoint-weighted cubic smoothing splines.
4. **Ground projection**: Monotonic pinhole ground-plane mapping from tee to hole, rendered with multiply-blended cool-navy tint and distance fade.
5. **Camera stabilization**: Persistent rigid-feature KLT tracking (excluding foliage, golfer, and fluttering flag cloth), deterministic LMEDS 4-DOF similarity fit, and cubic Savitzky–Golay smoothing of `log(scale)`, rotation, and translation.

---

## 中文说明

**golf-tracer** 是一个面向单机位高尔夫视频的 **PGA / ESPN Toptracer 风格球飞行追踪线**自动化工具，无需雷达或多机位阵列，输出可直接进入达芬奇 / Premiere / Final Cut / Remotion 工作流。

### 核心特性

- **自动定位击球瞬间**：基于音频高频瞬态峰值（支持手动指定帧号）。
- **强光/暗背景通用的小球追踪**：利用白色度 `min(B,G,R)` + 滑动时域中值背景 + 顶帽变换，在深色树丛、阳光球道、白色沙坑与蓝天下均能稳定追踪；帧率自适应（30/60/120fps）。
- **转播级视觉**：
  - 由粗到细的钴蓝渐变锥形带（`#1A5CAA → #2E7BD6 → #82AFDC`），透明度随距离自然衰减；
  - **紧贴地面的透视投影线**：起点为球位，终点为球洞旗杆触地点，随距离淡化；
  - 击球淡入、落地停留、结尾**余弦减淡（Dissolve）**，无闪动。
- **抗推近/摇移抽动**：持续追踪同一批刚性物体特征（树干、草皮、球座与洞口），LMEDS 确定性相似变换 + 17 帧 Savitzky-Golay 低通，2× 数码推近也不漂移、不崩溃。
- **多格式输出**：带原声 MP4 成片、ProRes 4444 透明叠加层、Remotion 确定性 JSON 契约与 React 组件。

### 快速上手

```bash
pip install -r requirements.txt

# 第一步：导出带坐标网格的击球帧与落地参考帧
python -I golf_tracer.py your_swing.mov -o output/test1 --dump-frames

# 第二步：在 landing_ref 网格图上读取球位(--tee)与旗杆触地点(--hole)，一键渲染
python -I golf_tracer.py your_swing.mov -o output/test1 \
  --tee 685,1916 --hole 713,1119 --alpha-mov
```

> **注意**：`--tee` 和 `--hole` 必须统一读取 **`landing_ref` 帧**的坐标，避免手持/云台镜头在挥杆过程中的缓慢漂移导致投影错位。

### 工作原理

1. **击球定位**：音频高频能量瞬态检测。
2. **小球追踪**：`min(B,G,R)` 白色度抑制黄绿草地背景，结合时域中值背景抹除静止练习球/白帽/标志，配合相对距离权重的局部质心追踪。
3. **轨迹拟合**：9 帧中值剔除连续平台噪点 + 首尾高权重三次平滑样条。
4. **地面投影**：针孔相机地面透视单调映射，冷蓝 Multiply 混合并随距离淡化。
5. **镜头锁定**：持续刚性特征 KLT + LMEDS 相似变换 + Savitzky-Golay 时域低通。

## License

MIT License — see [LICENSE](LICENSE).
