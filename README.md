# Golf Shot Tracer (`golf-tracer`)

[English](#english) | [中文说明](#中文说明)

---

## English

PGA Tour / ESPN **Toptracer-style ball flight tracer** for single-camera golf videos — fully automated, CPU/Apple-Silicon friendly, and NLE-ready (DaVinci Resolve / Premiere / Final Cut / Remotion).

Given a golf swing clip, `golf-tracer` detects the club-ball impact, tracks the ball through its ascent, apex, and descent, fits a smooth trajectory, and renders a **tapered cobalt-blue gradient tracer** with a **perspective ground projection** that stays locked to the scene even during camera zooms and pans.

### Features

- **Automatic impact detection** via high-frequency audio transient analysis (with optional manual frame override and a graceful fallback when the clip has no audio track).
- **Color-managed HLG → Rec.709 SDR pipeline** (`color_pipeline.py`): automatically detects iPhone HLG / BT.2020 (including Dolby Vision 8.4 base layers), decodes the exact BT.2020 matrix + HLG EOTF, applies diffuse-white mapping and soft highlight roll-off, and encodes tagged Rec.709 H.264 / ProRes 4444 in a single pass.
- **Robust small-ball tracking** using RGB whiteness (`min(B, G, R)`) + sliding temporal-median background modeling + speed-adaptive novelty gating — works against dark trees, sunlit fairways, sand bunkers, and stone walls.
- **Frame-rate adaptive** kinematic gating (30 / 60 / 120 fps) with auto ground-contact detection and outlier-resistant spline fitting.
- **Canonical shot-shape fitting & C2 completion** (`shot_shape.py`): fits a 3D drag + Magnus-lift ballistic model to classify **fade / draw / hook / slice** and completes occluded, bright-sky, or sub-pixel descent segments as a silky **C2-continuous curve** (no polylines, cusps, or apogee fold-overs).
- **Broadcast look**:
  - Tapered cobalt-blue ribbon (`#1A5CAA → #2E7BD6 → #82AFDC`), thick at launch and narrowing with distance.
  - Distance-based opacity falloff for natural aerial perspective.
  - Flush **ground projection** from the ball's starting position to the hole/flagstick contact point, rendered with **4× supersampled** sub-pixel edges, fading in sync with the flight ribbon.
- **Full-flight zoom & pan lock** (`--lock-mode full`): bidirectional persistent rigid-feature KLT tracking (tree trunks, turf, tee & hole patches) anchored at the landing reference frame + deterministic LMEDS similarity fit + 17-frame Savitzky–Golay low-pass — no mid-flight drift, jitter, or scale collapse during digital zooms.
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
| `--impact-frame N` | auto (audio) | Override impact frame index (falls back to 2.0s if no audio) |
| `--landing-frame N` | auto | Override landing frame index (used with `--shot-shape auto`) |
| `--seed x,y` | auto | Manually seed ball position at `impact+2` (visual tracking mode) |
| `--shot-shape MODE` | `off` | `auto`: fit 3D ballistic **fade / draw / hook / slice** model and build a C2-smooth path (ideal for high shots into bright sky or sub-pixel descents); `off`: pure visual tracking |
| `--color-mode MODE` | `auto` | `auto`: detect HLG/BT.2020 and convert to Rec.709 SDR; `hlg-to-rec709`: force HLG conversion; `sdr`: passthrough |
| `--lock-mode MODE` | `full` | `full`: bidirectional world lock from impact to end; `landing`: lock after landing only (legacy behavior) |
| `--w-base PX` | `17.25` | Base ribbon width in source pixels |
| `--hold-frames N` | `65` | Frames to hold the full arc after landing |
| `--fade-frames N` | `24` | Cosine dissolve duration |
| `--horizon-y Y` | auto | Horizon y-coordinate for camera pitch & ground-plane perspective |
| `--no-shadow` | off | Disable ground projection |
| `--alpha-mov` | off | Also export ProRes 4444 transparent MOV |

### High Shots & Bright-Sky Completion (`--shot-shape auto`)

When a ball flies above the tree line into a bright sky (where it appears as a dark dot) or becomes sub-pixel (<0.5 px) on descent, pure brightness-delta tracking loses it. Enable `--shot-shape auto` to measure centroids in both bright-ball (below the tree line) and dark-ball (against sky) regimes, fit all four canonical shot shapes with a 3D quadratic-drag + Magnus-lift model, and render a curvature-bounded C2 spline to the flagstick:

```bash
python -I golf_tracer.py your_swing.mov -o output/high_shot \
  --tee 616,1360 --hole 640,1169 \
  --shot-shape auto --horizon-y 1050 --alpha-mov
```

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

1. **Color management**: `ffprobe` detects HLG / BT.2020; `ffmpeg` decodes exact BT.2020 YUV → 16-bit RGB, and NumPy applies HLG EOTF, diffuse-white scaling, shoulder roll-off, and linear BT.2020 → BT.709 gamut mapping before rendering and single-pass Rec.709 tagging.
2. **Impact localization**: RMS high-frequency transient peak in the audio track (2.0s fallback when silent).
3. **Ball tracking**: RGB whiteness (`min(B,G,R)`) suppresses yellow-green grass while preserving the neutral white ball; temporal-median background subtraction removes static range balls, flags, and clothing logos. Speed-adaptive novelty gating rejects static wall/window edges at high speed without self-occlusion at the apex.
4. **Trajectory smoothing & shot shapes**: 9-frame median outlier rejection + endpoint-weighted cubic smoothing splines, or RK4-integrated 3D ballistic/Magnus fitting across **draw / fade / hook / slice** with Gaussian curvature regularization and a C1 Bezier apogee cap (`min_radius ≥ 25px`).
5. **Ground projection**: Monotonic pinhole ground-plane mapping from tee to hole (matched ascent/descent exponents `1.4`), rendered with 4× supersampled multiply-blended cool-navy tint and synced fade-out.
6. **Full-flight camera stabilization**: Bidirectional persistent rigid-feature KLT tracking from the landing reference frame (excluding foliage, golfer, and fluttering flag cloth), deterministic LMEDS 4-DOF similarity fit, and 17-frame cubic Savitzky–Golay smoothing of `log(scale)`, rotation, and translation.

---

## 中文说明

**golf-tracer** 是一个面向单机位高尔夫视频的 **PGA / ESPN Toptracer 风格球飞行追踪线**自动化工具，无需雷达或多机位阵列，输出可直接进入达芬奇 / Premiere / Final Cut / Remotion 工作流。

### 核心特性

- **自动定位击球瞬间**：基于音频高频瞬态峰值（支持手动指定帧号；无音轨视频自动回退至 2 秒处）。
- **HLG → Rec.709 色彩管理**：自动识别 iPhone HLG / BT.2020（含 Dolby Vision 8.4 基层），按 BT.2020 矩阵 + HLG EOTF 精确解码、漫射白映射与高光柔和滚降，单 pass 输出标准 Rec.709 标签的 H.264 与 ProRes 4444。
- **强光/暗背景通用的小球追踪**：利用白色度 `min(B,G,R)` + 滑动时域中值背景 + **速度自适应新亮度门控**（高速段抗石墙/窗框静态亮边，低速顶点段自动关闭防自重叠误杀）；帧率自适应（30/60/120fps），近地面自动检测触地停止。
- **四种弹道拟合与 C2 丝滑补全**（`--shot-shape auto`）：当球进入亮天空变为暗点或下落段亚像素丢失时，基于 3D 二次阻力 + Magnus 升力模型拟合 **fade（右曲）/ draw（左曲）/ hook（左钩）/ slice（右切）**，生成曲率有界的 **C2 连续曲线**（严禁折线/尖点/顶点折钩）。
- **转播级视觉**：
  - 由粗到细的钴蓝渐变锥形带（`#1A5CAA → #2E7BD6 → #82AFDC`），透明度随距离自然衰减；
  - **4× 超采样亚像素渲染**：飞行蓝线与贴地投影均无分段接缝，投影随距离淡化并与飞行线同步淡出；
  - 击球淡入、落地停留、结尾**余弦减淡（Dissolve）**，无闪动。
- **全时段世界锁定**（`--lock-mode full`）：以落地参考帧为基准**双向持续追踪**同一批刚性特征（树干、草皮、球座与洞口），LMEDS 确定性相似变换 + 17 帧 Savitzky-Golay 低通，消除飞行段因镜头平移/推近造成的水平游动与抽动。
- **多格式输出**：带原声 MP4 成片、ProRes 4444 透明叠加层、Remotion 确定性 JSON 契约与 React 组件。

### 快速上手

```bash
pip install -r requirements.txt

# 第一步：导出带坐标网格的击球帧与落地参考帧
python -I golf_tracer.py your_swing.mov -o output/test1 --dump-frames

# 第二步：在 landing_ref 网格图上读取球位(--tee)与旗杆触地点(--hole)，一键渲染
python -I golf_tracer.py your_swing.mov -o output/test1 \
  --tee 685,1916 --hole 713,1119 --alpha-mov

# 高抛球 / 亮天空暗点 / 亚像素下落段：启用四种弹道拟合与 C2 平滑补全
python -I golf_tracer.py your_swing.mov -o output/test_high \
  --tee 616,1360 --hole 640,1169 --shot-shape auto --horizon-y 1050 --alpha-mov
```

> **注意**：`--tee` 和 `--hole` 必须统一读取 **`landing_ref` 帧**的坐标，避免手持/云台镜头在挥杆过程中的缓慢漂移导致投影错位。

### 新增参数（v1.2.0）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--shot-shape off/auto` | `off` | `auto` 启用 3D 弹道拟合四种球路并补全丢失段；`off` 为纯视觉追踪 |
| `--color-mode` | `auto` | `auto` 自动检测 HLG/BT.2020 转 Rec.709 SDR；`sdr` 原样直通 |
| `--lock-mode` | `full` | `full` 从击球帧起全时段双向世界锁定；`landing` 仅落地后锁定（旧版行为） |
| `--landing-frame N` | 自动 | 手动指定触地帧（配合 `--shot-shape auto`） |

### 工作原理

1. **色彩管理**：自动检测 HLG/BT.2020，精确解码并经 HLG EOTF、漫射白映射与色域转换输出 Rec.709 SDR。
2. **击球定位**：音频高频能量瞬态检测（无音轨回退 2.0s）。
3. **小球追踪**：`min(B,G,R)` 白色度抑制黄绿草地背景，结合时域中值背景与速度自适应新亮度门控，配合相对距离权重的局部质心追踪。
4. **轨迹拟合**：9 帧中值剔除平台噪点 + 首尾高权重三次平滑样条；或 3D 弹道/Magnus 模型拟合四种球路 + 高斯曲率正则化与贝塞尔顶点圆化。
5. **地面投影**：针孔相机地面透视单调映射（上升/下落指数统一为 `1.4`），4× 超采样冷蓝 Multiply 混合并同步淡出。
6. **镜头锁定**：从落地参考帧双向持续刚性特征 KLT + LMEDS 相似变换 + 17 帧 Savitzky-Golay 时域低通。

## minitrack 1.0 · Codex Skill

[Skill and scripts / 操作说明](skills/minitrack/SKILL.md) · A separate, guided workflow with a pink tracer, camera lock, simulated bounces and roll. The existing golf-tracer CLI is unchanged.

将 `skills/minitrack` 复制到 `~/.codex/skills/` 后可使用 `$minitrack`。也可直接在仓库根目录运行下列命令，全程本地渲染。需要 Python 3.9+、NumPy、OpenCV 和支持 libx264 的 FFmpeg。首次交互选点时省略 `--config marks.json`，之后可复用同一原片的标记。

```sh
sh skills/minitrack/scripts/render.sh input.mov output.mp4 --config marks.json
```

## License

MIT License — see [LICENSE](LICENSE).
