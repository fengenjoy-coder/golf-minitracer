# trackmini

**[English](#english) · [简体中文](#简体中文)**

Trace a golf ball from impact to its last visible bounce and roll with a single camera.

用单机位视频画出高尔夫球从击出、飞行到落地弹跳和滚动的完整轨迹。

[Try the demo](https://trackmini.moderncone128.chatgpt.site/?lang=en) · [查看球路演示](https://trackmini.moderncone128.chatgpt.site/?lang=zh)

## English

[Filming guide](skills/trackmini/references/filming.en.md) · [Example marks](skills/trackmini/references/marks.json) · [Token budget](skills/trackmini/references/budget.en.md) · [Drawing options and simulation](skills/trackmini/references/options.en.md)

**trackmini 1.1.0** is the new name for minitrack. The [Codex skill](skills/trackmini/SKILL.md) traces only the ball by default. When you run the command line directly, include `--ball-only` for the same result. All frame processing runs locally.

### Share your swing

[Visit trackmini](https://trackmini.moderncone128.chatgpt.site/?lang=en) to replay the illustrated ball flight or compare the original and traced views. Anyone can watch. Sign in with ChatGPT to submit a MOV or MP4 for the site owner to review. Each account can store up to five clips, 256 MB each.

Only you and the site owner can access your submissions. You can download or delete them under **My videos**. Uploading a clip does not start an automatic render. To create a traced video on your own computer, follow the steps below.

### Quick start

Use Python 3.9+, NumPy, OpenCV and FFmpeg 6+ with the qtrle and libx264 encoders and a matching ffprobe. Run these commands from the repository root on macOS or Linux. The last two lines register the skill with Codex and are optional for terminal use.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD/skills/trackmini" "$HOME/.codex/skills/trackmini"
```

If you already have a suitable environment, skip the dependency setup. To use custom paths, set `TRACKMINI_PYTHON`, `TRACKMINI_FFMPEG` or `TRACKMINI_FFPROBE`.

In a new Codex chat, provide the original clip and any marks saved for that exact clip. Try this prompt.

> Use $trackmini to trace only the ball, including visible bounces and roll. Leave out the clubhead. Preserve the original colors. If you cannot verify them, export a transparent overlay.

### Trace a shot from the terminal

```sh
.venv/bin/python skills/trackmini/scripts/inspect_clip.py input.mov --sheet review.jpg
sh skills/trackmini/scripts/render.sh input.mov trace.mov --ball-only --config marks.json
```

The first command prints a short summary. The optional `--sheet` saves up to 12 numbered frames. An audio peak can help locate impact. Confirm the last stationary frame visually. If you know the frame numbers, pass `--start` and `--landing` to the inspection script.

**First time marking a clip?** On a computer with a graphical desktop, omit `--config marks.json` from the render command. Use A/D to move one frame and J/L to move one second. Click the resting ball, the base of the flagstick in the same frame, at least two airborne positions and the first ground contact. Press Enter to render and save `trace.mov.json`. Press Esc to cancel.

- Use zero-based frame numbers and full-resolution pixel coordinates measured from the top left of each displayed frame. In ball-only mode, `pin` can mark a fixed reference near the target.
- Add each bounce’s `apex` and next `land` to `bounce.hops`. Add visible roll positions to `bounce.roll`. Follow the [example structure](skills/trackmini/references/marks.json) and replace the sample coordinates with your own.
- To render the updated marks, use `--config trace.mov.json` and a fresh output name. Keep the marks for future edits. The separate `.track.json` report contains stabilized coordinates and verification results.

### Choose the output

| Output | When to use it | What you get |
| --- | --- | --- |
| `.mov` | HDR, HLG, Dolby Vision, 10-bit footage, incomplete color metadata, or editing in layers | A silent, transparent qtrle ARGB overlay. Place it over the original at frame 0 at full size. Keep the original audio and color management. The renderer checks timestamps and duration. |
| `.mp4` | Eligible 8-bit limited-range BT.709 SDR, progressive YUV 4:2:0 with square pixels | A lossless H.264 composite with the first audio track copied if present. Files can be large and require a compatible player. |

For an eligible SDR clip, choose a new output path and run this command.

```sh
sh skills/trackmini/scripts/render.sh input.mov verified.mp4 --ball-only --config marks.json
```

**Color preservation is mandatory.** Adjust brightness, saturation or contrast only on an analysis copy. Composite over the untouched original. The renderer checks timing, pixel format and color tags. On every frame, luma samples outside the graphic and chroma samples in untouched 2×2 blocks must match the source exactly. If verification fails, the renderer withholds the MP4. Use a time-verified MOV overlay with the original. Verify any later re-encode separately.

### What changed in 1.1.0

- `--ball-only` draws a blue flight path and suppresses the clubhead, PIN and ground projection, even with older clubhead marks. For the pink tracer and ground projection, omit `--ball-only` and remove `lock_marks`.
- Background features and optical flow compensate for camera movement and continuous zoom. Sparse marks guide a local search and curve fit. With dense, reliable marks, set `"lock_marks": true` in ball-only mode to interpolate through the marked centers.
- Each bounce is fitted separately to preserve the change in direction at ground contact. The report distinguishes interpolation from simulation. Use simulation only with explicit consent.
- The renderer draws graphics separately from the source. Inspection, marking, rendering and validation can all run locally without a model call. Legacy Python and FFmpeg settings still work. The renderer skips the old app engine because it cannot verify source colors.

### Filming and testing

For best results, shoot at 4K/60 fps from behind the golfer. Keep exposure and focal length steady and leave recognizable background features in view. Start 1–2 seconds before impact. Keep filming for at least 3 seconds after landing and until the ball stops. Cuts, obscured flight, blown highlights, missing timestamps and frequent frame-rate changes can prevent reliable tracking. Shot shape is a 2D estimate. Treat unseen landings as unknown.

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The [legacy golf-tracer CLI](docs/legacy-cli.md#english) can convert HDR to SDR. Use trackmini for color-verified delivery.

[Back to top](#trackmini) · [简体中文](#简体中文) · [MIT License](LICENSE)

---

## 简体中文

[拍摄指南](skills/trackmini/references/filming.md) · [标记示例](skills/trackmini/references/marks.json) · [节省 token](skills/trackmini/references/budget.md) · [其他画法与模拟](skills/trackmini/references/options.md)

**trackmini 1.1.0** 是原 minitrack 的正式新名称。[Codex 技能](skills/trackmini/SKILL.md)默认只画球路。在终端直接运行时，请加上 `--ball-only` 获得相同效果。所有逐帧计算都在本机完成。

### 上传你的挥杆视频

打开 [trackmini 网站](https://trackmini.moderncone128.chatgpt.site/?lang=zh)即可播放球路示意，切换原图和轨迹视图。使用 ChatGPT 登录后，可提交 MOV 或 MP4 视频供站长查看。每个账号最多保留 5 条，每条上限 256 MB。

只有你和站长可以访问提交的视频。你可以在**我的视频**中下载或删除原片。网站暂不自动生成画线成片。如需在自己的电脑上制作，请按下面的步骤操作。

### 开始使用

需要 Python 3.9+、NumPy、OpenCV、带 qtrle 和 libx264 编码器的 FFmpeg 6+ 及配套的 ffprobe。请在 macOS 或 Linux 的仓库根目录运行以下命令。最后两行用于安装 Codex 技能，仅使用终端时可以跳过。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD/skills/trackmini" "$HOME/.codex/skills/trackmini"
```

已安装依赖时可以跳过环境配置。需要指定程序路径时，可设置 `TRACKMINI_PYTHON`、`TRACKMINI_FFMPEG` 和 `TRACKMINI_FFPROBE`。

在新的 Codex 会话中提供原片路径。如果有同一原片的标记文件，可以一并提供。试试下面的指令。

> 用 $trackmini 只画球路，保留可见的弹跳和滚动，不画杆头。严格保持原片色彩，无法核验时输出透明轨迹层。

### 在终端画球路

```sh
.venv/bin/python skills/trackmini/scripts/inspect_clip.py input.mov --sheet review.jpg
sh skills/trackmini/scripts/render.sh input.mov trace.mov --ball-only --config marks.json
```

第一条命令输出预检摘要。加上 `--sheet` 可生成一张最多包含 12 帧的带帧号预览图。音频峰值仅供定位，请看原帧确认球最后静止的时刻。已知帧号时，可用 `--start` 和 `--landing` 指定最后静止帧和首次触地帧。

**第一次给视频标点时**，可在图形桌面环境下省略渲染命令中的 `--config marks.json`。用 A/D 移动一帧，J/L 移动一秒。依次选静止球心、同帧旗杆根部、至少两个飞行点和首次触地点。按回车渲染并保存 `trace.mov.json`，按 Esc 取消。

- 帧号从 0 开始。以每帧按正确方向显示后的左上角为原点，使用原始分辨率的像素坐标。只画球时，`pin` 可选目标附近的固定参考点。
- 按[标记示例](skills/trackmini/references/marks.json)在 `bounce.hops` 中逐跳填写最高点 `apex` 和再次触地点 `land`，在 `bounce.roll` 中追加可见的滚动位置。示例坐标需要换成本片的实际坐标。
- 更新标记后，用 `--config trace.mov.json` 和新的输出文件名再次渲染。保留标记供下次修改。另存的 `.track.json` 是轨迹报告，包含稳定后的参考坐标和校验结果。

### 两种交付方式

| 输出 | 适用条件 | 文件内容 |
| --- | --- | --- |
| `.mov` | HDR、HLG、Dolby Vision、10 位、色彩信息不全的原片或需要分层剪辑的项目 | 无声的 qtrle ARGB 透明轨迹层。按原尺寸从第 0 帧叠在原片上，沿用原片音轨及色彩管理。脚本逐帧核对时间戳与时长。 |
| `.mp4` | 可核验的 8 位、限幅、逐行扫描、方形像素、BT.709 YUV 4:2:0 SDR 原片 | 无损 H.264 合成成片。源文件有音轨时复制首条音轨。文件较大，需使用兼容的播放器。 |

原片通过 SDR 预检后，选择新的输出路径并运行以下命令。

```sh
sh skills/trackmini/scripts/render.sh input.mov verified.mp4 --ball-only --config marks.json
```

**强制保色。** 只允许在分析副本上临时调整亮度、饱和度或对比度。合成必须使用未经调色的原片。脚本检查时间轴、像素格式与色彩标签，逐帧核对轨迹掩膜外的亮度和未覆盖的 2×2 色度单元，要求与原片零差异。校验失败时不输出 MP4。此时请保留原片，使用通过时间轴校验的 MOV 透明层。后期再次编码的结果需另行验证。

### 1.1.0 技术更新

- `--ball-only` 只画蓝色球路。即使旧配置含杆头标记，也会关闭杆头、PIN 和地面投影。去掉该参数及 `lock_marks` 可使用粉色球路和投影模式。
- 用背景特征匹配和光流校正相机移动与连续变焦。稀疏标记用于引导局部搜索和曲线拟合。密集标记足够可靠时，在只画球模式中设置 `"lock_marks": true`，让曲线逐点穿过标记的球心。
- 每次弹跳独立拟合，保留触地拐点。报告区分标记插值和模拟。只有用户明确同意后才使用模拟。
- 绘图与原片解码分离。预检、选点、渲染和校验都能在本地完成，无需调用模型。脚本兼容旧版 Python 和 FFmpeg 环境变量，跳过无法验证保色的旧 App 引擎。

### 素材限制和测试

建议拍摄 4K/60 fps，机位在球手身后，固定曝光和焦段，保留清晰的背景参照物。击球前留 1–2 秒，落地后至少留 3 秒并拍到球停稳。镜头切换、球被遮挡、严重过曝、时间戳缺失或频繁变帧率都可能影响跟踪。单机位球型为二维估计。看不到的落点不能作为实测。

```sh
.venv/bin/python -m unittest discover -s tests -v
```

[历史 golf-tracer CLI 说明](docs/legacy-cli.md#中文说明)保留原有接口。该入口可能将 HDR 转成 SDR。需要保色校验时请使用 trackmini。

[返回顶部](#trackmini) · [English](#english) · [MIT 许可证](LICENSE)
