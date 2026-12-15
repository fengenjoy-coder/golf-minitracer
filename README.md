# trackmini

给单机位高尔夫视频画球路。从击球、飞行到首次触地，按可见的球心标记继续画出每次弹跳和滚动。默认技能用法只画球，不画杆头。支持相机移动与连续变焦，所有逐帧计算都在本机完成。

**trackmini 1.1.0** 是原 minitrack 的正式新名称。技能目录、调用名和界面名称已统一。新入口为 [`skills/trackmini`](skills/trackmini/SKILL.md) 和 `$trackmini`。

[拍摄指南](skills/trackmini/references/filming.md) · [标记示例](skills/trackmini/references/marks.json) · [节省 token](skills/trackmini/references/budget.md) · [其他画法与模拟](skills/trackmini/references/options.md)

## 开始使用

需要 Python 3.9+、NumPy、OpenCV、带 qtrle 和 libx264 的 FFmpeg 6+ 及对应的 ffprobe。在仓库根目录运行以下命令。已有依赖时可跳过安装。使用其他 Python 环境时设置 `TRACKMINI_PYTHON`，也可以指定 `TRACKMINI_FFMPEG` 和 `TRACKMINI_FFPROBE`。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python
mkdir -p "$HOME/.codex/skills"
ln -s "$PWD/skills/trackmini" "$HOME/.codex/skills/trackmini"
```

在新会话中输入以下请求，并提供原片路径。有同一原片的标记可以一并提供。

> 用 $trackmini 只画球路，保留落地弹跳和滚动，不画杆头。严格保持原片色彩，无法核验时输出透明轨迹层。

也可直接在终端运行。预检默认只返回短摘要，选用 `--sheet` 才生成最多 12 帧的预览图。音频峰值仅供定位。原片已知时可用 `--start` 和 `--landing` 指定帧号。

```sh
.venv/bin/python skills/trackmini/scripts/inspect_clip.py input.mov --sheet review.jpg
sh skills/trackmini/scripts/render.sh input.mov trace.mov --ball-only --config marks.json
```

如果没有标记，可在图形桌面省略 `--config marks.json`。用 A/D 移动一帧，J/L 移动一秒。选静止球心、同帧旗杆根部、至少两个飞行点和首次落点，回车后保存 `trace.mov.json`。按[示例](skills/trackmini/references/marks.json)补入每一跳的最高点、重新触地点和滚动点，再以该 JSON 作为 `--config` 输出到新文件。示例坐标只用于说明格式。

## 两种交付方式

| 文件 | 适用条件 | 验收方式 |
| --- | --- | --- |
| `.mov` | 透明轨迹层，适合 HDR、HLG、Dolby Vision、10 位或色彩信息不全的原片 | qtrle ARGB，无声音。保留原片及音轨，将透明层按原尺寸从第 0 帧叠加，保持源项目色彩管理。逐帧核对时间戳与时长。 |
| `.mp4` | 可核验的 8 位、限幅、渐进、方形像素、BT.709 YUV 4:2:0 SDR 原片 | 使用无损 H.264 并复制首条音轨（若有）。逐帧校验时间、色彩标签、轨迹掩膜外的 Y 和未覆盖色度单元的 U/V。文件较大，需支持无损 H.264 的播放器。 |

通过 SDR 预检后才尝试合成。使用可写的新路径。校验失败不发布该 MP4。

```sh
sh skills/trackmini/scripts/render.sh input.mov verified.mp4 --ball-only --config marks.json
```

**强制保色**。分析时可以在副本上临时调亮或增强对比度。合成时只能把图形覆盖到未经调色的原片。图形范围外的亮度、饱和度、色相、对比度和原有色彩信息必须保持。无法验证时保留原片和透明层。透明层单独播放只有轨迹，后期再次编码的结果需另行验证。

## 1.1.0 技术更新

- `--ball-only` 只画蓝色球路。即使旧配置含杆头标记，也会关闭杆头、PIN 和地面投影。去掉该参数可使用原有的粉色球路和投影模式。
- 背景特征匹配与光流校正镜头运动。稀疏点使用局部候选搜索和曲线拟合。密集标记可设置 `lock_marks`，在稳定坐标中使用分段三次插值穿过标记。
- 在 `bounce.hops` 逐跳记录起落之间的最高点与再次触地点。按段拟合，保留触地拐点。`bounce.roll` 连接可见滚动位置。仅在明确设置时模拟。报告区分标记插值和模拟。
- 绘图和原片解码分离。透明层与来源时间戳逐帧比较。合成后校验底图。`输出路径.track.json` 保存参考坐标与校验结果，终端只打印摘要。
- 可复用同一原片的选点文件。预检、选点、渲染和验证均可脱离模型运行。脚本保留旧 Python 和 FFmpeg 环境变量兼容性，跳过无法验证保色的旧 App 引擎。

## 素材限制和测试

建议拍摄 4K/60 fps，机位在球手身后，固定曝光和焦段，击球前留 1–2 秒，落地后至少留 3 秒并拍到球停稳。保留画面中上部的固定背景。镜头切换、球被遮挡、严重过曝、时间戳缺失或高频变帧率可能导致无法处理。单机位二维球型为估计。看不到的落点不能作为实测。

```sh
.venv/bin/python -m unittest discover -s tests -v
```

[历史 golf-tracer CLI 说明 / Legacy CLI](docs/legacy-cli.md) 保留原有接口与英文说明。该入口可能转换 HDR，不用于 trackmini 保色交付。

[MIT License](LICENSE)
