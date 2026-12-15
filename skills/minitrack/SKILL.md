---
name: minitrack
description: 用 minitrack 1.0 在本机为单镜头高尔夫击球视频添加随变焦锁定的弹道、旗杆、地面投影、模拟双弹跳与滚动。适用于用户要求绘制高尔夫球路、复用标记或导出带弹道的 MP4。
---

# minitrack 1.0

使用随附的脚本。渲染完全在本地完成，无需模型 API。处理前检查原视频和对应标记，避免上传素材。仅分析挥杆姿势或讨论打法时无需渲染。

## 选择输入

- 使用单镜头、固定帧率、宽高均为偶数的 MOV 或 MP4。原片剪辑、旋转或缩放后重新标记。
- 优先采用同一原片保存的标记 JSON。需有 start、tee、pin、anchors。不要将输出的 track.json 当作标记，也不要套用其他影片的坐标。
- 没有标记时，可从清晰可见的原片逐帧定位，或在可交互的桌面上省略 --config 打开选点窗口。若无法辨认起球、旗杆或落点，向用户索取缺失标记，说明估算范围。不要在无显示环境启动交互窗口。

## 执行

以下命令以 Skill 所在目录为基准。用绝对路径传入视频、标记和新的输出文件名。运行前确保输出目录可写。

```sh
sh scripts/render.sh "/path/input.mov" "/path/output.mp4" --config "/path/marks.json"
```

若已安装 minitrack 1.0 Mac App，设置环境变量 MINITRACK_APP 指向实际的 minitrack.app 路径，即可使用内置离线引擎。否则使用 Python 3.9+、numpy、opencv-python 和含 libx264 的 FFmpeg。可设置 MINITRACK_PYTHON 指向虚拟环境的 Python，MINITRACK_FFMPEG 指向 FFmpeg。参数 --hand L 或 --hand R 可覆盖左手或右手配置。

## 标记规则

交互窗口用 A/D 移动一帧、J/L 移动一秒。点击起飞前最后一帧的球心和同帧旗杆根部。逐帧前进点击空中球心，最后一次点首次触地位置。至少两个飞行点加一个落点。起飞前几帧、弧顶前后和下降段宜密集标记。回车渲染，Esc 取消。交互标记保存为输出路径加 .json。

手工 JSON 中 start 为从 0 开始的整数帧号，tee、pin 为该帧的 [x,y]，anchors 是严格递增的 [整数帧号,x,y] 数组。各点使用各自原始帧左上角为原点的像素坐标。hand 取 R 或 L。可选 bounce.seconds 设为 0 关闭落地效果，bounce.opacity 默认 0.5。双弹跳和滚动建议预留至少 2.5 秒。

## 验收

检查 MP4 可播放、帧数与音轨符合原片，读取输出路径加 .track.json 的 shape 和 frames。复查弧顶是否连续、变焦时 PIN 是否对准旗杆、落地效果是否衔接。若有误配，补充对应原片标记并用新文件名重跑。交付成片和可复用的标记，说明球型为二维估计，投影与落地后运动为模拟。直接运行脚本或 App 无需对话，Codex 调用 Skill 仍使用对话额度。
