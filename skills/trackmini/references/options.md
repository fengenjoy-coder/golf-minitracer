# 其他画法与模拟

[English](options.en.md) · **简体中文**

## 显示旗杆和投影

去掉命令中的 `--ball-only` 和[标记文件](marks.json)中的 `lock_marks` 后，显示粉色球路、PIN 和地面投影。投影为屏幕空间估计。用 `--hand L` 或 `--hand R` 指定惯用手，影响球型标签。旗杆点应取旗杆与地面相交处。

只有用户明确要求杆头轨迹时，再把以下对象合入标记文件。按时间顺序标记至少两个可见杆头中心，使用当前帧屏幕像素。duration 是拖尾秒数，color 为 RGB。击球前后加密，检查收杆淡出。`--ball-only` 会强制忽略 club。

```json
{"club":{"duration":0.21,"color":"#FFAD27","frames":[[80,608,1390],[81,604,1389],[82,596,1386]]}}
```

## 估计缺失的飞行或落地段

仅在用户明确要求模拟时使用。模拟不能作为实测依据。处理旧标记时检查是否遗留模拟选项。

- 首次落点可见但后续不可见时，可单独设置 `"bounce":{"simulate":true}`。这会模拟两次反弹和滚动，报告记录 `simulation`。旧配置中的正值 `bounce.seconds` 也会启用模拟。未授权时删除这些字段。实拍弹跳标记优先。
- 首次落点不可见时，可设置 `"completion":{"landing_frame":290,"landing":[510,842],"apex_height":750}`。landing 使用起飞参考帧坐标，apex_height 为高出起终点连线的像素量。anchors 只放实际可见的飞行点，估计落地帧必须在其后且在视频内。不要同时配置 bounce。输出标注 SIMULATED BALL FLIGHT。
- `.track.json` 中的 xy 为稳定后的参考帧坐标。它们不能直接当作原画面坐标输入。任何模拟都需在交付说明中列出。
