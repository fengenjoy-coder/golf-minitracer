import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";

/**
 * PGA / ESPN 直播风球飞行追踪线（由粗到细 + 距离透明度衰减 + 地面透视投影 + 推近世界锁定）
 * 输入由 track_ball.py / render_ball_trace.py 生成的 remotion_props.json 驱动，纯确定性渲染。
 */
export interface BallTraceProps {
  uniformPath: [number, number][];
  frameTips: { frame: number; u: number }[];
  groundPath?: [number, number][];
  frameGrounds?: { frame: number; s: number }[];
  /** 镜头仿射矩阵 [a,b,c,d,e,f]（SVG matrix 顺序，ref->cur），用于 zoom/pan 世界锁定 */
  cameraMatrices?: { frame: number; matrix: [number, number, number, number, number, number] }[];
  sourceWidth: number;
  sourceHeight: number;
  impactFrame: number;
  endFrame: number;
  startFrame?: number;
  /** full: 从 lockStartFrame 起全时段世界锁定；landing: 仅落地后锁定 */
  lockMode?: "full" | "landing";
  lockStartFrame?: number;
  referenceFrame?: number;
  colorMode?: string;
  shotShape?: "draw" | "fade" | "hook" | "slice" | null;
  holdFrames?: number;
  fadeFrames?: number;
  wBase?: number;
  showShadow?: boolean;
}

const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0 + 1e-9)));
  return t * t * (3 - 2 * t);
};

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const C_BASE = [26, 92, 170];
const C_MID = [46, 123, 214];
const C_TIP = [130, 175, 220];

const colorAt = (rel: number) => {
  const rgb = (a: number[], b: number[], t: number) =>
    `rgb(${Math.round(lerp(a[0], b[0], t))},${Math.round(lerp(a[1], b[1], t))},${Math.round(lerp(a[2], b[2], t))})`;
  return rel < 0.85 ? rgb(C_BASE, C_MID, rel / 0.85) : rgb(C_MID, C_TIP, (rel - 0.85) / 0.15);
};

function sampleSeries<T extends { frame: number }>(arr: T[], f: number, key: keyof T): number {
  if (!arr.length) return 1;
  if (f <= arr[0].frame) return arr[0][key] as number;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i].frame === f) return arr[i][key] as number;
    if (arr[i].frame > f) {
      const p = arr[i - 1];
      const t = (f - p.frame) / (arr[i].frame - p.frame + 1e-9);
      return lerp(p[key] as number, arr[i][key] as number, t);
    }
  }
  return arr[arr.length - 1][key] as number;
}

type CamMatrix = [number, number, number, number, number, number];

function sampleCameraMatrix(arr: { frame: number; matrix: CamMatrix }[], f: number): CamMatrix | null {
  if (!arr.length) return null;
  if (f <= arr[0].frame) return arr[0].matrix;
  const last = arr[arr.length - 1];
  if (f >= last.frame) return last.matrix;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i].frame === f) return arr[i].matrix;
    if (arr[i].frame > f) {
      const p = arr[i - 1];
      const t = (f - p.frame) / (arr[i].frame - p.frame + 1e-9);
      return p.matrix.map((v, k) => lerp(v, arr[i].matrix[k], t)) as CamMatrix;
    }
  }
  return last.matrix;
}

function buildTaperedStrips(
  path: [number, number][],
  progress: number,
  sx: number,
  sy: number,
  sAvg: number,
  wBaseScaled: number,
  taper: number,
  alphaFn: (u: number) => number,
  colorFn: (rel: number) => string,
  stripsCount = 40,
) {
  const N = path.length;
  if (path.length < 2 || progress <= 0.002) return { strips: [], fullD: "" };
  const idx = Math.max(2, Math.min(N, Math.ceil(progress * (N - 1)) + 1));
  const pts: [number, number][] = [];
  const us: number[] = [];
  for (let i = 0; i < idx; i++) {
    const u = i / (N - 1);
    pts.push([path[i][0] * sx, path[i][1] * sy]);
    us.push(u);
  }
  if (idx < N) {
    const uPrev = (idx - 1) / (N - 1);
    const uNext = idx / (N - 1);
    const t = (progress - uPrev) / (uNext - uPrev + 1e-9);
    const a = path[idx - 1];
    const b = path[idx];
    pts[pts.length - 1] = [lerp(a[0], b[0], t) * sx, lerp(a[1], b[1], t) * sy];
    us[us.length - 1] = progress;
  }

  const left: [number, number][] = [];
  const right: [number, number][] = [];
  const tipZone = 0.1 * Math.max(progress, 0.05);
  for (let i = 0; i < pts.length; i++) {
    const pPrev = pts[Math.max(0, i - 1)];
    const pNext = pts[Math.min(pts.length - 1, i + 1)];
    let tx = pNext[0] - pPrev[0];
    let ty = pNext[1] - pPrev[1];
    const len = Math.hypot(tx, ty) + 1e-9;
    tx /= len;
    ty /= len;
    const body = wBaseScaled * (1.0 - taper * us[i]);
    const distTip = Math.max(0, progress - us[i]);
    const xTip = 1 - Math.min(1, distTip / tipZone);
    const tipFactor = Math.sqrt(Math.max(0, 1 - xTip * xTip));
    const baseFade = smoothstep(0, 0.025 * Math.max(progress, 0.05), us[i]);
    const halfW = (Math.max(1.5 * sAvg, body * tipFactor * baseFade) * 0.5);
    left.push([pts[i][0] - ty * halfW, pts[i][1] + tx * halfW]);
    right.push([pts[i][0] + ty * halfW, pts[i][1] - tx * halfW]);
  }

  const strips: { d: string; fill: string; opacity: number }[] = [];
  const stride = Math.max(1, Math.floor(left.length / stripsCount));
  for (let i = 0; i < left.length - 1; i += stride) {
    const j = Math.min(left.length - 1, i + stride);
    let sd = `M ${left[i][0].toFixed(2)} ${left[i][1].toFixed(2)}`;
    for (let k = i + 1; k <= j; k++) sd += ` L ${left[k][0].toFixed(2)} ${left[k][1].toFixed(2)}`;
    for (let k = j; k >= i; k--) sd += ` L ${right[k][0].toFixed(2)} ${right[k][1].toFixed(2)}`;
    sd += " Z";
    const rel = us[i] / Math.max(progress, 1e-6);
    const op = alphaFn(us[i]) * smoothstep(0, 0.02, rel);
    strips.push({ d: sd, fill: colorFn(rel), opacity: op });
  }

  let fullD = `M ${left[0][0].toFixed(2)} ${left[0][1].toFixed(2)}`;
  for (let i = 1; i < left.length; i++) fullD += ` L ${left[i][0].toFixed(2)} ${left[i][1].toFixed(2)}`;
  for (let i = right.length - 1; i >= 0; i--) fullD += ` L ${right[i][0].toFixed(2)} ${right[i][1].toFixed(2)}`;
  fullD += " Z";

  return { strips, fullD };
}

export const BallTrace: React.FC<BallTraceProps> = ({
  uniformPath,
  frameTips,
  groundPath,
  frameGrounds,
  cameraMatrices,
  sourceWidth,
  sourceHeight,
  impactFrame,
  endFrame,
  startFrame = 0,
  lockMode,
  lockStartFrame,
  holdFrames = 65,
  fadeFrames = 24,
  wBase = 17.25,
  showShadow = true,
}) => {
  const frame = useCurrentFrame();
  const { width, height } = useVideoConfig();
  const sx = width / sourceWidth;
  const sy = height / sourceHeight;
  const sAvg = (sx + sy) / 2;
  const srcFrame = frame + startFrame;

  if (srcFrame < impactFrame || uniformPath.length < 2) {
    return <AbsoluteFill style={{ background: "transparent" }} />;
  }

  const uTip = srcFrame <= endFrame ? sampleSeries(frameTips, srcFrame, "u") : 1.0;
  if (uTip <= 0.002) {
    return <AbsoluteFill style={{ background: "transparent" }} />;
  }

  // 3帧淡入 + 余弦减淡（Dissolve），两端速度连续避免闪动
  const fadeIn = smoothstep(0, 3, srcFrame - impactFrame);
  let fadeOut = 1.0;
  if (srcFrame > endFrame) {
    const dt = srcFrame - endFrame;
    const tOut = dt <= holdFrames ? 0 : Math.min(1, (dt - holdFrames) / Math.max(1, fadeFrames));
    fadeOut = 0.5 * (1 + Math.cos(Math.PI * tOut));
  }
  const globalAlpha = fadeIn * fadeOut;
  if (globalAlpha <= 0.002) {
    return <AbsoluteFill style={{ background: "transparent" }} />;
  }

  // 镜头仿射世界锁定（SVG matrix 为 src->dst）；旧契约（矩阵仅从 endFrame+1 开始）自动退化为落地后锁定
  let camTransform: string | undefined;
  if (cameraMatrices?.length) {
    const firstCamFrame = cameraMatrices[0].frame;
    const lockFrom =
      lockMode === "full"
        ? (lockStartFrame ?? impactFrame)
        : lockMode === "landing"
          ? endFrame + 1
          : Math.min(endFrame + 1, firstCamFrame);
    if (srcFrame >= lockFrom) {
      const m = sampleCameraMatrix(cameraMatrices, srcFrame);
      if (m) {
        const [a, b, c, d, e, f] = m;
        camTransform = `matrix(${a.toFixed(6)} ${b.toFixed(6)} ${c.toFixed(6)} ${d.toFixed(6)} ${e.toFixed(6)} ${f.toFixed(6)})`;
      }
    }
  }

  // 1. 飞行蓝线：整体粗度 +50%，随距离逐渐变细且透明度 0.96 -> 0.40
  const flight = buildTaperedStrips(
    uniformPath, uTip, sx, sy, sAvg, wBase * sAvg, 0.75,
    (u) => 0.96 - 0.56 * u,
    colorAt,
    44,
  );

  // 2. 地面投影：随水平进度 s 同步生长，柔和冷蓝暗影
  let shadow: { strips: { d: string; fill: string; opacity: number }[]; fullD: string } | null = null;
  if (showShadow && groundPath && groundPath.length > 1) {
    const sTip = frameGrounds ? sampleSeries(frameGrounds, Math.min(srcFrame, endFrame), "s") : uTip;
    shadow = buildTaperedStrips(
      groundPath, sTip, sx, sy, sAvg, wBase * 0.80 * sAvg, 0.70,
      (s) => 0.62 * (1.0 - 0.68 * s) * smoothstep(0, 0.04, sTip),
      () => "#132D47",
      32,
    );
  }

  return (
    <AbsoluteFill style={{ background: "transparent" }}>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ display: "block" }}>
        <defs>
          <filter id="pgaTraceSoft" x="-15%" y="-15%" width="130%" height="130%">
            <feGaussianBlur stdDeviation={1.5 * sAvg} />
          </filter>
          <filter id="pgaTraceGlow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation={6.5 * sAvg} />
          </filter>
          <filter id="pgaShadowSoft" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation={0.9 * sAvg} />
          </filter>
        </defs>
        <g transform={camTransform} opacity={globalAlpha}>
          {shadow && shadow.fullD && (
            <g filter="url(#pgaShadowSoft)" shapeRendering="crispEdges">
              {shadow.strips.map((st, i) => (
                <path key={`sh-${i}`} d={st.d} fill={st.fill} opacity={st.opacity} />
              ))}
            </g>
          )}
          {flight.fullD && (
            <>
              <path d={flight.fullD} fill="#2E7BD6" opacity={0.20} filter="url(#pgaTraceGlow)" />
              <g filter="url(#pgaTraceSoft)" shapeRendering="crispEdges">
                {flight.strips.map((st, i) => (
                  <path key={`fl-${i}`} d={st.d} fill={st.fill} opacity={st.opacity} />
                ))}
              </g>
            </>
          )}
        </g>
      </svg>
    </AbsoluteFill>
  );
};
