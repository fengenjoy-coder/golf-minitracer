#!/usr/bin/env python3
"""Color-managed decoding & encoding helpers for golf-tracer (Rec.709 SDR delivery).

Converts iPhone HLG (ARIB STD-B67 / BT.2020 / Dolby Vision 8.4 base layer) to Rec.709 SDR
with exact BT.2020 YUV matrix decoding, HLG EOTF, diffuse-white mapping, soft highlight
roll-off, and linear-light BT.2020 -> BT.709 gamut conversion.
"""
import json
import subprocess
import numpy as np

HLG_A = 0.17883277
HLG_B = 0.28466892
HLG_C = 0.55991073

M_2020_TO_709 = np.array([
    [ 1.6604910, -0.5876411, -0.0728499],
    [-0.1245505,  1.1328998, -0.0083494],
    [-0.0181508, -0.1005789,  1.1187297],
], dtype=np.float32)


def probe_color(video):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,color_primaries,color_transfer,color_space,color_range",
           "-of", "json", str(video)]
    info = json.loads(subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout)
    st = info["streams"][0]
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "primaries": st.get("color_primaries", "unknown"),
        "transfer": st.get("color_transfer", "unknown"),
        "space": st.get("color_space", "unknown"),
        "range": st.get("color_range", "unknown"),
    }


def is_hlg(meta):
    return meta.get("transfer") in ("arib-std-b67", "smpte2084") or meta.get("primaries") == "bt2020"


def hlg_eotf(e_prime):
    e = np.empty_like(e_prime)
    lo = e_prime <= 0.5
    e[lo] = (e_prime[lo] ** 2) / 3.0
    hi = ~lo
    e[hi] = (np.exp((e_prime[hi] - HLG_C) / HLG_A) + HLG_B) / 12.0
    return e


def rec709_oetf(lin):
    lin = np.clip(lin, 0.0, 1.0)
    out = np.empty_like(lin)
    lo = lin < 0.018
    out[lo] = 4.5 * lin[lo]
    hi = ~lo
    out[hi] = 1.099 * np.power(lin[hi], 0.45) - 0.099
    return out


def hlg2020_to_rec709_sdr(rgb_hlg, white_hlg=0.75, shoulder=4.0):
    """Non-linear HLG BT.2020 RGB float [0,1] -> Rec.709 SDR RGB float [0,1]."""
    e = hlg_eotf(np.clip(rgb_hlg, 0.0, 1.0))
    w_lin = float(hlg_eotf(np.array(white_hlg, dtype=np.float32)))
    lin = e * (0.90 / w_lin)
    lin709 = lin @ M_2020_TO_709.T
    over = lin709 > 0.90
    if np.any(over):
        x = (lin709[over] - 0.90) / (shoulder - 0.90)
        lin709[over] = 0.90 + 0.10 * (x / (1.0 + x))
    return rec709_oetf(np.maximum(lin709, 0.0))


def load_frames(video, color_mode="auto"):
    """Load all frames as BGR uint8 in Rec.709 SDR (color-managed when input is HLG/BT.2020)."""
    import cv2
    meta = probe_color(video)
    use_hlg = (color_mode == "hlg-to-rec709") or (color_mode == "auto" and is_hlg(meta))
    if not use_hlg:
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if abs(fps - round(fps)) < 0.05:
            fps = float(round(fps))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        return frames, fps, "sdr-passthrough"

    # ffmpeg autorotates to display orientation (matching OpenCV), decodes exact BT.2020 matrix
    # into packed 16-bit RGB (full range), then numpy performs HLG->Rec.709 SDR conversion.
    W, H = meta["width"], meta["height"]
    # Display dimensions swap if rotated 90/270; query ffmpeg's actual rawvideo frame size via a 1-frame probe
    vf = "scale=in_color_matrix=bt2020nc:in_range=tv:out_range=full,format=rgb48le"
    test = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
        stdout=subprocess.PIPE, check=True,
    ).stdout
    # Determine display W,H from rotation side data
    rot_cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream_side_data=rotation", "-of", "json", str(video)]
    rot_info = json.loads(subprocess.run(rot_cmd, stdout=subprocess.PIPE, check=True).stdout)
    rot = 0
    for sd in rot_info.get("streams", [{}])[0].get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    disp_w, disp_h = (H, W) if abs(rot) == 90 or abs(rot) == 270 else (W, H)
    frame_bytes = disp_w * disp_h * 6
    fps_cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=avg_frame_rate", "-of", "json", str(video)]
    fps_info = json.loads(subprocess.run(fps_cmd, stdout=subprocess.PIPE, check=True).stdout)
    num, den = fps_info["streams"][0]["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    if abs(fps - round(fps)) < 0.05:
        fps = float(round(fps))

    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf,
         "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
        stdout=subprocess.PIPE,
    )
    frames = []
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, dtype="<u2").reshape(disp_h, disp_w, 3)
            sdr = hlg2020_to_rec709_sdr(arr.astype(np.float32) / 65535.0)
            bgr = np.round(sdr[:, :, ::-1] * 255.0).astype(np.uint8)
            frames.append(bgr)
    finally:
        proc.stdout.close()
        proc.wait()
    return frames, fps, "hlg-bt2020-to-rec709-sdr"


def x264_rec709_args(width, height, fps):
    """ffmpeg output args for single-pass Rec.709 SDR H.264 from raw bgr24 stdin."""
    return [
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]


def x264_rec709_output_args(fps):
    return [
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-r", str(fps),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    ]


def prores_rec709_output_args(fps):
    return [
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-r", str(fps),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    ]
