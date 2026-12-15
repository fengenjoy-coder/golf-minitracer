"""Separate an RGBA graphics pass from the original video. Fail closed on color drift."""
import contextlib
import json
import os
from fractions import Fraction
from pathlib import Path
import subprocess as sp
import tempfile

import numpy as np

FF = os.getenv('TRACKMINI_FFMPEG') or os.getenv('MINITRACK_FFMPEG') or 'ffmpeg'
PROBE = os.getenv('TRACKMINI_FFPROBE') or str(Path(FF).with_name('ffprobe'))
BASE = [FF, '-nostdin', '-v', 'error', '-xerror', '-n']
COLOR = ('pix_fmt', 'color_range', 'color_space', 'color_transfer', 'color_primaries',
         'chroma_location', 'sample_aspect_ratio')
SDR = ('yuv420p', 'tv', 'bt709', 'bt709', 'bt709')


def probe(path):
    cmd = [PROBE, '-v', 'error', '-select_streams', 'v:0', '-show_streams',
           '-show_entries', 'packet=pts,duration', '-of', 'json', str(path)]
    data = json.loads(sp.check_output(cmd))
    src = data['streams'][0]
    ticks = sorted((int(k['pts']), int(k.get('duration', 0))) for k in data['packets'])
    pts = [p for p, _ in ticks]
    if not pts or pts[0] != 0 or any(b <= a for a,b in zip(pts, pts[1:])):
        raise ValueError('Source needs unique timestamps starting at zero')
    last = int(src.get('duration_ts', 0)) - pts[-1]
    if last <= 0:
        last = ticks[-1][1]
    if last <= 0:
        raise ValueError('Missing last frame duration')
    return src, pts+[pts[-1]+last]


def can_flatten(src):
    # Even a lossless encoder cannot carry arbitrary dynamic color metadata.
    extra = [tag for tag in src.get('side_data_list', [])
             if tag.get('side_data_type') != 'Display Matrix']
    return (tuple(src.get(k) for k in COLOR[:5]) == SDR and not extra
            and src.get('sample_aspect_ratio', '1:1') == '1:1'
            and src.get('field_order', 'progressive') in ('unknown', 'progressive'))


def timing(src, times):
    tb = Fraction(src['time_base'])
    dt = np.diff(times)
    nominal = int(dt[-1])
    # Piecewise linear expression avoids silently replacing phone PTS with CFR.
    changes = np.flatnonzero(np.diff(dt))
    if len(changes) > 256:
        raise ValueError('Highly variable frame timing. Supply a time-aligned editing layer instead.')
    expr = str(int(dt[0]))+'*N'
    for i in changes:
        expr += f'+({dt[i+1]-dt[i]})*max(N-{i+1},0)'
    vf = f"settb={tb.numerator}/{tb.denominator},setpts='{expr}'"
    return str(1/(nominal*tb)), vf, ['-fps_mode','passthrough','-enc_time_base',
                                      f'{tb.numerator}:{tb.denominator}',
                                      '-video_track_timescale', str(tb.denominator)]


def rgba_layer(shape, painter):
    # Black/white mattes recover straight alpha even for anti-aliased strokes.
    black = np.zeros((*shape, 3), np.uint8)
    white = np.full_like(black, 255)
    painter(black)
    painter(white)
    alpha = 255 - np.clip(white[:,:,1].astype(np.int16)-black[:,:,1], 0, 255)
    out = np.zeros((*shape, 4), np.uint8)
    out[:,:,0] = alpha
    active = alpha > 0
    out[active,1:] = np.clip(np.rint(black[active,::-1].astype(float)*255 /
                                      alpha[active,None]), 0, 255).astype(np.uint8)
    return out


def check_time(original, result):
    src, t = original
    other, u = result
    if len(t) != len(u) or any(a*Fraction(src['time_base']) != b*Fraction(other['time_base'])
                               for a,b in zip(t,u)):
        raise RuntimeError('Frame timestamps or duration changed')


@contextlib.contextmanager
def raw(path, mask=False):
    cmd = BASE+['-i',str(path),'-map','0:v:0','-an','-fps_mode','passthrough']
    if mask:
        cmd += ['-vf','alphaextract']
    with sp.Popen(cmd+['-f','rawvideo','-'], stdout=sp.PIPE) as proc:
        try:
            yield proc.stdout
            if proc.stdout.read(1) or proc.wait():
                raise RuntimeError('Unexpected frames or decoder error')
        finally:
            if proc.poll() is None:
                proc.terminate()


def unchanged(a,b,mask):
    h,w = mask.shape
    n = w*h
    # Each 4:2:0 chroma sample belongs to the corresponding 2x2 luma cell.
    touched = mask.reshape(h//2,2,w//2,2).any(axis=(1,3)).ravel()
    change = a != b
    return not (np.any(change[:n] & ~mask.ravel()) or
                np.any(change[n:].reshape(2,-1) & ~touched))


def verify(video, master, overlay, shape, original):
    result = probe(master)
    check_time(original, result)
    if any(original[0].get(k) != result[0].get(k) for k in COLOR):
        raise RuntimeError('Color metadata, pixel format or aspect ratio changed')
    h,w = shape
    n = w*h
    with raw(video) as src, raw(master) as dst, raw(overlay,True) as masks:
        for i in range(len(original[1])-1):
            a,b = [np.frombuffer(s.read(n*3//2),np.uint8) for s in (src,dst)]
            mask = np.frombuffer(masks.read(n),np.uint8).reshape(h,w) != 0
            if len(a)!=n*3//2 or len(b)!=n*3//2 or not unchanged(a,b,mask):
                raise RuntimeError(f'Color check failed outside overlay at frame {i}')
    return {'frames_checked':len(original[1])-1,'outside_mask_differences':0,
            'color':{k:result[0].get(k) for k in COLOR},'timing_verified':True}


def flatten(video, layer, master, shape, original):
    if not can_flatten(original[0]):
        raise ValueError('Use .mov for a transparent layer. HDR or unverified color metadata.')
    _,_,sync = timing(*original)
    filters = ('[1:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[ink];'
               '[0:v:0][ink]overlay=format=yuv420:alpha=straight:repeatlast=0:eof_action=pass[v]')
    cmd = BASE+['-i',video,'-i',str(layer),'-filter_complex',filters,'-map','[v]',
                '-map','0:a:0?','-c:a','copy','-c:v','libx264','-qp','0',
                '-preset','veryfast','-pix_fmt','yuv420p','-colorspace','bt709',
                '-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
                '-movflags','+faststart']+sync+[str(master)]
    sp.run(cmd,check=True)
    return verify(video, master, layer, shape, original)


def deliver(video, output, shape, original, painter, first):
    dest = Path(output)
    h,w = shape
    fps, vf, sync = timing(*original)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        layer = Path(tmp)/'graphics.mov'
        cmd = BASE+['-f','rawvideo','-pix_fmt','argb','-s',f'{w}x{h}','-r',fps,
                    '-i','-','-vf',vf,'-an','-c:v','qtrle','-pix_fmt','argb']+sync+[str(layer)]
        blank = bytes(h*w*4)
        with sp.Popen(cmd, stdin=sp.PIPE) as enc:
            try:
                for i in range(len(original[1])-1):
                    if i<first:
                        enc.stdin.write(blank)
                    else:
                        enc.stdin.write(rgba_layer(shape, lambda fr:painter(fr,i)).data)
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Overlay encoding failed')
        check_time(original,probe(layer))
        if dest.suffix.lower()=='.mov':
            os.link(layer,dest)
            return {'mode':'alpha_only','timing_verified':True,'source_untouched':True}
        file = Path(tmp)/'verified.mp4'
        report = flatten(video,layer,file,shape,original)
        os.link(file,dest)
        return dict(mode='lossless_sdr', **report)
