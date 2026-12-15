"""Small local preflight. Images are opt-in analysis copies only."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp

import cv2 as cv
import numpy as np

from delivery import FF, can_flatten, probe


def candidate(video, seconds):
    """Peak 5 ms window. Music, speech or delayed audio can be misleading."""
    proc = sp.run([FF, '-v','error','-nostdin','-i',video,'-map','0:a:0',
                   '-ac','1','-ar','16000','-f','s16le','-'], capture_output=True)
    if proc.returncode:
        return None
    pcm = np.frombuffer(proc.stdout,'<i2').astype(np.float32)
    if len(pcm)<80 or not pcm.any():
        return None
    energy = np.square(pcm[:len(pcm)//80*80].reshape(-1,80)).mean(axis=1)
    return int(np.argmin(abs(seconds - energy.argmax()*.005)))


def contact_sheet(video, file, ids):
    cap = cv.VideoCapture(video)
    tiles = []
    try:
        for frame in ids:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(frame))
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot read frame {frame}')
            h,w = image.shape[:2]
            scale = min(320/w,320/h,1)
            thumb = cv.resize(image,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
            tile = cv.copyMakeBorder(thumb,24,0,0,0,cv.BORDER_CONSTANT)
            cv.putText(tile, str(frame),(6,18),cv.FONT_HERSHEY_SIMPLEX,.55,
                       (255,255,255),1,cv.LINE_AA)
            tiles.append(tile)
    finally:
        cap.release()
    while len(tiles)%4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]
    ok, jpg = cv.imencode('.jpg',np.vstack(rows))
    if not ok:
        raise ValueError('Cannot encode sheet')
    with file.open('xb') as f:
        f.write(jpg.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('--start', type=int, help='Last stationary frame, zero based')
    p.add_argument('--landing', type=int, help='First contact frame, zero based')
    p.add_argument('--sheet', type=Path, help='New .jpg for analysis only')
    args = p.parse_args()
    src, ticks = probe(args.video)
    seconds = np.array(ticks[:-1])*float(Fraction(src['time_base']))
    last = len(seconds)-1
    if any(i is not None and not 0<=i<=last for i in [args.start,args.landing]):
        p.error('Frame outside video')
    start = args.start if args.start is not None else candidate(args.video,seconds)
    meta = dict(frames=last+1, fps=round(float(Fraction(src['avg_frame_rate'])),3),
                pixel_format=src.get('pix_fmt'), transfer=src.get('color_transfer'),
                primaries=src.get('color_primaries'), sdr_eligible=can_flatten(src),
                start_hint=start, hint_source='user' if args.start is not None else
                'audio_peak' if start is not None else 'unknown')
    if args.sheet:
        if args.sheet.suffix.lower() not in ('.jpg','.jpeg'):
            p.error('Use a new JPG for the contact sheet')
        picks = [] if start is None else [start-1, start, start+1, start+4]
        if args.landing is not None:
            land = args.landing
            picks += [land-1,land,land+1,land+round(meta['fps']*.3),land+round(meta['fps']*.8)]
        picks.extend(np.linspace(start if start is not None else 0,last,13-len(picks),dtype=int)[1:])
        ids = sorted({int(np.clip(i,0,last)) for i in picks})
        contact_sheet(args.video,args.sheet,ids)
        meta.update(sheet=str(args.sheet), sample_frames=ids)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
