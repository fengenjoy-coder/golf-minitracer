"""Interpolate marked post-landing motion in the stabilized camera frame."""
import numpy as np


def marked_segments(options, contact, first, matrices, start, size):
    prev = first
    point = np.asarray(contact, dtype=float)
    segments = []

    def mark(row):
        nonlocal prev
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Expected [frame, x, y] after landing")
        frame, x, y = row
        if type(frame) is not int or not prev < frame < start + len(matrices):
            raise ValueError("Post-landing frames must increase and be inside the clip")
        if not (0 <= x < size[0] and 0 <= y < size[1]):
            raise ValueError("Post-landing mark outside image")
        prev = frame
        m = matrices[frame-start]
        return frame, np.linalg.solve(m[:2, :2], np.array([x, y])-m[:2, 2])

    for k, hop in enumerate(options.get('hops', []), 1):
        begin = prev
        peak, top = mark(hop['apex'])
        end, finish = mark(hop['land'])
        duration = end-begin
        t = np.linspace(0, 1, duration*8+1)[:, None]
        a = (peak-begin)/duration
        # Fit through all three time-stamped samples. Never smooth across contact.
        arc = point + t*(finish-point) + t*(1-t)*(top-point-a*(finish-point))/(a*(1-a))
        segments.append((f'bounce_{k}', duration, arc))
        point = finish

    if options.get('roll'):
        begin = prev
        times, pts = [0], [point]
        for row in options['roll']:
            end, p = mark(row)
            times.append(end-begin)
            pts.append(p)
        t = np.linspace(0, times[-1], times[-1]*8+1)
        arc = np.column_stack([np.interp(t, times, v) for v in np.asarray(pts).T])
        segments.append(('roll', times[-1], arc))
    return segments


def through_guides(times, xy, matrices):
    """Shape-preserving cubic through trusted screen positions, at 8 samples/frame."""
    points = np.array([np.linalg.solve(m[:2, :2], row-m[:2, 2])
                       for m,row in zip(matrices[times-times[0]], xy)])
    slopes = np.diff(points, axis=0) / np.diff(times)[:, None]
    a, b = slopes[:-1], slopes[1:]
    mid = np.divide(2*a*b, a+b, out=np.zeros_like(a), where=a*b>0)
    tangent = np.vstack([slopes[0], mid, slopes[-1]])
    t = np.arange((times[-1]-times[0])*8+1)/8 + times[0]
    i = np.clip(np.searchsorted(times,t)-1,0,len(times)-2)
    dt = (times[i+1]-times[i])[:, None]
    u = (t-times[i])[:, None]/dt
    path = points[i] + (points[i+1]-points[i])*u*u*(3-2*u)
    path += dt*u*(1-u)*((1-u)*tangent[i]-u*tangent[i+1])
    return path, np.arange(0,len(path),8)
