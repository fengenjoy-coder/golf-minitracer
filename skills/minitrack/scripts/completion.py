"""Explicit screen-space simulation for clips with no visible landing."""
import numpy as np


def complete(start, tee, anchors, landing_frame, landing, apex_height):
    """Return frame-indexed points and provenance; anchors are in reference coordinates.

    A quadratic baseline has an exact landing and a configurable rise above the
    launch-to-landing chord. Piecewise cubic residuals preserve supplied anchors
    with zero residual derivative at knots. No image detections are fabricated.
    """
    keys = np.asarray([[start, *tee], *anchors, [landing_frame, *landing]], float)
    if not np.isfinite(keys).all() or np.any(np.diff(keys[:,0]) <= 0) or not np.isfinite(apex_height) or apex_height <= 0:
        raise ValueError('Invalid completion marks')
    frames = np.arange(start, landing_frame + 1)
    def baseline(t):
        u = (np.asarray(t)-start)/(landing_frame-start)
        return np.asarray(tee)+u[:,None]*(np.asarray(landing)-tee)-np.stack([u*0,4*apex_height*u*(1-u)],axis=1)
    residual = keys[:,1:] - baseline(keys[:,0])
    j = np.clip(np.searchsorted(keys[:,0],frames)-1,0,len(keys)-2)
    u = (frames-keys[j,0])/(keys[j+1,0]-keys[j,0]); u = u*u*(3-2*u)
    path = baseline(frames)+(1-u[:,None])*residual[j]+u[:,None]*residual[j+1]
    sources = ['guide' if t==start or t in keys[1:-1,0] else 'simulation' for t in frames]
    return path,sources
