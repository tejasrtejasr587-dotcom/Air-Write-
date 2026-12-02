"""Single-line geometry. All fitting takes place in unmodified capture coordinates."""
from dataclasses import dataclass
import numpy as np

LEFT_MARGIN, WORD_GAP, TARGET_X_HEIGHT, BASELINE_Y = 48., 32., 56., 320.
WORD_PAUSE = .85


@dataclass(frozen=True)
class Mark:
    id: int
    raw_points: tuple
    word_id: int
    accent: bool
    is_dot: bool
    ended: float
    letter_gap: bool = False


def classify(points, dot, strokes, started, pending, snap):
    p = np.asarray(points)
    lo, hi = p.min(0), p.max(0)
    groups = {}
    for s in strokes:
        groups.setdefault(s.word_id, []).append(s)
    matches = []
    for wid, marks in groups.items():
        if snap and wid not in pending:
            continue  # The pad is reused; previous words no longer occupy this space.
        body = [v for m in marks if not m.accent and not m.is_dot for v in m.raw_points]
        if not body:
            continue
        b = np.asarray(body); left, top = b.min(0); right, bottom = b.max(0)
        h = max(8., bottom-top); x = (lo[0]+hi[0])/2
        bar = hi[0]-lo[0] <= .85*h and hi[1]-lo[1] <= max(3., .25*(hi[0]-lo[0]))
        if (dot or bar) and left-.15*h <= x <= right+.15*h and top-h <= hi[1] < bottom-.25*h:
            nearby = b[(abs(b[:,0]-x) <= max(4.,.25*h)) & (b[:,1] >= lo[1])]
            if len(nearby):
                matches.append((float(np.min(np.linalg.norm(nearby-p.mean(0),axis=1))), -wid, wid))
    if matches:
        return min(matches)[2], True
    if strokes:
        prev = strokes[-1]; current = groups[prev.word_id]
        b = np.array([v for m in current for v in m.raw_points]); h = max(12., np.ptp(b[:,1]))
        gap = max(lo[0]-b[:,0].max(), b[:,0].min()-hi[0], 0.)
        if prev.word_id in pending and started-prev.ended < WORD_PAUSE and gap <= max(24., h*.8):
            return prev.word_id, False
    return max(groups, default=-1)+1, False


def rotation(body):
    x, y = body.T
    if np.ptp(x) < 1:
        return np.eye(2)
    bins = np.minimum(15, ((x-x.min())*16/np.ptp(x)).astype(int))
    anchors = []
    for bucket in np.unique(bins):
        mask = bins == bucket
        anchors.append((np.median(x[mask]), np.percentile(y[mask], 90)))
    a = np.array(anchors); x,y = a.T
    slopes = [(y[j]-y[i])/(x[j]-x[i]) for i in range(len(x)) for j in range(i+1,len(x)) if x[j]-x[i] > np.ptp(x)*.2]
    slope = np.median(slopes) if slopes else 0.
    residual = y-slope*x; mid = np.median(residual)
    keep = abs(residual-mid) <= max(1., 2.5*np.median(abs(residual-mid)))
    if keep.sum() >= 3:
        slope = np.polyfit(x[keep], y[keep], 1)[0]
    theta = np.clip(np.arctan(slope), -np.deg2rad(25), np.deg2rad(25))
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def deslant(body_or_marks, *, rot=None, max_deg=18.):
    """Estimate bounded horizontal shear matrix correcting consistent italic stroke slant."""
    if rot is None:
        rot = np.eye(2)
    if isinstance(body_or_marks, np.ndarray):
        strokes = [body_or_marks]
    else:
        marks = list(body_or_marks)
        strokes = [m.raw_points for m in marks if not m.accent and not m.is_dot] or (
            [marks[0].raw_points] if marks else []
        )
    ratios, weights = [], []
    for raw in strokes:
        p = np.asarray(raw, dtype=float)
        if len(p) < 2:
            continue
        d = np.diff(p @ rot, axis=0)
        dx, dy = d[:, 0], d[:, 1]
        steep = np.abs(dy) >= np.maximum(1.5, 1.35 * np.abs(dx))
        if not np.any(steep):
            continue
        sign = np.where(dy[steep] < 0, -1., 1.)
        sx, sy = dx[steep] * sign, dy[steep] * sign
        ratios.append(sx / np.maximum(sy, 1e-6))
        weights.append(np.hypot(sx, sy))
    if not weights:
        return np.eye(2)
    r = np.concatenate(ratios)
    w = np.concatenate(weights)
    if float(w.sum()) < 8.:
        return np.eye(2)
    order = np.argsort(r)
    r_ord, w_ord = r[order], w[order]
    cum = np.cumsum(w_ord) / w_ord.sum()
    iqr = (cum >= 0.25) & (cum <= 0.75)
    if np.any(iqr):
        med = float(np.sum(r_ord[iqr] * w_ord[iqr]) / np.maximum(np.sum(w_ord[iqr]), 1e-6))
    else:
        med = float(r_ord[np.searchsorted(cum, 0.5)])
    if abs(med) < np.tan(np.deg2rad(1.2)):
        return np.eye(2)
    s = float(np.clip(-med, -np.tan(np.deg2rad(max_deg)), np.tan(np.deg2rad(max_deg))))
    return np.array([[1., 0.], [s, 1.]])


def pack(strokes, width, baseline=BASELINE_Y):
    groups = {}
    for s in strokes:
        groups.setdefault(s.word_id, []).append(s)
    out = {}; left = LEFT_MARGIN
    for marks in groups.values():
        body = np.array([p for m in marks if not m.accent and not m.is_dot for p in m.raw_points] or list(marks[0].raw_points))
        rot = rotation(body)
        shear = deslant(marks, rot=rot)
        xform = rot @ shear
        low, base = np.percentile((body@rot)[:,1], [15,85])
        scale = float(np.clip(TARGET_X_HEIGHT/max(1.,base-low),.18,2.))
        geom = {m.id: np.array(m.raw_points)@xform*scale for m in marks}
        dx = left-min(p[:,0].min() for p in geom.values()); dy = baseline-base*scale
        out.update({k:(p+[dx,dy], scale) for k,p in geom.items()})
        left = max(p[:,0].max()+dx for p in geom.values())+WORD_GAP
    zoom = min(1., max(1.,width-2*LEFT_MARGIN)/max(1.,left-WORD_GAP-LEFT_MARGIN))
    origin = np.array([LEFT_MARGIN,baseline])
    return {k:((p-origin)*zoom+origin, scale*zoom) for k,(p,scale) in out.items()}, zoom
