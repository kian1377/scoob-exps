"""Fit a circle to the curved edge of a D-shaped field-stop image.

Usage from your own code:

    from fit_dshape_circle import fit_dshape, plot_fit
    frame = fits.getdata("frame.fits")   # any 2D numpy array
    fit = fit_dshape(frame)
    print(fit.xc, fit.yc, fit.r)
    plot_fit(frame, fit)                 # origin="lower" by default, like ds9

By default xc, yc are offsets from the array's centre pixel, (ny//2, nx//2),
e.g. pixel (128, 128) of a 256x256 frame. Pass relative_to_center=False to get
absolute array indices instead; the absolute values are always available as
fit.xc_abs, fit.yc_abs.

x = column, y = row, so frame[row, col] -> (y, x). How you display the image
(origin 'upper' or 'lower') does not change the numbers.

Needs: numpy, scipy, scikit-image (matplotlib only for plot_fit).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from skimage import measure, morphology


@dataclass
class CircleFit:
    xc: float            # centre, column (px), relative to (ref_x, ref_y)
    yc: float            # centre, row (px), relative to (ref_x, ref_y)
    r: float             # radius (px); equals r_fixed if one was given
    xc_err: float        # 1-sigma statistical errors (px)
    yc_err: float
    r_err: float         # 0 if radius was fixed
    rms: float           # rms radial residual of arc points (px)
    n_points: int        # number of edge points used
    flat_edge: str       # side the flat edge faces, in array indices (top/bottom/left/right)
    threshold: float     # intensity threshold used on the blurred image
    xc_abs: float        # centre in absolute array indices (column, row)
    yc_abs: float
    ref_x: float         # reference point subtracted from xc_abs, yc_abs
    ref_y: float         #   (array centre pixel, or 0 if absolute)
    arc_x: np.ndarray = field(repr=False)   # arc points, absolute array indices
    arc_y: np.ndarray = field(repr=False)


def _kasa(x, y):
    """Algebraic circle fit, used as the starting guess."""
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    cx, cy, c = np.linalg.lstsq(A, x**2 + y**2, rcond=None)[0]
    return cx, cy, np.sqrt(c + cx**2 + cy**2)


# Inward normals (x, y) for a flat edge on each side, in array indices:
# 'top' = small row index, 'bottom' = large row, 'left' = small column, 'right' = large column.
_SIDE_NORMALS = {"top": (0.0, 1.0), "bottom": (0.0, -1.0),
                 "left": (1.0, 0.0), "right": (-1.0, 0.0)}


def _flat_edge_line(xx, yy):
    """Find the flat edge of a D from its convex outline, in any orientation.

    The flat edge is the longest straight side of the convex hull. Returns a
    point on that line and the unit normal pointing into the D.
    """
    from scipy.spatial import ConvexHull
    P = np.c_[xx, yy]
    V = P[ConvexHull(P).vertices]
    E = np.roll(V, -1, axis=0) - V
    i = np.hypot(E[:, 0], E[:, 1]).argmax()
    p0, d = V[i], E[i] / np.hypot(*E[i])
    n = np.array([-d[1], d[0]])
    if np.dot(P.mean(axis=0) - p0, n) < 0:       # make the normal point inward
        n = -n
    return p0, n


def _side_name(n):
    """Name of the array side a flat edge with inward normal n faces."""
    return max(_SIDE_NORMALS, key=lambda k: np.dot(_SIDE_NORMALS[k], n))


def fit_dshape(image, blur_sigma=2.0, threshold_frac=0.1, threshold=None,
               flat_edge="auto", edge_margin=None, r_fixed=None,
               background=None, ignore_border_blobs=True,
               relative_to_center=True):
    """Fit a circle to the curved edge of a D-shaped spot.

    Parameters
    ----------
    image : 2D array
        Raw camera frame (any numeric dtype). Averaging several frames first
        reduces speckle, which dominates the error.
    blur_sigma : float
        Gaussian blur in px before thresholding; about the speckle grain size.
    threshold_frac : float
        Threshold = background + threshold_frac * (peak - background), on the
        blurred image. Low values follow the outer edge where illumination is
        uneven. Ignored if `threshold` is given.
    threshold : float or None
        Absolute threshold on the blurred image (overrides threshold_frac).
    flat_edge : 'auto', 'top', 'bottom', 'left' or 'right'
        Where the flat edge is, in ARRAY INDICES: 'top' = small row index,
        'bottom' = large row, 'left' = small column, 'right' = large column.
        'auto' (default) takes the longest straight side of the blob's convex
        hull, so it works in any orientation, tilted ones included.
    edge_margin : float or None
        Edge points within this many px of the flat edge are dropped.
        None = max(2*blur_sigma, 15% of the D's depth from flat edge to arc).
    r_fixed : float or None
        If the stop radius in px is known, fix it and fit only the centre.
    background : 2D array, float or None
        Dark frame or level to subtract. None = use the image median.
    ignore_border_blobs : bool
        Skip bright regions touching the image border (e.g. the edge of the
        wide-field stop) when choosing the D.
    relative_to_center : bool
        True (default): xc, yc are offsets from the array's centre pixel
        (column nx//2, row ny//2; 128, 128 for a 256x256 frame).
        False: xc, yc are absolute array indices.

    Returns
    -------
    CircleFit
    """
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D array, got shape {img.shape}")
    img = img - (np.median(img) if background is None
                 else np.asarray(background, dtype=float))

    # 1. Blur out speckle and threshold relative to the peak.
    sm = ndi.gaussian_filter(img, blur_sigma)
    if threshold is None:
        threshold = threshold_frac * np.percentile(sm, 99.9)
    mask = sm > threshold

    # 2. Choose the D: the largest blob, skipping ones touching the border.
    lab, n = ndi.label(mask)
    if n == 0:
        raise RuntimeError("no pixels above threshold")
    sizes = np.bincount(lab.ravel()).astype(float)
    sizes[0] = 0
    if ignore_border_blobs:
        border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        sizes[border] = 0
        if sizes.max() == 0:
            raise RuntimeError("only blobs touching the image border were found")
    mask = ndi.binary_fill_holes(lab == sizes.argmax())
    hull = morphology.convex_hull_image(mask)   # bridges speckle notches

    # 3. Sub-pixel outline; find the flat edge and drop points near it.
    c = max(measure.find_contours(hull.astype(float), 0.5), key=len)
    yy, xx = c[:, 0], c[:, 1]
    if flat_edge == "auto":
        p0, n = _flat_edge_line(xx, yy)
        dist = (xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]   # depth into the D
    elif flat_edge in _SIDE_NORMALS:
        n = np.array(_SIDE_NORMALS[flat_edge])
        depth = xx * n[0] + yy * n[1]
        dist = depth - np.median(depth[depth < np.percentile(depth, 20)])
    else:
        raise ValueError("flat_edge must be 'auto', 'top', 'bottom', "
                         "'left' or 'right'")
    side = _side_name(n)
    if edge_margin is None:
        # D's depth from the flat edge to the far side of the arc
        edge_margin = max(2 * blur_sigma, 0.15 * dist.max())
    keep = dist > edge_margin
    x, y = xx[keep], yy[keep]
    if len(x) < 10:
        raise RuntimeError("too few arc points; reduce edge_margin")

    # 4. Geometric least-squares circle fit, seeded by the algebraic fit.
    x0, y0, r0 = _kasa(x, y)
    if r_fixed is None:
        res = least_squares(lambda p: np.hypot(x - p[0], y - p[1]) - p[2],
                            [x0, y0, r0])
    else:
        res = least_squares(lambda p: np.hypot(x - p[0], y - p[1]) - r_fixed,
                            [x0, y0])
    s2 = (res.fun**2).sum() / (len(x) - len(res.x))
    err = np.sqrt(np.diag(np.linalg.inv(res.jac.T @ res.jac) * s2))

    ny, nx = img.shape
    ref_x, ref_y = (nx // 2, ny // 2) if relative_to_center else (0, 0)
    xa, ya = float(res.x[0]), float(res.x[1])

    return CircleFit(
        xc=xa - ref_x, yc=ya - ref_y,
        r=float(res.x[2]) if r_fixed is None else float(r_fixed),
        xc_err=float(err[0]), yc_err=float(err[1]),
        r_err=float(err[2]) if r_fixed is None else 0.0,
        rms=float(np.sqrt(np.mean(res.fun**2))), n_points=len(x),
        flat_edge=side,
        threshold=float(threshold),
        xc_abs=xa, yc_abs=ya, ref_x=float(ref_x), ref_y=float(ref_y),
        arc_x=x, arc_y=y)


def plot_fit(image, fit, ax=None, origin="lower", zoom=False):
    """Overlay the fitted circle and the arc points used on the image.

    Shows the full image by default; zoom=True crops to the fitted circle.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots()
    img = np.asarray(image, float)
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(img, cmap="gray", origin=origin, vmin=lo, vmax=hi)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(fit.arc_x, fit.arc_y, ".", ms=2, color="gold", label="arc points used")
    # The image is drawn in absolute array indices, so plot the absolute centre.
    xa, ya = fit.xc_abs, fit.yc_abs
    ax.plot(xa + fit.r * np.cos(t), ya + fit.r * np.sin(t), "r-", lw=1,
            label="fitted circle")
    ax.plot(xa, ya, "r+", ms=12)
    if fit.ref_x or fit.ref_y:
        ax.plot(fit.ref_x, fit.ref_y, "x", color="cyan", ms=8,
                label="array centre (reference)")
    if zoom:
        pad = 0.5 * fit.r
        ax.set_xlim(xa - fit.r - pad, xa + fit.r + pad)
        ylim = (ya - fit.r - pad, ya + fit.r + pad)
        ax.set_ylim(ylim if origin == "lower" else ylim[::-1])
    else:
        # keep the full image in view even if the circle extends past its edge
        ny, nx = img.shape
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim((-0.5, ny - 0.5) if origin == "lower" else (ny - 0.5, -0.5))
    where = ("from array centre" if (fit.ref_x or fit.ref_y) else "absolute")
    ax.set_title(f"centre = ({fit.xc:.2f}, {fit.yc:.2f}) px {where}, "
                 f"R = {fit.r:.2f} px", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    return ax

