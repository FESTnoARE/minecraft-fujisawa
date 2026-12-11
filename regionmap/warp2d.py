"""2-D landmark compression for area maps.

The axis warp (region.AxisWarp) keeps whole bands through each landmark at true scale and
squashes the rest along one axis only, which shows as streaks across the whole map.

Here the plane is covered by a grid of triangles. Each one should become a similar (not
squashed) copy of itself at scale rho: 1 inside landmarks, 1/k outside, blended at the edges.
An exactly similar copy everywhere is impossible - the land right around a true-scale landmark
must be stretched along the landmark's outline - so the map minimises a distortion energy:

  outside landmarks: symmetric Dirichlet of F = J / rho  (|F|^2 + |F^-1|^2, 4 for a similarity,
                     infinite when a triangle collapses -> the map never folds)
  inside landmarks : W |J - I|^2  (true scale, north up)

starting from the axis warp (fold-free) and descending with L-BFGS. The unavoidable stretching
stays near the landmarks instead of running along bands.

Forward (metres -> warped metres) and inverse lookups are bilinear on regular grids; outside the
grids the map continues linearly with the outer scale.
"""

import math
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi

MAX_CELLS = 160  # grid cells along the longer side
LANDMARK_WEIGHT = 200.0
MAX_ITER = 400


def _rect_dist(X, Z, r):
    x0, z0, x1, z1 = r
    dx = np.maximum(np.maximum(x0 - X, X - x1), 0.0)
    dz = np.maximum(np.maximum(z0 - Z, Z - z1), 0.0)
    return np.hypot(dx, dz)


def _energy(P, nx, nz, h, rho_t, ins_t, W):
    """Distortion energy and gradient. P: (nx*nz*2,) vertex positions (x then z)."""
    PX = P[:nx * nz].reshape(nx, nz)
    PZ = P[nx * nz:].reshape(nx, nz)
    gX = np.zeros_like(PX)
    gZ = np.zeros_like(PZ)
    E = 0.0
    # two triangles per cell: A = (i,j)(i+1,j)(i,j+1), B = (i+1,j+1)(i,j+1)(i+1,j) with negated rest edges
    for tri, sgn in ((0, 1.0), (1, -1.0)):
        if tri == 0:
            s0 = (slice(None, -1), slice(None, -1))
            s1 = (slice(1, None), slice(None, -1))
            s2 = (slice(None, -1), slice(1, None))
        else:
            s0 = (slice(1, None), slice(1, None))
            s1 = (slice(None, -1), slice(1, None))
            s2 = (slice(1, None), slice(None, -1))
        a = (PX[s1] - PX[s0]) / (sgn * h)
        c = (PZ[s1] - PZ[s0]) / (sgn * h)
        b = (PX[s2] - PX[s0]) / (sgn * h)
        d = (PZ[s2] - PZ[s0]) / (sgn * h)
        rho, ins = rho_t[tri], ins_t[tri]
        det = a * d - b * c
        if det.min() <= 0:
            return 1e30, np.zeros_like(P)
        # symmetric Dirichlet of F = J / rho
        fa, fb, fc, fd = a / rho, b / rho, c / rho, d / rho
        sq = fa * fa + fb * fb + fc * fc + fd * fd
        D = det / (rho * rho)
        e_iso = sq + sq / (D * D) - 4.0
        k1 = 2.0 + 2.0 / (D * D)
        k2 = -2.0 * sq / (D * D * D)
        # dE/dF = k1 F + k2 cof(F), cof = [[d, -c], [-b, a]]; dE/dJ = dE/dF / rho
        ga = (k1 * fa + k2 * fd) / rho
        gb = (k1 * fb - k2 * fc) / rho
        gc = (k1 * fc - k2 * fb) / rho
        gd = (k1 * fd + k2 * fa) / rho
        # rigid true-scale term inside landmarks
        e_lm = W * ((a - 1) ** 2 + b * b + c * c + (d - 1) ** 2)
        wi = 1.0 - ins
        E += float(np.sum(wi * e_iso + ins * e_lm))
        ga = wi * ga + ins * 2 * W * (a - 1)
        gb = wi * gb + ins * 2 * W * b
        gc = wi * gc + ins * 2 * W * c
        gd = wi * gd + ins * 2 * W * (d - 1)
        f = 1.0 / (sgn * h)
        gX[s1] += ga * f
        gZ[s1] += gc * f
        gX[s2] += gb * f
        gZ[s2] += gd * f
        gX[s0] -= (ga + gb) * f
        gZ[s0] -= (gc + gd) * f
    return E, np.concatenate([gX.ravel(), gZ.ravel()])


def lbfgs(fg, x, max_iter=None, m=12, tol=1e-5):
    """L-BFGS with backtracking that never accepts a step into a fold (fg returns 1e30 there).
    Stops when the energy no longer drops by `tol` (relative) over 20 iterations."""
    max_iter = max_iter or MAX_ITER
    f, g = fg(x)
    S, Y = [], []
    hist = [f]
    it = 0
    for it in range(1, max_iter + 1):
        q = g.copy()
        al = []
        for s_, y_ in zip(reversed(S), reversed(Y)):
            a_ = s_ @ q / (y_ @ s_)
            al.append(a_)
            q -= a_ * y_
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        for (s_, y_), a_ in zip(zip(S, Y), reversed(al)):
            q += s_ * (a_ - y_ @ q / (y_ @ s_))
        dvec = -q
        slope = g @ dvec
        if slope >= 0:  # not a descent direction: restart with the gradient
            S, Y = [], []
            dvec, slope = -g, -(g @ g)
        t = 1.0
        while True:
            xn = x + t * dvec
            fn, gn = fg(xn)
            if fn <= f + 1e-4 * t * slope:
                break
            t *= 0.5
            if t < 1e-12:
                return x, it
        s_, y_ = xn - x, gn - g
        if y_ @ s_ > 1e-12:
            S.append(s_)
            Y.append(y_)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        x, f, g = xn, fn, gn
        hist.append(f)
        if len(hist) > 20 and hist[-21] - f <= tol * abs(f):
            break
    return x, it


def _keep_shape(fn, x, z):
    """Call fn on flat 1-D arrays (map_coordinates rejects 0-d input), reshape the results."""
    x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
    a, b = fn(x.ravel(), z.ravel())
    return np.reshape(a, x.shape), np.reshape(b, x.shape)


def _pl_interp(grid, X, Z):
    """Evaluate the grid's piecewise-linear map (same triangles as _energy) at points."""
    glx, glz, gh, gnx, gnz, gPX, gPZ = grid
    fx = np.clip((X - glx) / gh, 0, gnx - 1 - 1e-9)
    fz = np.clip((Z - glz) / gh, 0, gnz - 1 - 1e-9)
    i, j = np.floor(fx).astype(np.int64), np.floor(fz).astype(np.int64)
    u, v = fx - i, fz - j
    out = []
    for G in (gPX, gPZ):
        p00, p10, p01, p11 = G[i, j], G[i + 1, j], G[i, j + 1], G[i + 1, j + 1]
        a = p00 + u * (p10 - p00) + v * (p01 - p00)  # triangle A: (i,j)(i+1,j)(i,j+1)
        b = p11 + (1 - u) * (p01 - p11) + (1 - v) * (p10 - p11)  # triangle B
        out.append(np.where(u + v <= 1, a, b))
    return out


def _pl_interp_j(grid, X, Z):
    """Like _pl_interp, plus the triangle's Jacobian (a, b, c, d) = d(PX, PZ)/d(x, z)."""
    glx, glz, gh, gnx, gnz, gPX, gPZ = grid
    fx = np.clip((X - glx) / gh, 0, gnx - 1 - 1e-9)
    fz = np.clip((Z - glz) / gh, 0, gnz - 1 - 1e-9)
    i, j = np.floor(fx).astype(np.int64), np.floor(fz).astype(np.int64)
    u, v = fx - i, fz - j
    A = u + v <= 1
    out, jac = [], []
    for G in (gPX, gPZ):
        p00, p10, p01, p11 = G[i, j], G[i + 1, j], G[i, j + 1], G[i + 1, j + 1]
        out.append(np.where(A, p00 + u * (p10 - p00) + v * (p01 - p00),
                            p11 + (1 - u) * (p01 - p11) + (1 - v) * (p10 - p11)))
        jac.append(np.where(A, (p10 - p00) / gh, (p11 - p01) / gh))  # d/dx
        jac.append(np.where(A, (p01 - p00) / gh, (p11 - p10) / gh))  # d/dz
    return out[0], out[1], jac


def _groups(rects, margin=0.0):
    """Merge landmark rectangles that overlap or are closer than `margin`: each group moves as
    one rigid piece (the land between close landmarks stays at true scale)."""
    rects = [tuple(r) for r in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                if max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3]) < margin:
                    rects[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    rects.pop(j)
                    merged = True
                    break
            if merged:
                break
    return rects


def _solve(lo_x, lo_z, h, nx, nz, rects, k, blend, P_init):
    """Minimise the distortion on one grid. Vertices inside a landmark are not free: they are
    the original position plus one shared translation per landmark (exactly true scale, north up)."""
    qx, qz = lo_x + np.arange(nx) * h, lo_z + np.arange(nz) * h
    QX, QZ = np.meshgrid(qx, qz, indexing="ij")
    ins_t, rho_t = [], []
    b = max(blend, h)
    for off in ((1 / 3, 1 / 3), (2 / 3, 2 / 3)):
        CX, CZ = np.meshgrid(qx[:-1] + off[0] * h, qz[:-1] + off[1] * h, indexing="ij")
        dist = np.full(CX.shape, np.inf)
        for r in rects:
            dist = np.minimum(dist, _rect_dist(CX, CZ, r))
        t = np.clip(1.0 - dist / b, 0.0, 1.0)
        ins = t * t * (3 - 2 * t)
        ins_t.append(ins)
        rho_t.append(1.0 / k + (1.0 - 1.0 / k) * ins)
    # Rigid vertices: near the landmark (one cell around it) and already moved by exactly the
    # landmark's translation in the start map - nothing has to move, so nothing can fold.
    member = np.full(QX.shape, -1, dtype=np.int64)
    PX0, PZ0 = P_init[:nx * nz].reshape(nx, nz), P_init[nx * nz:].reshape(nx, nz)
    for gi, (x0, z0, x1, z1) in enumerate(rects):
        ci = int(np.clip(round(((x0 + x1) / 2 - lo_x) / h), 0, nx - 1))
        cj = int(np.clip(round(((z0 + z1) / 2 - lo_z) / h), 0, nz - 1))
        tx, tz = PX0[ci, cj] - QX[ci, cj], PZ0[ci, cj] - QZ[ci, cj]
        near = (QX > x0 - h) & (QX < x1 + h) & (QZ > z0 - h) & (QZ < z1 + h)
        exact = (np.abs(PX0 - QX - tx) < 1e-6 * h) & (np.abs(PZ0 - QZ - tz) < 1e-6 * h)
        member[near & exact] = gi
    free = (member < 0).ravel()
    mem = member.ravel()
    ng = len(rects)
    nv = nx * nz
    qxr, qzr = QX.ravel(), QZ.ravel()

    def full(x):
        nf = int(free.sum())
        px = np.empty(nv)
        pz = np.empty(nv)
        px[free], pz[free] = x[:nf], x[nf:2 * nf]
        tx, tz = x[2 * nf:2 * nf + ng], x[2 * nf + ng:]
        fixed = ~free
        px[fixed] = qxr[fixed] + tx[mem[fixed]]
        pz[fixed] = qzr[fixed] + tz[mem[fixed]]
        return np.concatenate([px, pz])

    def fg(x):
        P = full(x)
        E, g = _energy(P, nx, nz, h, rho_t, ins_t, 20.0)
        gx, gz = g[:nv], g[nv:]
        fixed = ~free
        gtx = np.bincount(mem[fixed], weights=gx[fixed], minlength=ng)
        gtz = np.bincount(mem[fixed], weights=gz[fixed], minlength=ng)
        return E, np.concatenate([gx[free], gz[free], gtx, gtz])

    px0, pz0 = P_init[:nv], P_init[nv:]
    t0x = np.array([(px0 - qxr)[mem == gi][0] if np.any(mem == gi) else 0.0 for gi in range(ng)])
    t0z = np.array([(pz0 - qzr)[mem == gi][0] if np.any(mem == gi) else 0.0 for gi in range(ng)])
    x0 = np.concatenate([px0[free], pz0[free], t0x, t0z])
    if fg(x0)[0] >= 1e29:  # rigid snapping folded something: fall back to the gradient-free start
        return P_init, 0
    x, it = lbfgs(fg, x0)
    return full(x), it


class Warp2D:
    def __init__(self, lo_x, hi_x, lo_z, hi_z, rects, compress, blend, solved=None):
        from .region import AxisWarp
        self.k = float(compress)
        if solved is not None:  # from the disk cache
            self.lo_x, self.lo_z, self.h, self.nx, self.nz = solved["grid"]
            self.nx, self.nz = int(self.nx), int(self.nz)
            self.PX, self.PZ, self.iterations = solved["PX"], solved["PZ"], 0
            self._build_inverse()
            return
        span = max(hi_x - lo_x, hi_z - lo_z)
        levels = (MAX_CELLS // 2, MAX_CELLS)
        # groups must be at least two coarse cells apart, or their rigid cells would collide
        rects = _groups(rects, margin=2 * max(span / levels[0], 5.0) + blend)
        self.groups = rects
        # coarse to fine: each level starts from the previous solution
        P, grid, self.iterations = None, None, 0
        for cells in levels:
            h = max(span / cells, 5.0)
            nx = int(math.ceil((hi_x - lo_x) / h)) + 1
            nz = int(math.ceil((hi_z - lo_z) / h)) + 1
            QX, QZ = np.meshgrid(lo_x + np.arange(nx) * h, lo_z + np.arange(nz) * h, indexing="ij")
            if P is None:  # start: the axis warp (never folds)
                # true scale over the rigid cells (landmark + one cell), so snapping them is exact
                m = h + blend  # its blend starts inside the band: widen it so the cells are exact
                ax = AxisWarp(lo_x - 1, hi_x + 1, [(r[0] - m, r[2] + m) for r in rects], self.k, blend)
                az = AxisWarp(lo_z - 1, hi_z + 1, [(r[1] - m, r[3] + m) for r in rects], self.k, blend)
                P0 = np.concatenate([ax.fwd(QX).ravel(), az.fwd(QZ).ravel()])
            else:
                # piecewise linear on the coarse triangles: refining a fold-free map stays fold-free
                P0 = np.concatenate([v.ravel() for v in _pl_interp(grid, QX, QZ)])
            P, it = _solve(lo_x, lo_z, h, nx, nz, rects, self.k, blend, P0)
            self.iterations += it
            grid = (lo_x, lo_z, h, nx, nz, P[:nx * nz].reshape(nx, nz), P[nx * nz:].reshape(nx, nz))
        self.lo_x, self.lo_z, self.h, self.nx, self.nz = lo_x, lo_z, h, nx, nz
        self.PX = P[:nx * nz].reshape(nx, nz)
        self.PZ = P[nx * nz:].reshape(nx, nz)
        ox, oz = self._fwd_grid(np.array([0.0]), np.array([0.0]))  # keep the origin at 0
        self.PX -= ox[0]
        self.PZ -= oz[0]
        jx = np.diff(self.PX, axis=0)[:, :-1]
        jz = np.diff(self.PZ, axis=1)[:-1, :]
        cx = np.diff(self.PZ, axis=0)[:, :-1]
        cz = np.diff(self.PX, axis=1)[:-1, :]
        if (jx * jz - cx * cz).min() <= 0:
            raise ValueError("2次元の圧縮で地図が折り返してしまいます。圧縮率を下げるか、境目のなめらかさを大きくしてください")
        self._build_inverse()

    # ------------------------------------------------------------ forward
    def _fwd_grid(self, mx, mz):
        fx = (np.asarray(mx, dtype=np.float64) - self.lo_x) / self.h
        fz = (np.asarray(mz, dtype=np.float64) - self.lo_z) / self.h
        cx = np.clip(fx, 0, self.nx - 1)
        cz = np.clip(fz, 0, self.nz - 1)
        # piecewise linear on the solver's triangles (fold-free, unlike bilinear on thin cells)
        grid = (self.lo_x, self.lo_z, self.h, self.nx, self.nz, self.PX, self.PZ)
        wx, wz = _pl_interp(grid, self.lo_x + cx * self.h, self.lo_z + cz * self.h)
        # beyond the grid: continue with the outer scale
        return wx + (fx - cx) * self.h / self.k, wz + (fz - cz) * self.h / self.k

    def fwd(self, mx, mz):
        return _keep_shape(self._fwd_grid, mx, mz)

    def _fwd_j(self, mx, mz):
        """Forward map and its Jacobian (a, b, c, d) at metres."""
        fx = (mx - self.lo_x) / self.h
        fz = (mz - self.lo_z) / self.h
        cx = np.clip(fx, 0, self.nx - 1)
        cz = np.clip(fz, 0, self.nz - 1)
        grid = (self.lo_x, self.lo_z, self.h, self.nx, self.nz, self.PX, self.PZ)
        wx, wz, (a, b, c, d) = _pl_interp_j(grid, self.lo_x + cx * self.h, self.lo_z + cz * self.h)
        out_x, out_z = fx != cx, fz != cz  # beyond the grid: outer scale
        a = np.where(out_x, 1 / self.k, a)
        c = np.where(out_x, 0.0, c)
        d = np.where(out_z, 1 / self.k, d)
        b = np.where(out_z, 0.0, b)
        return wx + (fx - cx) * self.h / self.k, wz + (fz - cz) * self.h / self.k, (a, b, c, d)

    # ------------------------------------------------------------ inverse
    def _build_inverse(self):
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree
        P = np.column_stack([self.PX.ravel(), self.PZ.ravel()])
        QX, QZ = np.meshgrid(self.lo_x + np.arange(self.nx) * self.h, self.lo_z + np.arange(self.nz) * self.h,
                             indexing="ij")
        Q = np.column_stack([QX.ravel(), QZ.ravel()])
        x0, z0 = P.min(axis=0)
        x1, z1 = P.max(axis=0)
        g = max(x1 - x0, z1 - z0) / (MAX_CELLS * 1.5)
        self.ilo_x, self.ilo_z, self.ih = x0, z0, g
        self.inx = int(math.ceil((x1 - x0) / g)) + 1
        self.inz = int(math.ceil((z1 - z0) / g)) + 1
        GX, GZ = np.meshgrid(x0 + np.arange(self.inx) * g, z0 + np.arange(self.inz) * g, indexing="ij")
        pts = np.column_stack([GX.ravel(), GZ.ravel()])
        q = LinearNDInterpolator(P, Q)(pts)
        bad = np.isnan(q[:, 0])
        if bad.any():  # outside the warped grid's hull: nearest vertex + outer scale
            _, nn = cKDTree(P).query(pts[bad])
            q[bad] = Q[nn] + (pts[bad] - P[nn]) * self.k
        self.IX = q[:, 0].reshape(GX.shape)
        self.IZ = q[:, 1].reshape(GX.shape)
        mc, ma = self._metric_exact(GX.ravel(), GZ.ravel())
        self.MC, self.MA = mc.reshape(GX.shape), ma.reshape(GX.shape)

    def _icoords(self, wx, wz):
        fx = (np.asarray(wx, dtype=np.float64) - self.ilo_x) / self.ih
        fz = (np.asarray(wz, dtype=np.float64) - self.ilo_z) / self.ih
        return fx, fz, np.clip(fx, 0, self.inx - 1), np.clip(fz, 0, self.inz - 1)

    def inv(self, wx, wz, newton=4):
        return _keep_shape(lambda a, b: self._inv(a, b, newton), wx, wz)

    def _inv(self, wx, wz, newton):
        fx, fz, cx, cz = self._icoords(wx, wz)
        mx = ndi.map_coordinates(self.IX, [cx, cz], order=1, mode="nearest") + (fx - cx) * self.ih * self.k
        mz = ndi.map_coordinates(self.IZ, [cx, cz], order=1, mode="nearest") + (fz - cz) * self.ih * self.k
        # the lookup grid is approximate where the map is strongly stretched: polish with Newton
        # steps on the exact forward map, so terrain (inverse) and features (forward) line up
        mx, mz = self._newton(wx, wz, mx, mz, newton, 1.0)
        # Newton can bounce between two triangles at a kink: damped steps for the few left over
        px, pz = self.fwd(mx, mz)
        bad = np.hypot(px - wx, pz - wz) > 2e-3 * self.h
        if bad.any():
            mx, mz = np.array(mx, copy=True), np.array(mz, copy=True)
            mx[bad], mz[bad] = self._newton(wx[bad], wz[bad], mx[bad], mz[bad], 30, 0.5)
        return mx, mz

    def _newton(self, wx, wz, mx, mz, steps, damp):
        for _ in range(steps):
            px, pz, (a, b, c, d) = self._fwd_j(mx, mz)
            det = a * d - b * c
            ok = np.abs(det) > 1e-12
            rx, rz = px - wx, pz - wz
            sdet = np.where(ok, det, 1.0)
            mx = np.where(ok, mx - damp * (d * rx - b * rz) / sdet, mx)
            mz = np.where(ok, mz - damp * (-c * rx + a * rz) / sdet, mz)
        return mx, mz

    def metric(self, wx, wz):
        return _keep_shape(self._metric, wx, wz)

    def _metric_exact(self, wx, wz):
        """(area scale c, anisotropy a) at warped coords from the exact forward Jacobian."""
        mx, mz = self._inv(wx, wz, 4)
        _, _, (a, b, c, d) = self._fwd_j(mx, mz)
        det = np.abs(a * d - b * c)
        fro = a * a + b * b + c * c + d * d
        disc = np.sqrt(np.maximum(fro * fro - 4 * det * det, 0.0))
        s1 = np.sqrt((fro + disc) / 2)
        s2 = np.sqrt(np.maximum((fro - disc) / 2, 0.0))
        scale = np.clip(np.sqrt(det), 0.2 / self.k, 2.0)  # sanity: never wildly off
        return scale, np.clip(s2 / np.maximum(s1, 1e-12), 0.0, 1.0)

    def _metric(self, wx, wz):
        """(c, a) looked up in a table made once on the inverse grid (cheap for small calls)."""
        _, _, cx, cz = self._icoords(wx, wz)
        return (ndi.map_coordinates(self.MC, [cx, cz], order=1, mode="nearest"),
                ndi.map_coordinates(self.MA, [cx, cz], order=1, mode="nearest"))


CACHE_VERSION = 1


@lru_cache(maxsize=8)
def cached(lo_x, hi_x, lo_z, hi_z, rects, compress, blend):
    """Regions are rebuilt often (estimates, every worker): solve each layout once, keep it in
    memory and on disk (data/cache/warp2d)."""
    import hashlib
    import io
    import os
    from pathlib import Path

    from .sources.cachefile import atomic_write
    key = hashlib.sha256(repr((CACHE_VERSION, MAX_CELLS, MAX_ITER, LANDMARK_WEIGHT, lo_x, hi_x, lo_z, hi_z,
                               rects, compress, blend)).encode()).hexdigest()[:24]
    base = Path(os.environ.get("REGIONMAP_DATA", Path(__file__).resolve().parents[1] / "data"))
    path = base / "cache" / "warp2d" / f"{key}.npz"
    if path.exists():
        try:
            d = np.load(path)
            return Warp2D(lo_x, hi_x, lo_z, hi_z, rects, compress, blend,
                          solved={"grid": d["grid"], "PX": d["PX"], "PZ": d["PZ"]})
        except (OSError, ValueError, KeyError):
            pass  # broken cache file: solve again
    w = Warp2D(lo_x, hi_x, lo_z, hi_z, rects, compress, blend)
    buf = io.BytesIO()
    np.savez(buf, grid=np.array([w.lo_x, w.lo_z, w.h, w.nx, w.nz], dtype=np.float64), PX=w.PX, PZ=w.PZ)
    try:
        atomic_write(path, buf.getvalue())
    except OSError:
        pass
    return w
