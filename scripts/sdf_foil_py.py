"""Reference 2D signed distance to Chine's parametric H105 section (`stdlib/sdf_foil.lam`).

Port of Chine/Sources/ChineGeometry/H105Section.swift, written over a small
second-order jet type so every curve comes with exact first and second
derivatives. The section is reparameterised by xi = u^2, u in [-1, 1], with
negative u on the lower surface, so the whole contour is one smooth curve
P(u) through the leading edge.

Two distance routines:
  sdf_reference(q)  global search on a dense u grid, then Newton to convergence
  sdf_kernel(q)     mirror of `h105Sdf2` in `stdlib/sdf_foil.lam`: on each side, the nearest
                    2 of 4 cell-centre samples start 10 trust-region Newton steps; the
                    nearest foot or trailing-edge corner wins, then the open-TE segment

Convergence study (`scripts/check_sdf_foil_py.py`: ten sections including zero/positive TE
camber and reflex camber, points out to 50 chords and around each section's evolute): the
worst normalised foot residual is ~1e-7, with no sign errors. Plain clamped Newton 2-cycles
on far-field points below the TE; Gauss-Newton in non-convex stretches crawls; one start per
side can settle on the wrong one of several near-equal local feet below a reflex section.
"""
import math
import numpy as np


# ---------------------------------------------------------------- jets
class J:
    """Value with first and second derivative with respect to one variable."""
    __slots__ = ("v", "d", "dd")

    def __init__(self, v, d=0.0, dd=0.0):
        self.v, self.d, self.dd = float(v), float(d), float(dd)

    @staticmethod
    def of(x):
        return x if isinstance(x, J) else J(x)

    def __add__(a, b):
        b = J.of(b); return J(a.v + b.v, a.d + b.d, a.dd + b.dd)
    __radd__ = __add__

    def __neg__(a):
        return J(-a.v, -a.d, -a.dd)

    def __sub__(a, b):
        return a + (-J.of(b))

    def __rsub__(a, b):
        return J.of(b) - a

    def __mul__(a, b):
        b = J.of(b)
        return J(a.v * b.v, a.d * b.v + a.v * b.d, a.dd * b.v + 2 * a.d * b.d + a.v * b.dd)
    __rmul__ = __mul__

    def recip(a):
        r = 1.0 / a.v
        return J(r, -a.d * r * r, 2 * a.d * a.d * r ** 3 - a.dd * r * r)

    def __truediv__(a, b):
        return a * J.of(b).recip()

    def __rtruediv__(a, b):
        return J.of(b) * a.recip()


def jsqrt(a):
    a = J.of(a)
    s = math.sqrt(a.v)
    return J(s, a.d / (2 * s), a.dd / (2 * s) - a.d * a.d / (4 * s ** 3))


def val(x):
    return x.v if isinstance(x, J) else float(x)


def ipow(x, n):
    r = 1.0
    for _ in range(n):
        r = r * x
    return r


# ---------------------------------------------------------------- H105
BT = [0.095931, 0.101461, 0.207744, 0.141241, 0.214563, 0.105691]
BNOSE = 0.199820
BC = [0.080249, -0.003853, 0.105852, 0.032940, 0.154909]
C5 = [1, 5, 10, 10, 5, 1]
C4 = [1, 4, 6, 4, 1]
ETA_T0 = 0.379438116534871
T0 = 0.125780798001186
ETA_C0 = 0.645935633293794
F0 = 0.016827654576420


class H105:
    def __init__(self, thickness=T0, xThickness=ETA_T0, camber=F0, xCamber=ETA_C0,
                 leRadius=None, teWedgeAngleDeg=None, leCamberAngleDeg=None,
                 teCamberAngleDeg=None, teThickness=0.0):
        self.camber, self.teThickness = camber, teThickness
        # camberCoeffs
        gC = (ETA_C0 * (1 - xCamber)) / (xCamber * (1 - ETA_C0))
        sC = camber / F0
        tLE = math.tan(math.radians(leCamberAngleDeg)) if leCamberAngleDeg is not None else gC * sC * BC[0]
        tTE = math.tan(math.radians(teCamberAngleDeg)) if teCamberAngleDeg is not None else -(sC * BC[4]) / gC
        self.gC, self.sC = gC, sC
        self.dmLE = tLE / gC - sC * BC[0]
        self.dmTE = -gC * tTE - sC * BC[4]
        # thicknessCoeffs
        gT = (ETA_T0 * (1 - xThickness)) / (xThickness * (1 - ETA_T0))
        sT = thickness / T0
        cosLE = 1.0 / math.hypot(1.0, tLE)
        if leRadius is not None:
            b0 = math.sqrt(2 * leRadius / cosLE)
            self.daLE = b0 / math.sqrt(gT) - sT * BT[0]
        else:
            self.daLE = 0.0
        if teWedgeAngleDeg is not None:
            th = math.tan(0.5 * math.radians(teWedgeAngleDeg))
            self.dsTE = gT * (th + 0.5 * teThickness) - sT * BT[5]
        else:
            self.dsTE = 0.0
        self.gT, self.sT = gT, sT

    # Camber line as a function of xi (float or jet): returns (yc, dyc/dxi).
    def camber_line(self, xi):
        g = self.gC
        den = 1 + (g - 1) * xi
        eta = g * xi / den
        deta = g / (den * den)
        om = 1 - eta
        s = 0.0; ds = 0.0
        for k in range(5):
            b = BC[k] * C4[k] * ipow(eta, k) * ipow(om, 4 - k)
            s = s + b
            ds = ds + b * (k + 1.0 - 6.0 * eta)
        yc = self.sC * (eta * om * s)
        dyc = self.sC * ds
        if val(eta) <= ETA_C0:
            q = 1 - eta / ETA_C0
            yc = yc + self.dmLE * eta * q * q * q
            dyc = dyc + self.dmLE * q * q * (1 - 4 * eta / ETA_C0)
        else:
            sg = (eta - ETA_C0) / (1 - ETA_C0)
            yc = yc + self.dmTE * (1 - eta) * sg * sg * sg
            dyc = dyc + self.dmTE * sg * sg * (3 - 4 * sg)
        return yc, dyc * deta

    # Signed half thickness at u (xi = u^2): sign(u) * yt(u^2), smooth through u = 0.
    def signed_half_thickness(self, u):
        g = self.gT
        xi = u * u
        den = 1 + (g - 1) * xi
        eta = g * xi / den
        om = 1 - eta
        sgn = 1.0 if val(u) >= 0 else -1.0
        su_sqrt_eta = u * jsqrt(g / den) if isinstance(u, J) else u * math.sqrt(g / den)
        s = 0.0
        for k in range(6):
            s = s + BT[k] * C5[k] * ipow(eta, k) * ipow(om, 5 - k)
        y = self.sT * (su_sqrt_eta * om * s + sgn * BNOSE * eta * ipow(om, 6))
        y = y + sgn * 0.5 * self.teThickness * xi
        if val(eta) <= ETA_T0:
            q = 1 - eta / ETA_T0
            y = y + self.daLE * su_sqrt_eta * q * q * q
        else:
            sg = (eta - ETA_T0) / (1 - ETA_T0)
            y = y + sgn * self.dsTE * (1 - eta) * sg * sg * sg
        return y

    # Surface point P(u) as (x, z), each a jet if u is.
    def P(self, u):
        xi = u * u
        yc, dyc = self.camber_line(xi)
        Y = self.signed_half_thickness(u)
        h = jsqrt(1 + dyc * dyc) if isinstance(u, J) else math.sqrt(1 + dyc * dyc)
        return xi - Y * dyc / h, yc + Y / h

    # Same ordering as H105Section.contour, for the fixture check.
    def contour(self, n):
        beta = np.linspace(0, math.pi, n + 1)
        xi = 0.5 * (1 - np.cos(beta))
        pts = []
        for k in range(n, 0, -1):
            pts.append(self.P(-math.sqrt(xi[k])))
        for k in range(n + 1):
            pts.append(self.P(math.sqrt(xi[k])))
        return np.array(pts)


# ---------------------------------------------------------------- distance
def _foot_newton(sec, q, u, steps, b0=0.25, tol=0.0):
    """Newton on f(u) = (P(u) - q) . P'(u), clamped to [-1, 1], with a trust region: each step is at most
    b, and b halves whenever f changes sign (the step overshot the foot). Without it, far-field points
    whose foot is on a flat stretch of the curve 2-cycle between two u's. Where the distance is not convex
    (q beyond the centre of curvature of a concave stretch) the step is a full b downhill: Gauss-Newton
    there crawls away from the local maximum at ~1e-3 per step."""
    b, fprev = b0, 0.0
    for _ in range(steps):
        x, z = sec.P(J(u, 1.0, 0.0))
        rx, rz = x.v - q[0], z.v - q[1]
        f = rx * x.d + rz * z.d
        s2 = x.d ** 2 + z.d ** 2
        fp = s2 + rx * x.dd + rz * z.dd
        if f * fprev < 0:
            b *= 0.5
        fprev = f
        if fp > 1e-14 * s2:
            du = max(-b, min(b, -f / fp))
        else:
            du = -b if f >= 0 else b
        u = min(1.0, max(-1.0, u + du))
        if abs(du) < tol:
            break
    return u


def foot_residual(sec, q, u):
    """Normalised foot-point residual: the cosine between P - q and the tangent, times |P - q| when that is
    below one chord. Zero at a trailing-edge end (u = +-1). Mirrors `h105FootResidual`."""
    if abs(u) >= 1.0:
        return 0.0
    x, z = sec.P(J(u, 1.0, 0.0))
    rx, rz = x.v - q[0], z.v - q[1]
    return (rx * x.d + rz * z.d) / (math.hypot(x.d, z.d) * max(math.hypot(rx, rz), 1.0))


def _classify(sec, q, u):
    """Signed distance and gradient from foot point u on the curve (plus TE corners).

    At an interior foot point q - P is along the normal, so phi = (q - P) . n: the sign comes for free and
    there is no sqrt(|q - P|^2) to differentiate at |q - P| = 0."""
    x, z = sec.P(J(u, 1.0, 0.0))
    dx, dz = q[0] - x.v, q[1] - z.v
    # Outward normal of the curve run lower TE -> LE -> upper TE: (-z', x').
    def nrm(uu):
        a, b = sec.P(J(uu, 1.0, 0.0))
        l = math.hypot(a.d, b.d)
        return -b.d / l, a.d / l
    if abs(u) < 1.0:
        n = nrm(u)
        return dx * n[0] + dz * n[1], n
    # Trailing-edge corner: inside only if inside both adjacent faces.
    n1 = nrm(u)
    if sec.teThickness > 0:
        ex, ez = te_segment(sec)
        tx, tz = ez[0] - ex[0], ez[1] - ex[1]
        l = math.hypot(tx, tz)
        n2 = (-tz / l, tx / l)
    else:
        n2 = nrm(-u)
    inside = (dx * n1[0] + dz * n1[1] < 0) and (dx * n2[0] + dz * n2[1] < 0)
    s = -1.0 if inside else 1.0
    d = math.sqrt(max(dx * dx + dz * dz, 1e-28))
    return s * d, (s * dx / d, s * dz / d)


def te_segment(sec):
    """Segment from the upper TE point to the lower TE point (outward normal +x)."""
    return sec.P(1.0), sec.P(-1.0)


def _segment(q, a, b):
    ax, az = a; bx, bz = b
    tx, tz = bx - ax, bz - az
    t = ((q[0] - ax) * tx + (q[1] - az) * tz) / (tx * tx + tz * tz)
    t = min(1.0, max(0.0, t))
    px, pz = ax + t * tx, az + t * tz
    return math.hypot(q[0] - px, q[1] - pz), t, (px, pz)


def _with_te(sec, q, phi, g):
    if sec.teThickness <= 0:
        return phi, g
    a, b = te_segment(sec)
    d, t, p = _segment(q, a, b)
    if d < abs(phi) and 0 < t < 1:
        # Interior of the segment: signed projection on its unit normal (+x side outward).
        n = (-(b[1] - a[1]), b[0] - a[0]); l = math.hypot(*n); n = (n[0] / l, n[1] / l)
        return (q[0] - p[0]) * n[0] + (q[1] - p[1]) * n[1], n
    return phi, g


_U_GRID = np.linspace(-1, 1, 8001)


def sdf_reference(sec, q, cache={}):
    key = id(sec)
    if key not in cache:
        cache[key] = (sec, np.array([sec.P(u) for u in _U_GRID]))
    pts = cache[key][1]
    d2 = (pts[:, 0] - q[0]) ** 2 + (pts[:, 1] - q[1]) ** 2
    # Newton from the best grid sample on each side of the LE, then the nearer foot. One global argmin would
    # always take u = -1 when a closed TE (P(-1) = P(+1)) is the nearest sample, and miss an upper-surface foot.
    mid = len(_U_GRID) // 2
    best = None
    for lo, hi in ((0, mid + 1), (mid, len(_U_GRID))):
        i = lo + int(np.argmin(d2[lo:hi]))
        u = _foot_newton(sec, q, float(_U_GRID[i]), 50, tol=1e-15)
        x, z = sec.P(u)
        e = (x - q[0]) ** 2 + (z - q[1]) ** 2
        if best is None or e < best[0]:
            best = (e, u)
    return _with_te(sec, q, *_classify(sec, q, best[1]))


def sdf_kernel(sec, q, seeds=4, newton_steps=10, starts=2):
    """Mirror of `h105Sdf2`. On each side of the leading edge, sample the cell centres u = +-(k + 1/2) / seeds,
    run `newton_steps` trust-region Newton steps from the `starts` nearest, keep the nearest of those feet and
    the two trailing-edge corners, then the open-TE segment. Returns (phi, grad, u*).

    Two starts per side: far below an S-cambered (reflex) section the lower surface has several local feet
    within 0.1% of each other in distance, and one start can settle on the wrong one, even on the upper
    surface (a sign flip ~19 chords below the foil)."""
    def d2(u):
        x, z = sec.P(u)
        return (x - q[0]) ** 2 + (z - q[1]) ** 2
    best = None
    for side in (1.0, -1.0):
        # Nearest first; ties keep the sample nearer the LE (matches the lam fold's strict comparisons).
        us = sorted((side * (k + 0.5) / seeds for k in range(seeds)), key=d2)[:starts]
        for u0 in us:
            u = _foot_newton(sec, q, u0, newton_steps, b0=1.0 / seeds)
            if best is None or d2(u) < best[0]:
                best = (d2(u), u)
    for uc in (1.0, -1.0):
        if d2(uc) < best[0]:
            best = (d2(uc), uc)
    u = best[1]
    phi, g = _with_te(sec, q, *_classify(sec, q, u))
    return phi, g, u


# ---------------------------------------------------------------- lam parameters
PARAM_FIELDS = ("thickness", "xThickness", "camber", "xCamber", "leRadius", "teWedge",
                "leCamberAngle", "teCamberAngle", "teThickness",
                "hasLeRadius", "hasTeWedge", "hasLeCamberAngle", "hasTeCamberAngle")


def lam_params(sec_kwargs):
    """`H105Params` field values (angles in radians, override flags) for H105(**sec_kwargs)."""
    k = dict(sec_kwargs)
    def opt(name, conv=lambda v: v):
        v = k.get(name)
        return (0.0, 0.0) if v is None else (conv(v), 1.0)
    le_r, has_le_r = opt("leRadius")
    te_w, has_te_w = opt("teWedgeAngleDeg", math.radians)
    le_a, has_le_a = opt("leCamberAngleDeg", math.radians)
    te_a, has_te_a = opt("teCamberAngleDeg", math.radians)
    return [k.get("thickness", T0), k.get("xThickness", ETA_T0), k.get("camber", F0),
            k.get("xCamber", ETA_C0), le_r, te_w, le_a, te_a, k.get("teThickness", 0.0),
            has_le_r, has_te_w, has_le_a, has_te_a]
