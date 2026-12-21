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


# ---------------------------------------------------------------- 3D finite-span foil, OBB early-out & hybrid CSG

def quat_to_rot_transpose_py(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))


def _mat3_mul_vec(m, v):
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_transpose_mul_vec(m, v):
    return (
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    )


def _fold_axis_full(coord, sym_val, demi):
    d_outer = coord - sym_val
    if d_outer < 0.0:
        c1 = sym_val - d_outer
        f1 = -1.0
    else:
        c1 = coord
        f1 = 1.0
    c2 = c1 - demi
    delta = c2 - sym_val
    if delta < 0.0:
        return sym_val - delta, f1 * -1.0
    return c2, f1


def _fold_body_point(b_pt, sym_axis, sym_val, demi):
    flips = [1.0, 1.0, 1.0]
    out = list(b_pt)
    if sym_axis in (0, 1, 2):
        out[sym_axis], flips[sym_axis] = _fold_axis_full(out[sym_axis], sym_val, demi)
    return tuple(out), tuple(flips)


def _overshoot(v, lo, hi):
    return (v - lo) if v < lo else ((v - hi) if v > hi else 0.0)


def smoothstep_chi_py(phi, eps_sdf):
    sig = max(0.0, min(1.0, 0.5 - phi / (2.0 * eps_sdf)))
    return sig * sig * (3.0 - 2.0 * sig)


def _resolve_deriv_s_py(p_list, sec, d_thick_tip, d_camb_tip):
    """Exact derivative of H105Coeffs wrt span fraction s (matches `h105ResolveDerivS`)."""
    le_r = p_list[4]
    le_a = p_list[6]
    has_le_r = p_list[9] > 0.5
    has_te_w = p_list[10] > 0.5
    has_le_a = p_list[11] > 0.5
    has_te_a = p_list[12] > 0.5
    ds_c = d_camb_tip / F0
    ds_t = d_thick_tip / T0
    t_le = math.tan(le_a) if has_le_a else (sec.gC * sec.sC * BC[0])
    dt_le = 0.0 if has_le_a else (sec.gC * ds_c * BC[0])
    dt_te = 0.0 if has_te_a else (-(ds_c * BC[4]) / sec.gC)
    ddm_le = dt_le / sec.gC - ds_c * BC[0]
    ddm_te = -(sec.gC * dt_te) - ds_c * BC[4]
    cos_le = 1.0 / math.sqrt(1.0 + t_le * t_le)
    b0 = math.sqrt(2.0 * max(le_r, 1e-12) / cos_le)
    db0 = b0 * (0.5 * t_le * dt_le / (1.0 + t_le * t_le))
    dda_le = (db0 / math.sqrt(sec.gT) - ds_t * BT[0]) if has_le_r else 0.0
    dds_te = (-ds_t * BT[5]) if has_te_w else 0.0
    return (ds_t, dda_le, dds_te, ds_c, ddm_le, ddm_te)


def _point_deriv_s_py(sec, dc, u):
    """Scalar `(dPx/ds, dPz/ds)` at contour parameter `u` (matches `h105PointDerivS`)."""
    ds_t, dda_le, dds_te, ds_c, ddm_le, ddm_te = dc
    xi = u * u
    den_c = 1.0 + (sec.gC - 1.0) * xi
    eta_c = sec.gC * xi / den_c
    deta_c = sec.gC / (den_c * den_c)
    om_c = 1.0 - eta_c
    s_c_base = 0.0
    ds_c_base = 0.0
    for k in range(5):
        b = BC[k] * C4[k] * ipow(eta_c, k) * ipow(om_c, 4 - k)
        s_c_base += b
        ds_c_base += b * (k + 1.0 - 6.0 * eta_c)
    if eta_c <= ETA_C0:
        q_lc = 1.0 - eta_c / ETA_C0
        m_yc = eta_c * q_lc * q_lc * q_lc
        m_dyc = q_lc * q_lc * (1.0 - 4.0 * eta_c / ETA_C0)
        dyc = (ds_c_base * sec.sC + m_dyc * sec.dmLE) * deta_c
        d_yc_ds = (eta_c * om_c * s_c_base) * ds_c + m_yc * ddm_le
        d_dyc_ds = (ds_c_base * ds_c + m_dyc * ddm_le) * deta_c
    else:
        sg_c = (eta_c - ETA_C0) / (1.0 - ETA_C0)
        m_yc = om_c * sg_c * sg_c * sg_c
        m_dyc = sg_c * sg_c * (3.0 - 4.0 * sg_c)
        dyc = (ds_c_base * sec.sC + m_dyc * sec.dmTE) * deta_c
        d_yc_ds = (eta_c * om_c * s_c_base) * ds_c + m_yc * ddm_te
        d_dyc_ds = (ds_c_base * ds_c + m_dyc * ddm_te) * deta_c

    den_t = 1.0 + (sec.gT - 1.0) * xi
    eta_t = sec.gT * xi / den_t
    om_t = 1.0 - eta_t
    sgn = 1.0 if u >= 0.0 else -1.0
    sse = u * math.sqrt(sec.gT / den_t)
    s_t_base = 0.0
    for k in range(6):
        s_t_base += BT[k] * C5[k] * ipow(eta_t, k) * ipow(om_t, 5 - k)
    y_t_base = sse * om_t * s_t_base + (eta_t * ipow(om_t, 6)) * (sgn * BNOSE)
    if eta_t <= ETA_T0:
        q_lt = 1.0 - eta_t / ETA_T0
        m_yt = sse * q_lt * q_lt * q_lt
        y_s = y_t_base * sec.sT + xi * (sgn * 0.5 * sec.teThickness) + m_yt * sec.daLE
        d_ys_ds = y_t_base * ds_t + m_yt * dda_le
    else:
        sg_t = (eta_t - ETA_T0) / (1.0 - ETA_T0)
        m_yt = om_t * sg_t * sg_t * sg_t * sgn
        y_s = y_t_base * sec.sT + xi * (sgn * 0.5 * sec.teThickness) + m_yt * sec.dsTE
        d_ys_ds = y_t_base * ds_t + m_yt * dds_te

    h2 = 1.0 + dyc * dyc
    h = math.sqrt(h2)
    inv_h = 1.0 / h
    inv_h3 = inv_h / h2
    d_px_ds = -(d_ys_ds * dyc * inv_h + y_s * d_dyc_ds * inv_h3)
    d_pz_ds = d_yc_ds + d_ys_ds * inv_h - y_s * dyc * d_dyc_ds * inv_h3
    return d_px_ds, d_pz_ds


def _sdf_kernel_with_foot_py(sec, q):
    """Mirrors `h105Sdf2WithFoot`: returns `(phi, g, u_star, use_seg, w_seg)`."""
    phi, g, u_star = sdf_kernel(sec, q)
    use_seg = False
    w_seg = 0.0
    if sec.teThickness > 0.0:
        a, b = te_segment(sec)
        d, t, _ = _segment(q, a, b)
        phi_c, _ = _classify(sec, q, u_star)
        if d < abs(phi_c) and 0.0 < t < 1.0:
            use_seg = True
            w_seg = t
    return phi, g, u_star, use_seg, w_seg


class Foil3D:
    """Reference 3D finite-span H105 foil/strut matching `SdfFoil3D` in `stdlib/sdf_foil.{lam,lay}`."""

    def __init__(
        self,
        section_kwargs=None,
        span_min=0.0,
        span_max=0.5,
        chord_root=0.25,
        chord_tip=0.25,
        sweep_tip=0.0,
        dihedral_tip=0.0,
        twist_root=0.0,
        twist_tip=0.0,
        d_thickness_tip=0.0,
        d_camber_tip=0.0,
        tip_radius=0.0,
        cap_min=True,
        mount_origin=(0.0, 0.0, 0.0),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=-1,
        sym_value=0.0,
        demi_off=0.0,
        csg_op=0,
        smooth_k=0.0,
        active=True,
    ):
        self.section_kwargs = dict(section_kwargs or {})
        self.span_min = float(span_min)
        self.span_max = float(span_max)
        self.chord_root = float(chord_root)
        self.chord_tip = float(chord_tip)
        self.sweep_tip = float(sweep_tip)
        self.dihedral_tip = float(dihedral_tip)
        self.twist_root = float(twist_root)
        self.twist_tip = float(twist_tip)
        self.d_thickness_tip = float(d_thickness_tip)
        self.d_camber_tip = float(d_camber_tip)
        self.tip_radius = float(tip_radius)
        self.cap_min = bool(cap_min)
        self.mount_origin = tuple(float(v) for v in mount_origin)
        self.mount_quat = tuple(float(v) for v in mount_quat)
        self.sym_axis = int(sym_axis)
        self.sym_value = float(sym_value)
        self.demi_off = float(demi_off)
        self.csg_op = int(csg_op)
        self.smooth_k = float(smooth_k)
        self.active = bool(active)

    def box_spec(self):
        p = lam_params(self.section_kwargs)
        thickness, camber, te_thk = p[0], p[2], p[8]
        span_len = max(self.span_max - self.span_min, 1e-12)
        c_max = max(self.chord_root, self.chord_tip, 1e-12)
        max_t = max(abs(thickness), abs(thickness + self.d_thickness_tip)) + 0.5 * abs(te_thk)
        max_c = max(abs(camber), abs(camber + self.d_camber_tip))
        x_piv0 = 0.25 * self.chord_root
        x_piv1 = self.sweep_tip + 0.25 * self.chord_tip
        z_piv0 = 0.0
        z_piv1 = self.dihedral_tip
        rx = 0.85 * c_max
        rz = (0.18 + 0.85 * max_t + 1.5 * max_c) * c_max
        d_twist_abs = abs(self.twist_tip - self.twist_root)
        sin_end = max(abs(math.sin(self.twist_root)), abs(math.sin(self.twist_tip)))
        sin_max = 1.0 if d_twist_abs > 0.5 else sin_end
        ex_half = rx + rz * sin_max
        ez_half = rz + rx * sin_max
        min_pt = (min(x_piv0, x_piv1) - ex_half, self.span_min, min(z_piv0, z_piv1) - ez_half)
        max_pt = (max(x_piv0, x_piv1) + ex_half, self.span_max, max(z_piv0, z_piv1) + ez_half)
        d_chord = self.chord_tip - self.chord_root
        dx_piv_ds = self.sweep_tip + 0.25 * d_chord
        piv_slope = math.hypot(dx_piv_ds, self.dihedral_tip)
        morph_bound = c_max * (1.2 * abs(self.d_thickness_tip) + 2.5 * abs(self.d_camber_tip))
        slope_bound = (piv_slope + 0.90 * abs(d_chord) + 0.90 * c_max * d_twist_abs + morph_bound) / span_len
        inv_lip = 1.0 / math.sqrt(1.0 + slope_bound * slope_bound)
        return (min_pt, max_pt), inv_lip, self.cap_min

    def box_dist_body(self, craft_body_pt):
        (min_pt, max_pt), inv_lip, cap_min = self.box_spec()
        mount_rot_t = quat_to_rot_transpose_py(self.mount_quat)
        b_fold, _ = _fold_body_point(craft_body_pt, self.sym_axis, self.sym_value, self.demi_off)
        rel = (b_fold[0] - self.mount_origin[0], b_fold[1] - self.mount_origin[1], b_fold[2] - self.mount_origin[2])
        p_foil = _mat3_mul_vec(mount_rot_t, rel)
        ex = _overshoot(p_foil[0], min_pt[0], max_pt[0])
        ey = _overshoot(p_foil[1], min_pt[1], max_pt[1]) if cap_min else max(0.0, p_foil[1] - max_pt[1])
        ez = _overshoot(p_foil[2], min_pt[2], max_pt[2])
        d2 = ex * ex + ey * ey + ez * ez
        return (math.sqrt(d2) if d2 > 0.0 else 0.0) * inv_lip

    def eval_body(self, craft_rot_t, craft_body_pt):
        mount_rot_t = quat_to_rot_transpose_py(self.mount_quat)
        b_fold, sym_flips = _fold_body_point(craft_body_pt, self.sym_axis, self.sym_value, self.demi_off)
        rel = (b_fold[0] - self.mount_origin[0], b_fold[1] - self.mount_origin[1], b_fold[2] - self.mount_origin[2])
        p_foil = _mat3_mul_vec(mount_rot_t, rel)

        span_len = max(self.span_max - self.span_min, 1e-12)
        s_raw = (p_foil[1] - self.span_min) / span_len
        s = max(0.0, min(1.0, s_raw))
        in_span = 0.0 < s_raw < 1.0

        c = max(self.chord_root + (self.chord_tip - self.chord_root) * s, 1e-12)
        d_chord = self.chord_tip - self.chord_root
        a = self.twist_root + (self.twist_tip - self.twist_root) * s
        d_twist = self.twist_tip - self.twist_root
        x_piv = s * self.sweep_tip + 0.25 * c
        z_piv = s * self.dihedral_tip

        ca, sa = math.cos(a), math.sin(a)
        dxf = p_foil[0] - x_piv
        dzf = p_foil[2] - z_piv
        dxs = dxf * ca - dzf * sa
        dzs = dxf * sa + dzf * ca
        q = (0.25 + dxs / c, dzs / c)

        sec_kw = dict(self.section_kwargs)
        base_t = sec_kw.get("thickness", T0)
        base_c = sec_kw.get("camber", F0)
        sec_kw["thickness"] = base_t + s * self.d_thickness_tip
        sec_kw["camber"] = base_c + s * self.d_camber_tip
        sec = H105(**sec_kw)
        phi2, g2, u_star, use_seg, w_seg = _sdf_kernel_with_foot_py(sec, q)

        dc = _resolve_deriv_s_py(lam_params(sec_kw), sec, self.d_thickness_tip, self.d_camber_tip)
        if use_seg:
            dpu = _point_deriv_s_py(sec, dc, 1.0)
            dpl = _point_deriv_s_py(sec, dc, -1.0)
            dp_foot_ds = (dpu[0] + w_seg * (dpl[0] - dpu[0]), dpu[1] + w_seg * (dpl[1] - dpu[1]))
        else:
            dp_foot_ds = _point_deriv_s_py(sec, dc, u_star)

        x_surf_u = (q[0] - phi2 * g2[0]) - 0.25
        z_surf_u = q[1] - phi2 * g2[1]
        dx_piv_ds = self.sweep_tip + 0.25 * d_chord
        rot_piv_x = -dx_piv_ds * ca + self.dihedral_tip * sa
        rot_piv_z = -dx_piv_ds * sa - self.dihedral_tip * ca
        v_sec_x = rot_piv_x - c * z_surf_u * d_twist - x_surf_u * d_chord - c * dp_foot_ds[0]
        v_sec_z = rot_piv_z + c * x_surf_u * d_twist - z_surf_u * d_chord - c * dp_foot_ds[1]
        df_dy_surf = (g2[0] * v_sec_x + g2[1] * v_sec_z) / span_len
        inv_norm = 1.0 / math.sqrt(1.0 + df_dy_surf * df_dy_surf)

        d_sec = (c * phi2) * inv_norm
        df_dx = g2[0] * ca + g2[1] * sa
        df_dz = -g2[0] * sa + g2[1] * ca
        g_sec = (df_dx * inv_norm, (df_dy_surf * inv_norm) if in_span else 0.0, df_dz * inv_norm)

        d_lo = self.span_min - p_foil[1]
        d_hi = p_foil[1] - self.span_max
        use_lo = self.cap_min and d_lo > d_hi
        d_span = d_lo if use_lo else d_hi
        g_span = (0.0, -1.0 if use_lo else 1.0, 0.0)

        r = max(0.0, self.tip_radius)
        ra = d_sec + r
        rb = d_span + r
        pa = max(0.0, ra)
        pb = max(0.0, rb)
        h2 = pa * pa + pb * pb
        if h2 > 0.0:
            h = math.sqrt(h2)
            inv_h = 1.0 / h
            phi = min(0.0, max(ra, rb)) + h - r
            g_foil = (
                (g_sec[0] * pa + g_span[0] * pb) * inv_h,
                (g_sec[1] * pa + g_span[1] * pb) * inv_h,
                (g_sec[2] * pa + g_span[2] * pb) * inv_h,
            )
        else:
            phi = min(0.0, max(ra, rb)) - r
            g_foil = g_sec if ra >= rb else g_span

        g_fold = _mat3_transpose_mul_vec(mount_rot_t, g_foil)
        g_body = (g_fold[0] * sym_flips[0], g_fold[1] * sym_flips[1], g_fold[2] * sym_flips[2])
        g_world = _mat3_transpose_mul_vec(craft_rot_t, g_body)
        return phi, g_world

    def eval_world(self, cg, pivot, quat, pos):
        craft_rot_t = quat_to_rot_transpose_py(quat)
        dw = (pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2])
        r_dw = _mat3_mul_vec(craft_rot_t, dw)
        craft_body_pt = (pivot[0] + r_dw[0], pivot[1] + r_dw[1], pivot[2] + r_dw[2])
        return self.eval_body(craft_rot_t, craft_body_pt)


def csg_op_sample_py(op, sa, sb, k):
    a, ga = sa
    b, gb = sb
    if op == 0:
        return (a, ga) if a <= b else (b, gb)
    if op == 1:
        if k > 1e-12:
            h = max(k - abs(a - b), 0.0) / k
            phi = min(a, b) - (k / 6.0) * h * h * h
            wb = (0.5 * h * h) if a <= b else (1.0 - 0.5 * h * h)
            wa = 1.0 - wb
            return phi, (ga[0] * wa + gb[0] * wb, ga[1] * wa + gb[1] * wb, ga[2] * wa + gb[2] * wb)
        return (a, ga) if a <= b else (b, gb)
    if op == 2:
        return csg_op_sample_py(4, sa, (-b, (-gb[0], -gb[1], -gb[2])), k)
    if op == 3:
        return csg_op_sample_py(5, sa, (-b, (-gb[0], -gb[1], -gb[2])), k)
    if op == 4:
        return (a, ga) if a >= b else (b, gb)
    if op == 5:
        if k > 1e-12:
            h = max(k - abs(a - b), 0.0) / k
            phi = max(a, b) + (k / 6.0) * h * h * h
            wb = (0.5 * h * h) if a >= b else (1.0 - 0.5 * h * h)
            wa = 1.0 - wb
            return phi, (ga[0] * wa + gb[0] * wb, ga[1] * wa + gb[1] * wb, ga[2] * wa + gb[2] * wb)
        return (a, ga) if a >= b else (b, gb)
    raise ValueError(f"Unknown csg op {op}")


def csg_can_skip_phi_py(op, acc, d_box, k):
    if d_box <= 0.0:
        return False
    if op == 0:
        return d_box > acc
    if op == 1:
        return d_box > acc + k
    if op == 2:
        return d_box > -acc
    if op == 3:
        return d_box > -acc + k
    return False


def csg_can_skip_chi_py(op, acc, d_box, k, eps_rem):
    if d_box <= 0.0:
        return False
    if op == 0:
        return d_box > acc or (acc >= eps_rem and d_box >= eps_rem)
    if op == 1:
        return d_box > acc + k or (acc >= eps_rem + k and d_box >= eps_rem + k)
    if op == 2:
        return d_box > -acc
    if op == 3:
        return d_box > -acc + k
    return False


def eval_two_level_craft_py(brick, cg, pivot, quat, demi_off, foils, pos, use_obb_skip=True):
    from sdf_brick_py import sample_two_level_brick_py

    craft_rot_t = quat_to_rot_transpose_py(quat)
    acc = sample_two_level_brick_py(brick, cg, pivot, craft_rot_t, demi_off, pos)
    dw = (pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2])
    r_dw = _mat3_mul_vec(craft_rot_t, dw)
    craft_body_pt = (pivot[0] + r_dw[0], pivot[1] + r_dw[1], pivot[2] + r_dw[2])
    for fj in foils:
        if not fj.active:
            continue
        if use_obb_skip and csg_can_skip_phi_py(fj.csg_op, acc[0], fj.box_dist_body(craft_body_pt), fj.smooth_k):
            continue
        fs = fj.eval_body(craft_rot_t, craft_body_pt)
        acc = csg_op_sample_py(fj.csg_op, acc, fs, fj.smooth_k)
    return acc

