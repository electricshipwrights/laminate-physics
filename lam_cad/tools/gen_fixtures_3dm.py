"""Rhino 3DM fixtures for the CadImport tests, written with rhino3dm (run by gen_fixtures.sh).

usage: gen_fixtures_3dm.py OUTDIR

Every shape has a closed-form (or densely sampled) volume / area; the same numbers are what
`crates/lam-cad/tests/cad_import_tests.rs` checks. They are also written to OUTDIR/expect.json for ad-hoc comparisons.
"""
import json, math, sys
import numpy as np
import rhino3dm as r
out = sys.argv[1]
expect = {}
P = r.Point3d
def save(name, objs, vol=None, area=None, unit=r.UnitSystem.Meters, version=8, centroid=None, extra=None):
    m = r.File3dm()
    m.Settings.ModelUnitSystem = unit
    if extra: extra(m)
    for o in objs:
        a = r.ObjectAttributes(); a.Name = name
        m.Objects.Add(o, a)
    assert m.Write(f"{out}/{name}.3dm", version), name
    expect[name] = {"volume": vol, "area": area, "centroid": centroid}
pi = math.pi
# analytic solids
save("sphere", [r.Brep.CreateFromSphere(r.Sphere(P(1, 2, 3), 2.0))], 4 / 3 * pi * 8, 4 * pi * 4, centroid=[1, 2, 3])
pl = r.Plane(P(1, -1, 0.5), r.Vector3d(0.3, 0.2, 1.0))
def circ(plane, radius):
    c = r.Circle(plane.Origin, radius); c.Plane = plane
    return c
def arcc(a, b, c): return r.ArcCurve.CreateFromArc(r.Arc(a, b, c))
save("cylinder", [r.Brep.CreateFromCylinder(r.Cylinder(circ(pl, 1.5), 4.0), True, True)], pi * 1.5**2 * 4, 2 * pi * 1.5 * 4 + 2 * pi * 1.5**2)
cone = r.RevSurface.Create(r.LineCurve(P(1.2, 0, 0), P(0, 0, 3)), r.Line(P(0, 0, 0), P(0, 0, 1)), 0.0, 2 * pi)
save("cone", [r.Brep.CreateFromRevSurface(cone, True, True)], pi * 1.2**2 * 3 / 3, pi * 1.2 * math.hypot(1.2, 3) + pi * 1.2**2)
save("disk", [r.Brep.CreateTrimmedPlane(r.Plane.WorldXY(), r.ArcCurve.CreateFromCircle(r.Circle(P(0.5, 0.25, 0), 2.0)))], None, pi * 4)
# torus as a surface of revolution of a circle about z
prof = r.ArcCurve.CreateFromCircle(circ(r.Plane(P(3, 0, 0), r.Vector3d(1, 0, 0), r.Vector3d(0, 0, 1)), 1.0))
rev = r.RevSurface.Create(prof, r.Line(P(0, 0, 0), P(0, 0, 1)), 0.0, 2 * pi)
save("torus", [r.Brep.CreateFromRevSurface(rev, False, False)], 2 * pi**2 * 3, 4 * pi**2 * 3)
# quarter turn of a line + arc polycurve (a rounded washer wedge), uncapped: area only
pc = r.PolyCurve()
pc.Append(r.LineCurve(P(2, 0, 0), P(3, 0, 0)))
pc.Append(arcc(P(3, 0, 0), P(3 + math.sqrt(0.5), 0, 1 - math.sqrt(0.5)), P(4, 0, 1)))
rev2 = r.RevSurface.Create(pc, r.Line(P(0, 0, 0), P(0, 0, 1)), 0.0, pi / 2)
# area: annulus quarter + quarter-torus-like band: Pappus on the arc (radius 1, centre (3,1), from angle -pi/2 to 0)
arc_len = pi / 2; arc_cx = 3 + 2 / pi  # centroid x of a quarter arc about (3, 1): 3 + r * sin(a)/a-type = 3 + 2/pi
save("revpoly", [r.Brep.CreateFromRevSurface(rev2, False, False)], None, (pi / 2) * (2.5 * 1.0 + arc_cx * arc_len))
# free-form untrimmed NURBS patch, reference area by dense sampling
ns = r.NurbsSurface.Create(3, False, 4, 4, 6, 5)
for i in range(6):
    for j in range(5):
        ns.Points[i, j] = r.Point4d(i * 1.0, j * 1.2, 0.6 * math.sin(0.9 * i) * math.cos(0.7 * j) + 0.05 * i * j, 1.0)
for k in range(8): ns.KnotsU[k] = [0, 0, 0, 1, 2, 3, 3, 3][k]
for k in range(7): ns.KnotsV[k] = [0, 0, 0, 1, 2, 2, 2][k]
assert ns.IsValid
N = 600
uu = np.linspace(0, 3, N + 1); vv = np.linspace(0, 2, N + 1)
g = np.array([[(lambda p: (p.X, p.Y, p.Z))(ns.PointAt(u, v)) for v in vv] for u in uu])
a1 = np.linalg.norm(np.cross(g[1:, :-1] - g[:-1, :-1], g[:-1, 1:] - g[:-1, :-1]), axis=2).sum() / 2
a2 = np.linalg.norm(np.cross(g[:-1, 1:] - g[1:, 1:], g[1:, :-1] - g[1:, 1:]), axis=2).sum() / 2
save("patch_brep", [r.Brep.CreateFromSurface(ns)], None, float(a1 + a2), unit=r.UnitSystem.Feet)
# extrusions
slot = r.PolyCurve()
slot.Append(r.LineCurve(P(-1, -0.5, 0), P(1, -0.5, 0)))
slot.Append(arcc(P(1, -0.5, 0), P(1.5, 0, 0), P(1, 0.5, 0)))
slot.Append(r.LineCurve(P(1, 0.5, 0), P(-1, 0.5, 0)))
slot.Append(arcc(P(-1, 0.5, 0), P(-1.5, 0, 0), P(-1, -0.5, 0)))
slot_area = 2 * 1 + pi * 0.25; slot_len = 4 + pi
ex = r.Extrusion.Create(slot, 2.0, True)
ex2 = r.Extrusion.Create(slot, 2.0, True)
ex2.AddInnerProfile(r.ArcCurve.CreateFromCircle(r.Circle(P(1, 0.5, 0), 0.3)))  # profile-plane coordinates: origin at the outer curve's start
hc = ex2.Profile3d(1, 0.0).PointAtStart
assert abs(hc.X - 0.3) < 1e-9 and abs(hc.Y) < 1e-9, (hc.X, hc.Y)
hole = pi * 0.09
save("ext_hole", [ex2], (slot_area - hole) * 2, slot_len * 2 + 2 * pi * 0.3 * 2 + 2 * (slot_area - hole))
# mesh
mesh = r.Mesh()
for z in (0, 2):
    for x, y in ((0, 0), (3, 0), (3, 1), (0, 1)): mesh.Vertices.Add(x, y, z)
for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)): mesh.Faces.AddFace(*q)
# a mesh big enough that its vertex buffers are zlib-compressed, with coordinates that are not
# exact in single precision: matching to 1e-12 means the double-precision vertices were read
nu_, nv_ = 48, 24
big = r.Mesh(); pts = []
for i in range(nu_):
    for j in range(nv_):
        a, b = 2 * pi * i / nu_, 2 * pi * j / nv_
        q = ((3 + math.cos(b)) * math.cos(a) + 100 / 3, (3 + math.cos(b)) * math.sin(a) - 200 / 7, math.sin(b) + 1 / 9)
        pts.append(q); big.Vertices.Add(*q)
tri = []
for i in range(nu_):
    for j in range(nv_):
        a, b, c, d = i * nv_ + j, ((i + 1) % nu_) * nv_ + j, ((i + 1) % nu_) * nv_ + (j + 1) % nv_, i * nv_ + (j + 1) % nv_
        big.Faces.AddFace(a, b, c, d); tri += [(a, b, c), (a, c, d)]
pa = np.array(pts); ta = pa[np.array(tri)]
big_area = float(np.linalg.norm(np.cross(ta[:, 1] - ta[:, 0], ta[:, 2] - ta[:, 0]), axis=1).sum() / 2)
big_vol = float(np.einsum("ij,ij->i", ta[:, 0], np.cross(ta[:, 1], ta[:, 2])).sum() / 6)
save("meshbig", [big], big_vol, big_area)
# blocks: a unit sphere definition placed three times (one scaled, one mirrored)
def blocks(m):
    b = r.Brep.CreateFromSphere(r.Sphere(P(0, 0, 0), 1.0))
    idx = m.InstanceDefinitions.Add("ball", "", "", "", P(0, 0, 0), (b,), (r.ObjectAttributes(),))
    for xf in (r.Transform.Translation(5, 0, 0), r.Transform.Multiply(r.Transform.Translation(0, 5, 0), r.Transform.Scale(P(0, 0, 0), 2.0)),
               r.Transform.Multiply(r.Transform.Translation(0, 0, 5), r.Transform.Mirror(P(0, 0, 0), r.Vector3d(1, 0, 0)))):
        m.Objects.AddInstanceObject(r.InstanceReference(m.InstanceDefinitions.FindIndex(idx).Id, xf))
vs = 4 / 3 * pi
save("blocks", [], vs * (1 + 8 + 1), 4 * pi * (1 + 4 + 1), centroid=[0.5, 4.0, 0.5], extra=blocks)
# layers and a hidden object
def layered(m):
    for n in ("hull", "deck"):
        l = r.Layer(); l.Name = n; m.Layers.Add(l)
    a = r.ObjectAttributes(); a.LayerIndex = 1; a.Name = "kept"
    m.Objects.Add(r.Brep.CreateFromBoundingBox(r.BoundingBox(P(0, 0, 0), P(1, 1, 1))), a)
    h = r.ObjectAttributes(); h.Visible = False; h.Name = "hidden"
    m.Objects.Add(r.Brep.CreateFromBoundingBox(r.BoundingBox(P(5, 5, 5), P(7, 7, 7))), h)
save("layers", [], 1.0, 6.0, extra=layered)
for v in (2, 4):
    save(f"v{v}", [r.Brep.CreateFromSphere(r.Sphere(P(0, 0, 0), 1.0)), mesh.Duplicate()], vs + 6.0, 4 * pi + 22.0, version=v)
json.dump(expect, open(f"{out}/expect.json", "w"), indent=1)
for k, v in expect.items(): print(k, v)
print(len(expect), "files")
