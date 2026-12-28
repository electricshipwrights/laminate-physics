//! Comprehensive unit, golden-fixture, and hostile-input robustness tests for `lam-cad`
//! (ported 1-to-1 from `lam_cad/Tests/CadImportTests/{NurbsTests,ReaderTests,TessellateTests,RobustnessTests}.swift`).

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use lam_cad::ear_clip::EarClip;
use lam_cad::healing::Healing;
use lam_cad::inflate::Inflate;
use lam_cad::math::wrap_periodic;
use lam_cad::predicates::Predicates;
use lam_cad::rhino_3dm_archive::{Rhino3dmCode, Rhino3dmUuid};
use lam_cad::{
    Analytic, CadEdge, CadError, CadFace, CadFormat, CadImporter, CadMesh, CadModel,
    CadTessellation, EdgeGeometry, Frame, NurbsCurve, NurbsSurface, TessellationOptions,
    Tessellator, Triangle, TrimSide, V2, V3, cross, dot, length,
};

fn fixture(name: &str) -> Vec<u8> {
    let candidates = [
        PathBuf::from("lam_cad/Tests/CadImportTests/Fixtures").join(name),
        PathBuf::from("../../lam_cad/Tests/CadImportTests/Fixtures").join(name),
    ];
    for p in &candidates {
        if let Ok(bytes) = fs::read(p) {
            return bytes;
        }
    }
    panic!("fixture `{name}` not found in {:?}", candidates);
}

fn centroid(triangles: &[Triangle]) -> V3 {
    let mut sum = V3::ZERO;
    let mut six = 0.0;
    for t in triangles {
        let v = dot(t.a, cross(t.b, t.c));
        sum += (t.a + t.b + t.c) * v;
        six += v;
    }
    sum / (4.0 * six)
}

#[allow(clippy::too_many_arguments)]
fn check_fixture(
    name: &str,
    format: CadFormat,
    volume: Option<f64>,
    area: f64,
    unit_scale: Option<f64>,
    want_centroid: Option<V3>,
    accuracy: f64,
    warnings: usize,
) -> (CadModel, CadTessellation) {
    let data = fixture(name);
    assert_eq!(
        CadImporter::detect_format(&data, None),
        Some(format),
        "{name} format"
    );
    let model = CadImporter::read_bytes(&data, None, Some(name)).expect(name);
    let mut options = TessellationOptions::default();
    options.relative_tolerance = 1e-4;
    let mesh = Tessellator::tessellate(&model, &options);
    assert!(
        (mesh.area / area - 1.0).abs() <= accuracy,
        "{name} area: got {}, want {area} (ratio={})",
        mesh.area,
        mesh.area / area
    );
    if let Some(v) = volume {
        assert!(
            (mesh.signed_volume / v - 1.0).abs() <= accuracy,
            "{name} volume: got {}, want {v} (ratio={})",
            mesh.signed_volume,
            mesh.signed_volume / v
        );
        if !model.faces.is_empty() {
            assert!(
                mesh.sewn_fraction > 0.999,
                "{name} is not watertight: sewn_fraction={}",
                mesh.sewn_fraction
            );
        }
    }
    if let Some(u) = unit_scale {
        assert!(
            (model.unit_scale - u).abs() <= 1e-12 * u,
            "{name} unit_scale: got {}, want {u}",
            model.unit_scale
        );
    }
    if let Some(c) = want_centroid {
        let size = mesh.bounds.diagonal();
        let got_c = centroid(&mesh.triangles);
        assert!(
            length(got_c - c) < 1e-3 * size,
            "{name} centroid: got {got_c:?}, want {c:?}"
        );
    }
    assert_eq!(
        mesh.warnings.len(),
        warnings,
        "{name} warnings: {:?}",
        mesh.warnings
    );
    assert_eq!(mesh.face_index.len(), mesh.triangles.len(), "{name}");
    (model, mesh)
}

// ============================================================================
// 1. NURBS & Analytic Exactness Tests (`NurbsTests.swift`)
// ============================================================================

#[test]
fn nurbs_circle_and_partial_arc_exact() {
    let f = Frame::from_axis(
        V3::new(1.0, 2.0, 3.0),
        V3::new(0.3, -0.2, 1.0),
        Some(V3::new(1.0, 0.0, 0.0)),
    );
    let c = Analytic::circle(f, 2.5, 0.0, 2.0 * PI).unwrap();
    let mut worst = 0.0f64;
    for k in 0..=400 {
        let t = 2.0 * PI * (k as f64) / 400.0;
        let l = f.local(c.evaluate(t));
        worst = worst
            .max(((l.x * l.x + l.y * l.y).sqrt() - 2.5).abs())
            .max(l.z.abs());
    }
    assert!(worst < 1e-13, "worst={worst}");
    let q = f.local(c.evaluate(0.5 * PI));
    assert!(q.x.abs() < 1e-13);
    assert!((q.y - 2.5).abs() < 1e-13);

    let f0 = Frame::from_axis(V3::ZERO, V3::new(0.0, 0.0, 1.0), Some(V3::new(1.0, 0.0, 0.0)));
    let arc = Analytic::circle(f0, 1.0, 0.3, 4.1).unwrap();
    let a = arc.evaluate(0.3);
    let b = arc.evaluate(4.1);
    assert!((a.x - 0.3f64.cos()).abs() < 1e-14);
    assert!((a.y - 0.3f64.sin()).abs() < 1e-14);
    assert!((b.x - 4.1f64.cos()).abs() < 1e-14);
    assert!((b.y - 4.1f64.sin()).abs() < 1e-14);
}

#[test]
fn nurbs_quadrics_and_derivatives_match_fd() {
    let f = Frame::from_axis(
        V3::new(-1.0, 0.5, 2.0),
        V3::new(1.0, 1.0, 0.2),
        Some(V3::new(0.0, 0.0, 1.0)),
    );
    let sph = Analytic::sphere(f, 3.0).unwrap();
    let tor = Analytic::torus(f, 4.0, 1.25).unwrap();
    let cyl = Analytic::cylinder(f, 2.0, (-1.0, 5.0)).unwrap();
    let cone = Analytic::cone(f, 2.0, 0.4, (-1.0, 3.0)).unwrap();

    let mut e_s = 0.0f64;
    let mut e_t = 0.0f64;
    let mut e_c = 0.0f64;
    let mut e_k = 0.0f64;
    for i in 0..=40 {
        for j in 0..=40 {
            let a = (i as f64) / 40.0;
            let b = (j as f64) / 40.0;
            let at = |s: &NurbsSurface| -> V3 {
                let (u0, u1) = s.domain_u();
                let (v0, v1) = s.domain_v();
                f.local(s.evaluate(u0 + a * (u1 - u0), v0 + b * (v1 - v0)))
            };
            e_s = e_s.max((length(at(&sph)) - 3.0).abs());
            let t = at(&tor);
            let rho = (t.x * t.x + t.y * t.y).sqrt() - 4.0;
            e_t = e_t.max(((rho * rho + t.z * t.z).sqrt() - 1.25).abs());
            let c = at(&cyl);
            e_c = e_c.max(((c.x * c.x + c.y * c.y).sqrt() - 2.0).abs());
            let k = at(&cone);
            e_k = e_k.max(((k.x * k.x + k.y * k.y).sqrt() - (2.0 + k.z * 0.4f64.tan())).abs());
        }
    }
    assert!(e_s < 1e-12 && e_t < 1e-12 && e_c < 1e-12 && e_k < 1e-12);
    assert!(sph.closed_u && !sph.closed_v);
    assert!(tor.closed_u && tor.closed_v);

    let mut ctrl = Vec::new();
    let mut w = Vec::new();
    for i in 0..6 {
        for j in 0..5 {
            let x = i as f64;
            let y = j as f64;
            ctrl.push(V3::new(
                x + 0.1 * y.sin(),
                y + 0.2 * x.cos(),
                (0.7 * x).sin() * (0.5 * y).cos(),
            ));
            w.push(1.0 + 0.3 * ((i * 3 + j) as f64).sin());
        }
    }
    let s = NurbsSurface::new(
        3,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.75, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0],
        6,
        5,
        ctrl,
        Some(w),
        false,
        false,
    )
    .unwrap();
    let h = 1e-6;
    let mut worst = 0.0f64;
    for (u, v) in [(0.11, 0.2), (0.3, 0.4), (0.5, 0.9), (0.99, 0.01), (0.76, 0.5)] {
        let (_, su, sv) = s.evaluate_d1(u, v, true);
        let fu = (s.evaluate(u + h, v) - s.evaluate(u - h, v)) / (2.0 * h);
        let fv = (s.evaluate(u, v + h) - s.evaluate(u, v - h)) / (2.0 * h);
        worst = worst.max(length(su - fu)).max(length(sv - fv));
    }
    assert!(worst < 1e-7, "surface FD err={worst}");

    let c = NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        vec![
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 2.0, 0.0),
            V3::new(2.0, -1.0, 1.0),
            V3::new(3.0, 0.0, 2.0),
            V3::new(4.0, 1.0, 0.0),
        ],
        Some(vec![1.0, 2.0, 0.5, 1.5, 1.0]),
        3,
    )
    .unwrap();
    for t in [0.1, 0.5, 0.77] {
        let (_, d) = c.evaluate_d1(t, true);
        let fd = (c.evaluate(t + h) - c.evaluate(t - h)) / (2.0 * h);
        assert!(length(d - fd) < 1e-7);
    }

    let seg = [
        (
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.0, 0.0),
            V3::new(0.0, 0.0, 1.0),
        ),
        (
            V3::new(1.0, 1.0, 1.0),
            V3::new(1.0, 2.0, 3.0),
            V3::new(0.0, -1.0, 0.0),
            V3::new(0.5, 0.0, 0.0),
        ),
    ];
    let pc = Analytic::piecewise_cubic(&[0.0, 1.0, 3.0], &seg, 3).unwrap();
    for (t, idx) in [(0.25, 0usize), (0.9, 0), (1.5, 1), (2.75, 1)] {
        let s_loc = t - [0.0, 1.0][idx];
        let want = seg[idx].0
            + seg[idx].1 * s_loc
            + seg[idx].2 * (s_loc * s_loc)
            + seg[idx].3 * (s_loc * s_loc * s_loc);
        assert!(length(pc.evaluate(t) - want) < 1e-13);
    }

    assert!(NurbsCurve::new(3, vec![0.0, 0.0, 1.0, 1.0], vec![V3::ZERO, V3::ZERO], None, 3).is_err());
    assert!(
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![V3::ZERO, V3::new(f64::NAN, 0.0, 0.0)],
            None,
            3
        )
        .is_err()
    );
    assert!(NurbsCurve::new(1, vec![0.0, 0.0, 0.0, 0.0], vec![V3::ZERO, V3::ZERO], None, 3).is_err());
}

// ============================================================================
// 2. Golden Reader Fixtures: STEP, IGES, Rhino 3DM (`ReaderTests.swift`)
// ============================================================================

#[test]
fn golden_step_fixtures_and_unit_scaling() {
    let (model, _) = check_fixture(
        "boxhole.step",
        CadFormat::Step,
        Some(6000.0 - PI * 9.0 * 30.0),
        2200.0 - 2.0 * PI * 9.0 + 2.0 * PI * 3.0 * 30.0,
        Some(1e-3),
        None,
        2e-3,
        0,
    );
    assert_eq!(model.faces.len(), 7);
    assert!(model.faces.iter().all(|f| f.oriented && f.body == 0));

    check_fixture(
        "void.step",
        CadFormat::Step,
        Some(1000.0 - 4.0 / 3.0 * PI * 27.0),
        600.0 + 4.0 * PI * 9.0,
        None,
        Some(V3::new(5.0, 5.0, 5.0)),
        2e-3,
        0,
    );

    check_fixture(
        "nsph.step",
        CadFormat::Step,
        Some(4.0 / 3.0 * PI * 125.0),
        4.0 * PI * 25.0,
        None,
        None,
        2e-3,
        0,
    );

    let inch = 25.4;
    let vol_mm3 = PI * 6.0 / 3.0 * (16.0 + 8.0 + 4.0);
    let area_mm2 = PI * 6.0 * (36.0f64 + 4.0).sqrt() + PI * 20.0;
    check_fixture(
        "inch.step",
        CadFormat::Step,
        Some(vol_mm3 / (inch * inch * inch)),
        area_mm2 / (inch * inch),
        Some(0.0254),
        None,
        2e-3,
        0,
    );

    let sphere = 4.0 / 3.0 * PI * 1.5 * 1.5 * 1.5;
    check_fixture(
        "asm.step",
        CadFormat::Step,
        Some(12.0 + sphere),
        2.0 * 22.0 + 4.0 * PI * 2.25,
        None,
        Some(V3::new(1.03301, 1.26257, 6.55663)),
        2e-3,
        0,
    );

    // Tolerance & maxEdge follow output units (`inch.step` native inches vs `to_metres = true`).
    let inch_model = CadImporter::read_bytes(&fixture("inch.step"), None, None).unwrap();
    let mut inches = TessellationOptions::default();
    inches.tolerance = 0.001;
    let mut metres = TessellationOptions::default();
    metres.to_metres = true;
    metres.tolerance = 0.001 * 0.0254;
    let a = Tessellator::tessellate(&inch_model, &inches);
    let b = Tessellator::tessellate(&inch_model, &metres);
    assert_eq!(a.triangles.len(), b.triangles.len());
    assert!((a.tolerance - 0.001).abs() < 1e-15);
    assert!((b.tolerance - 2.54e-5).abs() < 1e-15);
    assert!((b.area / a.area - 0.0254 * 0.0254).abs() < 1e-12);
    inches.max_edge = 0.05;
    metres.max_edge = 0.05 * 0.0254;
    let fine = Tessellator::tessellate(&inch_model, &inches);
    assert!(fine.triangles.len() > 2 * a.triangles.len());
    assert_eq!(
        fine.triangles.len(),
        Tessellator::tessellate(&inch_model, &metres)
            .triangles
            .len()
    );
}

#[test]
fn golden_iges_fixtures() {
    for name in ["boxhole_faces.igs", "boxhole_brep.igs"] {
        let (model, _) = check_fixture(
            name,
            CadFormat::Iges,
            Some(6000.0 - PI * 9.0 * 30.0),
            2200.0 - 2.0 * PI * 9.0 + 2.0 * PI * 3.0 * 30.0,
            Some(1e-3),
            None,
            2e-3,
            0,
        );
        assert_eq!(model.faces.len(), 7, "{name}");
    }
}

#[test]
fn golden_rhino_3dm_fixtures() {
    check_fixture(
        "sphere.3dm",
        CadFormat::Rhino3dm,
        Some(4.0 / 3.0 * PI * 8.0),
        16.0 * PI,
        Some(1.0),
        Some(V3::new(1.0, 2.0, 3.0)),
        2e-3,
        0,
    );
    check_fixture(
        "cylinder.3dm",
        CadFormat::Rhino3dm,
        Some(PI * 2.25 * 4.0),
        2.0 * PI * 1.5 * 4.0 + 2.0 * PI * 2.25,
        None,
        None,
        2e-3,
        0,
    );
    check_fixture(
        "cone.3dm",
        CadFormat::Rhino3dm,
        Some(PI * 1.44),
        PI * 1.2 * (1.44f64 + 9.0).sqrt() + PI * 1.44,
        None,
        None,
        2e-3,
        0,
    );
    check_fixture(
        "torus.3dm",
        CadFormat::Rhino3dm,
        Some(2.0 * PI * PI * 3.0),
        4.0 * PI * PI * 3.0,
        None,
        None,
        2e-3,
        0,
    );
    check_fixture(
        "disk.3dm",
        CadFormat::Rhino3dm,
        None,
        4.0 * PI,
        None,
        None,
        2e-3,
        0,
    );

    let band = (3.0 + 2.0 / PI) * PI / 2.0;
    check_fixture(
        "revpoly.3dm",
        CadFormat::Rhino3dm,
        None,
        PI / 2.0 * (2.5 + band),
        None,
        None,
        2e-3,
        0,
    );
    check_fixture(
        "patch_brep.3dm",
        CadFormat::Rhino3dm,
        None,
        25.17718274728628,
        Some(0.3048),
        None,
        2e-3,
        0,
    );

    let slot = 2.0 + PI * 0.25;
    let hole = PI * 0.09;
    let sides = (4.0 + PI) * 2.0 + 2.0 * PI * 0.3 * 2.0;
    let caps = 2.0 * (slot - hole);
    let (ext_model, _) = check_fixture(
        "ext_hole.3dm",
        CadFormat::Rhino3dm,
        Some((slot - hole) * 2.0),
        sides + caps,
        None,
        None,
        2e-3,
        0,
    );
    assert_eq!(ext_model.faces.len(), 7);

    let (meshbig_model, meshbig) = check_fixture(
        "meshbig.3dm",
        CadFormat::Rhino3dm,
        Some(58.376444137220744),
        117.88671566005456,
        None,
        None,
        1e-6,
        0,
    );
    assert_eq!(meshbig_model.meshes.len(), 1);
    assert_eq!(meshbig.triangles.len(), 2 * 48 * 24);

    let unit = 4.0 / 3.0 * PI;
    let (blocks_model, blocks_mesh) = check_fixture(
        "blocks.3dm",
        CadFormat::Rhino3dm,
        Some(unit * 10.0),
        4.0 * PI * 6.0,
        None,
        Some(V3::new(0.5, 4.0, 0.5)),
        2e-3,
        0,
    );
    assert_eq!(blocks_model.faces.len(), 3);
    let bodies: BTreeSet<i32> = blocks_model.faces.iter().map(|f| f.body).collect();
    assert_eq!(bodies.len(), 3);
    assert!(blocks_mesh.reversed_faces.is_empty());

    let (layers_model, _) = check_fixture(
        "layers.3dm",
        CadFormat::Rhino3dm,
        Some(1.0),
        6.0,
        None,
        None,
        2e-3,
        1,
    );
    assert_eq!(layers_model.layers, vec!["hull", "deck"]);
    assert!(
        layers_model
            .faces
            .iter()
            .all(|f| f.layer == 1 && f.name == "kept")
    );
    assert!(layers_model.warnings.iter().any(|w| w.contains("hidden")));

    for name in ["v2.3dm", "v4.3dm"] {
        let (old_model, _) = check_fixture(
            name,
            CadFormat::Rhino3dm,
            Some(4.0 / 3.0 * PI + 6.0),
            4.0 * PI + 22.0,
            None,
            None,
            2e-3,
            0,
        );
        assert_eq!(old_model.meshes.len(), 1, "{name}");
        assert_eq!(old_model.faces.len(), 1, "{name}");
    }
}

// ============================================================================
// 3. Tessellation, Trimming, Ear-Clipping & Orientation Healing (`TessellateTests.swift`)
// ============================================================================

#[test]
fn ear_clip_collinear_star_and_corner_overshoot() {
    let outer = vec![
        V2::new(0.0, 0.0),
        V2::new(1.0, 0.0),
        V2::new(2.0, 0.0),
        V2::new(2.0, 1.0),
        V2::new(2.0, 2.0),
        V2::new(1.0, 2.0),
        V2::new(0.0, 2.0),
        V2::new(0.0, 1.0),
    ];
    let hole = vec![
        V2::new(0.5, 0.5),
        V2::new(0.5, 1.5),
        V2::new(1.5, 1.5),
        V2::new(1.5, 0.5),
    ];
    let mut pts = outer;
    pts.extend_from_slice(&hole);
    let (tris, ok) = EarClip::triangulate(
        &pts,
        &(0..8).collect::<Vec<usize>>(),
        &[(8..12).collect::<Vec<usize>>()],
    );
    assert!(ok);
    let mut area = 0.0;
    let mut used = BTreeSet::new();
    for tri in tris.chunks_exact(3) {
        let a = pts[tri[0] as usize];
        let b = pts[tri[1] as usize];
        let c = pts[tri[2] as usize];
        let o = Predicates::orient(a, b, c);
        assert!(o > 0.0);
        area += 0.5 * o;
        used.extend(tri.iter().copied());
    }
    assert!((area - 3.0).abs() < 1e-12);
    assert_eq!(used.len(), 12);

    // Deterministic star polygons (40 trials)
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u01 = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    for trial in 0..40 {
        let n = 20 + trial * 7;
        let mut spts = Vec::with_capacity(n);
        for i in 0..n {
            let ang = 2.0 * PI * (i as f64) / (n as f64);
            let r = 0.3 + 0.7 * next_u01();
            spts.push(V2::new(r * ang.cos(), r * ang.sin()));
        }
        let want = Predicates::signed_area(&spts);
        let (stris, sok) = EarClip::triangulate(&spts, &(0..n).collect::<Vec<usize>>(), &[]);
        assert!(sok);
        assert_eq!(stris.len(), 3 * (n - 2));
        let mut sarea = 0.0;
        for tri in stris.chunks_exact(3) {
            sarea += 0.5
                * Predicates::orient(
                    spts[tri[0] as usize],
                    spts[tri[1] as usize],
                    spts[tri[2] as usize],
                );
        }
        assert!((sarea - want).abs() < 1e-10);
    }

    // Corner overshoot cure
    let mut cpts = Vec::new();
    for k in 0..=20 {
        cpts.push(V2::new(
            (k as f64) / 20.0 + if k == 20 { 1e-9 } else { 0.0 },
            1.0 - 7e-11,
        ));
    }
    cpts.push(V2::new(1.0 - 1e-10, 1.0));
    cpts.push(V2::new(1.0 + 2e-9, 1e-10));
    for k in (0..=19).rev() {
        cpts.push(V2::new(
            (k as f64) / 20.0,
            if k % 2 == 0 { 0.0 } else { 5e-17 },
        ));
    }
    let (ctris, cok) =
        EarClip::triangulate(&cpts, &(0..cpts.len()).collect::<Vec<usize>>(), &[]);
    assert!(cok);
    let mut carea = 0.0;
    for tri in ctris.chunks_exact(3) {
        carea += 0.5
            * Predicates::orient(
                cpts[tri[0] as usize],
                cpts[tri[1] as usize],
                cpts[tri[2] as usize],
            );
    }
    assert!((carea - 1.0).abs() < 1e-6);
}

#[test]
fn tessellate_closed_primitives_trim_sides_and_loose_face_healing() {
    let z_frame = Frame::from_axis(V3::ZERO, V3::new(0.0, 0.0, 1.0), Some(V3::new(1.0, 0.0, 0.0)));
    let opts = |tol: f64| -> TessellationOptions {
        let mut o = TessellationOptions::default();
        o.tolerance = tol;
        o
    };

    // Untrimmed sphere & torus
    let mut sph_m = CadModel::new(CadFormat::Step);
    let mut sph_f = CadFace::new(Analytic::sphere(z_frame, 5.0).unwrap());
    sph_f.oriented = true;
    sph_m.faces.push(sph_f);
    let sph_mesh = Tessellator::tessellate(&sph_m, &opts(0.005));
    assert!((sph_mesh.area - 4.0 * PI * 25.0).abs() < 0.004 * 4.0 * PI * 25.0);
    assert!((sph_mesh.signed_volume - 4.0 / 3.0 * PI * 125.0).abs() < 0.004 * 523.6);
    assert!(Healing::free_edges(&sph_mesh.triangles).is_empty());

    let mut tor_m = CadModel::new(CadFormat::Step);
    let mut tor_f = CadFace::new(Analytic::torus(z_frame, 6.0, 2.0).unwrap());
    tor_f.oriented = true;
    tor_m.faces.push(tor_f);
    let tor_mesh = Tessellator::tessellate(&tor_m, &opts(0.005));
    assert!((tor_mesh.signed_volume - 2.0 * PI * PI * 6.0 * 4.0).abs() < 0.004 * 473.7);
    assert!(Healing::free_edges(&tor_mesh.triangles).is_empty());

    // Cylinder solid with seam=true and seam=false (winding loops)
    for seam in [true, false] {
        let r = 3.0;
        let h = 7.0;
        let mut m = CadModel::new(CadFormat::Step);
        let bottom = Analytic::circle(z_frame, r, 0.0, 2.0 * PI).unwrap();
        let top_frame = Frame::from_axis(
            V3::new(0.0, 0.0, h),
            V3::new(0.0, 0.0, 1.0),
            Some(V3::new(1.0, 0.0, 0.0)),
        );
        let top = Analytic::circle(top_frame, r, 0.0, 2.0 * PI).unwrap();
        let seam_line = Analytic::line(V3::new(r, 0.0, 0.0), V3::new(r, 0.0, h), 3).unwrap();
        let side = Analytic::cylinder(z_frame, r, (-1.0, h + 1.0)).unwrap();

        let edge_with = |c: &NurbsCurve, rev: bool, key: i64| -> CadEdge {
            let mut e = CadEdge::new(EdgeGeometry::XyzCurve(c.clone()));
            e.reversed = rev;
            e.edge_key = Some(key);
            e
        };
        let mut lateral = CadFace::new(side);
        lateral.oriented = true;
        lateral.source_id = 1;
        lateral.trim_side = TrimSide::LeftInUv;
        lateral.loops = if seam {
            vec![vec![
                edge_with(&bottom, false, 1),
                edge_with(&seam_line, false, 3),
                edge_with(&top, true, 2),
                edge_with(&seam_line, true, 3),
            ]]
        } else {
            vec![vec![edge_with(&bottom, false, 1)], vec![edge_with(&top, true, 2)]]
        };
        let cap_b = Analytic::plane(
            V3::ZERO,
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.0, 0.0),
            (-4.0, 4.0),
            (-4.0, 4.0),
        )
        .unwrap();
        let cap_t = Analytic::plane(
            V3::new(0.0, 0.0, h),
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.0, 0.0),
            (-4.0, 4.0),
            (-4.0, 4.0),
        )
        .unwrap();
        let mut fb = CadFace::new(cap_b);
        fb.loops = vec![vec![edge_with(&bottom, true, 1)]];
        fb.flip = true;
        fb.oriented = true;
        fb.source_id = 2;
        fb.trim_side = TrimSide::RightInUv;

        let mut ft = CadFace::new(cap_t);
        ft.loops = vec![vec![edge_with(&top, false, 2)]];
        ft.oriented = true;
        ft.source_id = 3;
        ft.trim_side = TrimSide::LeftInUv;
        m.faces = vec![lateral, fb, ft];

        let mesh = Tessellator::tessellate(&m, &opts(0.002));
        let vol = PI * 9.0 * 7.0;
        let area = 2.0 * PI * 3.0 * 7.0 + 2.0 * PI * 9.0;
        assert!((mesh.signed_volume - vol).abs() < 0.003 * vol, "seam={seam}");
        assert!((mesh.area - area).abs() < 0.003 * area, "seam={seam}");
        assert!(mesh.warnings.is_empty(), "{:?}", mesh.warnings);
        assert!(mesh.reversed_faces.is_empty());
        assert_eq!(Healing::free_edges(&mesh.triangles).len(), 0);
        assert!(mesh.max_trim_gap < 1e-9);
    }

    // Spherical cap & sphere lune through both poles
    let r = 5.0;
    let z = 3.0;
    let lat_circle = Analytic::circle(
        Frame::from_axis(
            V3::new(0.0, 0.0, z),
            V3::new(0.0, 0.0, 1.0),
            Some(V3::new(1.0, 0.0, 0.0)),
        ),
        4.0,
        0.0,
        2.0 * PI,
    )
    .unwrap();
    let cap_area = 2.0 * PI * r * (r - z);
    for (rev, want) in [(false, cap_area), (true, 4.0 * PI * r * r - cap_area)] {
        let mut m = CadModel::new(CadFormat::Step);
        let mut f = CadFace::new(Analytic::sphere(z_frame, r).unwrap());
        let mut e = CadEdge::new(EdgeGeometry::XyzCurve(lat_circle.clone()));
        e.reversed = rev;
        f.loops = vec![vec![e]];
        f.oriented = true;
        f.trim_side = TrimSide::LeftInUv;
        m.faces = vec![f];
        let mesh = Tessellator::tessellate(&m, &opts(0.002));
        assert!((mesh.area - want).abs() < 0.003 * want, "rev={rev}");
    }

    // Loose unoriented planes forming a 2x3x4 box -> healed to signedVolume = +24
    let mut loose = CadModel::new(CadFormat::Iges);
    let quad = |o: V3, x: V3, y: V3| -> CadFace {
        CadFace::new(Analytic::plane(o, x, y, (0.0, 1.0), (0.0, 1.0)).unwrap())
    };
    loose.faces = vec![
        quad(V3::ZERO, V3::new(2.0, 0.0, 0.0), V3::new(0.0, 3.0, 0.0)),
        quad(
            V3::new(0.0, 0.0, 4.0),
            V3::new(2.0, 0.0, 0.0),
            V3::new(0.0, 3.0, 0.0),
        ),
        quad(V3::ZERO, V3::new(2.0, 0.0, 0.0), V3::new(0.0, 0.0, 4.0)),
        quad(
            V3::new(0.0, 3.0, 0.0),
            V3::new(2.0, 0.0, 0.0),
            V3::new(0.0, 0.0, 4.0),
        ),
        quad(V3::ZERO, V3::new(0.0, 3.0, 0.0), V3::new(0.0, 0.0, 4.0)),
        quad(
            V3::new(2.0, 0.0, 0.0),
            V3::new(0.0, 3.0, 0.0),
            V3::new(0.0, 0.0, 4.0),
        ),
    ];
    let healed = Tessellator::tessellate(&loose, &opts(0.01));
    assert!((healed.signed_volume - 24.0).abs() < 1e-9);
    assert!((healed.sewn_fraction - 1.0).abs() < 1e-9);
    assert_eq!(healed.reversed_faces.len(), 3);
}

// ============================================================================
// 4. Hostile Input, Zlib, Mirroring, Far-Origin & Cycle Robustness (`RobustnessTests.swift`)
// ============================================================================

fn decode_b64(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b' ' | b'\n' | b'\r' => continue,
            _ => panic!("bad base64 char {b}"),
        };
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

#[test]
fn zlib_inflate_blocks_and_hostile_streams() {
    let plain = |n: usize, f: &dyn Fn(usize) -> usize| -> Vec<u8> {
        (0..n).map(|i| (f(i) & 0xFF) as u8).collect()
    };
    let cases = [
        (
            "eAEBLAHT/gAffBfwB1zwwdAdqHF4vkECAT65cmqfEsOy30r02wBjBOMAXPXM4TTFlKLtdj1ChQbGw/53LiNWyHdkj/ifhKgJqIWg+ZBmecpZJjF6AsfKC4pHQnzzqJvMO+jU/WQJ7A1sCuX+Veq9zh6rdn/GSw4QT8yHgLcs4NEAbRgBKI4xEjGOKQIabwLT4i+6hIvQUxQTUMyFfLEk1cTyXQbtEnUW9hNuB97zRtintP+IT1SYGdjVEIlANmnaiXahCrKXuhu6l7IMo3iL3Gs4RI0U2dwdnFpVjgW6rd5O++YPdhv+IH8c9xBn/NDhML2IkdheISJh3pmSyj/y4xJ/KhQ7oEMkQ6A8FSyBFOX0Qs2WneJlJiZj3peOwzbo1wRvGP8kiCkIJYAZ8AZZ6rnGEVVrkB4=",
            plain(300, &|i| i * i * 31 + i / 7),
        ),
        (
            "eNrLSM3JyVfIQCcBaAMIsQ==",
            b"hello hello hello hello".to_vec(),
        ),
        (
            "eNq11EcKBSEAA9Cxjb2Xuf9NP3xBELdm+3YhJA+X2qdC+Gt8rIRJ41J97qKyPjcilAm5UiFtSI3yyxhzZ0K7UDp9tY2lsVe5y9hnrjFzjRn2Mv5zjZnrm2E/fhkBFR8IqPhAQMUHAio+EFDxgaBpbwia9oagaW8ImvaGoGlvCLz0hcBLXwi89IXAS18IvPSFP9jBWxc=",
            plain(2000, &|i| (i % 7) * 3 + (i / 100) % 5 + (i * i) % 3),
        ),
    ];
    for (encoded, expected) in &cases {
        let stream = decode_b64(encoded);
        assert_eq!(
            Inflate::zlib(&stream, 0..stream.len(), expected.len()).unwrap(),
            *expected
        );
        assert!(Inflate::zlib(&stream, 0..(stream.len() - 8), expected.len()).is_err());
        assert!(Inflate::zlib(&stream, 0..stream.len(), expected.len() + 1).is_err());
    }

    let stream = decode_b64("eNrLSM3JyVfIQCcBaAMIsQ==");
    assert!(Inflate::zlib(&stream, 0..stream.len(), 1 << 29).is_err());
    assert!(Inflate::zlib(&stream, 0..stream.len(), usize::MAX).is_err());
    assert!(Inflate::zlib(&stream, 0..stream.len(), 4).is_err());
    let mut damaged = stream.clone();
    let last = damaged.len() - 1;
    damaged[last] ^= 0x40;
    assert!(Inflate::zlib(&damaged, 0..damaged.len(), 23).is_err());
    assert_eq!(Inflate::adler32(b"Wikipedia"), 0x11E6_0398);
}

#[test]
fn robustness_mirror_dedup_far_origin_damaged_and_cycles() {
    // 1. Mirroring cylinder.3dm doubles triangles & area while keeping face ranges contiguous
    let cyl_model = CadImporter::read_bytes(&fixture("cylinder.3dm"), None, None).unwrap();
    let mut opts = TessellationOptions::default();
    opts.relative_tolerance = 1e-3;
    let plain = Tessellator::tessellate(&cyl_model, &opts);
    opts.mirror_y = true;
    let mirrored = Tessellator::tessellate(&cyl_model, &opts);
    assert_eq!(mirrored.triangles.len(), 2 * plain.triangles.len());
    assert_eq!(mirrored.face_ranges.len(), plain.face_ranges.len());
    assert!((mirrored.area / plain.area - 2.0).abs() < 1e-9);

    // 2. Duplicate faces are dropped once
    let mut patch_model = CadImporter::read_bytes(&fixture("patch_brep.3dm"), None, None).unwrap();
    let single = Tessellator::tessellate(&patch_model, &TessellationOptions::default());
    let nf = patch_model.faces.len();
    let dup = patch_model.faces.clone();
    patch_model.faces.extend(dup);
    let doubled = Tessellator::tessellate(&patch_model, &TessellationOptions::default());
    assert!((doubled.area / single.area - 1.0).abs() < 1e-9);
    assert!(
        doubled
            .warnings
            .iter()
            .any(|w| w.starts_with(&format!("dropped {nf} duplicate face")))
    );

    // 3. Unit cube 1e8 m from origin preserves exact volume = 1.0
    let o = V3::new(1e8, -2e8, 3e8);
    let p = |x: f64, y: f64, z: f64| -> V3 { o + V3::new(x, y, z) };
    let quads = [
        (p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0), p(1.0, 1.0, 0.0), p(1.0, 0.0, 0.0)),
        (p(0.0, 0.0, 1.0), p(1.0, 0.0, 1.0), p(1.0, 1.0, 1.0), p(0.0, 1.0, 1.0)),
        (p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(1.0, 0.0, 1.0), p(0.0, 0.0, 1.0)),
        (p(0.0, 1.0, 0.0), p(0.0, 1.0, 1.0), p(1.0, 1.0, 1.0), p(1.0, 1.0, 0.0)),
        (p(0.0, 0.0, 0.0), p(0.0, 0.0, 1.0), p(0.0, 1.0, 1.0), p(0.0, 1.0, 0.0)),
        (p(1.0, 0.0, 0.0), p(1.0, 1.0, 0.0), p(1.0, 1.0, 1.0), p(1.0, 0.0, 1.0)),
    ];
    let mut far_model = CadModel::new(CadFormat::Rhino3dm);
    let mut tris = Vec::new();
    for q in quads {
        tris.push(Triangle::new(q.0, q.1, q.2));
        tris.push(Triangle::new(q.0, q.2, q.3));
    }
    let mut cm = CadMesh::new(tris);
    cm.body = 0;
    far_model.add_mesh(cm);
    let far_mesh = Tessellator::tessellate(&far_model, &TessellationOptions::default());
    assert!((far_mesh.signed_volume - 1.0).abs() < 1e-6);
    assert!((far_mesh.area - 6.0).abs() < 1e-6);

    // 4. Truncated / damaged files never panic
    for name in ["sphere.3dm", "boxhole.step", "boxhole_brep.igs", "meshbig.3dm"] {
        let data = fixture(name);
        for cut in [data.len() / 3, data.len() / 2, data.len() - 7] {
            if let Ok(m) = CadImporter::read_bytes(&data[..cut], None, Some(name)) {
                let _ = Tessellator::tessellate(&m, &TessellationOptions::default());
            }
        }
    }
    assert!(matches!(
        CadImporter::read_bytes(b"neither format", None, None),
        Err(CadError::UnsupportedFormat(_))
    ));

    // 5. STEP self-wrapping cycles & exponential composite curves / assemblies stay bounded
    let step_wrap = |body: &str| -> Vec<u8> {
        format!("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n{body}\nENDSEC;\nEND-ISO-10303-21;\n")
            .into_bytes()
    };
    let cyc = CadImporter::read_bytes(
        &step_wrap(
            "#1=ORIENTED_FACE('',*,#1,.T.);\n#2=CLOSED_SHELL('',(#1));\n#3=MANIFOLD_SOLID_BREP('',#2);\n#4=ORIENTED_CLOSED_SHELL('',*,#4,.T.);\n#5=MANIFOLD_SOLID_BREP('',#4);",
        ),
        None,
        None,
    )
    .unwrap();
    assert!(cyc.faces.is_empty());

    let mut comp_lines = vec![
        "#1=CARTESIAN_POINT('',(0.,0.,0.));".to_string(),
        "#2=DIRECTION('',(1.,0.,0.));".to_string(),
        "#3=VECTOR('',#2,1.);".to_string(),
        "#4=LINE('',#1,#3);".to_string(),
        "#5=CARTESIAN_POINT('',(1.,0.,0.));".to_string(),
        "#6=VERTEX_POINT('',#1);".to_string(),
        "#7=VERTEX_POINT('',#5);".to_string(),
    ];
    let mut below = 4usize;
    let mut id = 100usize;
    for _ in 0..12 {
        comp_lines.push(format!("#{id}=COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{below});"));
        let ten = vec![format!("#{id}"); 10].join(",");
        comp_lines.push(format!("#{}=COMPOSITE_CURVE('',({ten}),.F.);", id + 1));
        below = id + 1;
        id += 2;
    }
    comp_lines.extend([
        format!("#50=EDGE_CURVE('',#6,#7,#{below},.T.);"),
        "#51=ORIENTED_EDGE('',*,*,#50,.T.);".to_string(),
        "#52=EDGE_LOOP('',(#51));".to_string(),
        "#53=FACE_BOUND('',#52,.T.);".to_string(),
        "#54=AXIS2_PLACEMENT_3D('',#1,$,$);".to_string(),
        "#55=PLANE('',#54);".to_string(),
        "#56=ADVANCED_FACE('',(#53),#55,.T.);".to_string(),
    ]);
    let t0 = Instant::now();
    let comp_m =
        CadImporter::read_bytes(&step_wrap(&comp_lines.join("\n")), None, None).unwrap();
    assert!(t0.elapsed().as_secs() < 20);
    assert!(comp_m.skipped.keys().any(|k| k.contains("pieces")));

    // 6. Weights out of range & periodic wrap overflow
    assert!(wrap_periodic(1.7e308, -1e308, 0.0).is_finite());
    assert_eq!(wrap_periodic(7.0, 0.0, 2.0), 1.0);
    let _ = (Rhino3dmCode::OBJECT_RECORD, Rhino3dmUuid::NIL);
}
