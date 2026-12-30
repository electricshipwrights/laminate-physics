use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use lam_artifacts::{MeshArtifact, VolumeFieldArtifact, WaveFieldArtifact};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use lam_render::{
    ColorMap, SdfRaymarchRenderer, SdfRenderMode, SdfRenderOptions, SliceAxis, SliceRenderOptions,
    WaveRenderOptions, render_volume_slice_png, render_wave_field_png,
};
use lam_rt::{Backend, Runtime};

fn test_runtime() -> Runtime {
    let backend = match env::var("LAMX_TEST_BACKEND").as_deref() {
        Ok("metal") => Backend::Metal,
        Ok("cpu") => Backend::Cpu,
        _ => Backend::Cpu,
    };
    Runtime::new(backend).expect("create test runtime")
}

fn temp_dir(name: &str) -> PathBuf {
    let p = env::temp_dir().join(format!("lam_render_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn assert_valid_png(path: &std::path::Path) {
    let bytes = fs::read(path).expect("read png");
    assert!(bytes.len() > 100, "PNG too small: {} bytes", bytes.len());
    assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}

#[test]
fn raymarch_wigley_hull_and_wave_field() {
    let rt = test_runtime();
    // Outward-CCW watertight box hull (`MeshArtifact::unit_box`)
    let mesh = MeshArtifact::unit_box(2.4, 0.5, 0.34);
    let baker = MeshSdfBaker::new(&rt).expect("init baker");
    let (brick, _bake_summary) = baker
        .bake_mesh(
            &mesh,
            &SdfBakeConfig {
                resolution: 32,
                sym_axis: 1,
                ..SdfBakeConfig::default()
            },
        )
        .expect("bake barge brick");

    // Synthetic Kelvin-like wave field around the Wigley hull
    let (nx, ny) = (32usize, 24usize);
    let mut eta = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        let x = -2.0 + (ix as f64) * 0.15;
        for iy in 0..ny {
            let y = -1.2 + (iy as f64) * 0.10;
            let wave = 0.03 * (2.8 * x).sin() * (-0.5 * y * y).exp();
            eta.push(wave as f32);
        }
    }
    let wf = WaveFieldArtifact {
        name: "synthetic_kelvin".to_string(),
        nx,
        ny,
        origin: [-2.0, -1.2],
        spacing: [0.15, 0.10],
        sym_y: false,
        eta,
    };

    let renderer = SdfRaymarchRenderer::new(&rt).expect("init raymarch renderer");
    let dir = temp_dir("raymarch");

    for (mode, fname) in [
        (SdfRenderMode::Shaded, "shaded_wave.png"),
        (SdfRenderMode::CutCell, "cutcell.png"),
        (SdfRenderMode::Zebra, "zebra.png"),
    ] {
        let out = dir.join(fname);
        let opts = SdfRenderOptions {
            width: 160,
            height: 100,
            mode,
            ssaa: if mode == SdfRenderMode::Shaded { 2 } else { 1 },
            show_lines: mode == SdfRenderMode::Shaded,
            ..SdfRenderOptions::default()
        };
        let wave_opt = if mode == SdfRenderMode::Shaded {
            Some(&wf)
        } else {
            None
        };
        let summary = renderer
            .render_to_png(&brick, wave_opt, None, &opts, &out)
            .expect("render sdf png");
        assert_eq!(summary.width, 160);
        assert_eq!(summary.height, 100);
        assert_valid_png(&out);
    }

    let rgb = renderer
        .render_rgb(
            &brick,
            Some(&wf),
            None,
            &SdfRenderOptions {
                width: 96,
                height: 64,
                ..SdfRenderOptions::default()
            },
        )
        .expect("render rgb");
    // Ensure image has rich shading variation (not flat black or flat background).
    let first = &rgb[0..3];
    let distinct = rgb.chunks_exact(3).filter(|p| *p != first).count();
    assert!(
        distinct > 500,
        "expected rich shaded hull+wave pixels, only {distinct} varied"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn render_cfd_slice_and_wave_heatmap_and_isosurface() {
    let (nx, ny, nz) = (24usize, 12usize, 16usize);
    let xs: Vec<f64> = (0..nx).map(|i| -1.5 + (i as f64) * 0.14).collect();
    let ys: Vec<f64> = (0..ny).map(|j| -0.6 + (j as f64) * 0.11).collect();
    let zs: Vec<f64> = (0..nz).map(|k| -0.5 + (k as f64) * 0.08).collect();
    let n = nx * ny * nz;
    let mut alpha = Vec::with_capacity(n);
    let mut phi = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);

    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let eta = 0.06 * (2.5 * x).sin() * (1.8 * y).cos();
                let a = ((eta - z) / 0.08 + 0.5).clamp(0.0, 1.0) as f32;
                let r = (x * x + y * y + (z + 0.05).powi(2)).sqrt() - 0.25;
                alpha.push(a);
                phi.push(r as f32);
                vel.push([
                    (1.5 + 0.3 * (2.0 * x).cos()) as f32,
                    (0.2 * y) as f32,
                    (0.15 * (2.5 * x).cos()) as f32,
                ]);
            }
        }
    }
    let mut scalars = BTreeMap::new();
    scalars.insert("alpha".to_string(), alpha);
    scalars.insert("phi".to_string(), phi);
    let mut vectors = BTreeMap::new();
    vectors.insert("velocity".to_string(), vel);

    let mut vf = VolumeFieldArtifact {
        name: "synthetic_tank".to_string(),
        xs,
        ys,
        zs,
        scalars,
        vectors,
    };
    vf.compute_derived_velocity_fields();

    let dir = temp_dir("slice");
    let slice_alpha = dir.join("slice_alpha.png");
    let s1 = render_volume_slice_png(
        &vf,
        &SliceRenderOptions {
            field: "alpha".to_string(),
            axis: SliceAxis::Y,
            coord: Some(0.0),
            width: 320,
            ..SliceRenderOptions::default()
        },
        &slice_alpha,
    )
    .expect("render alpha slice");
    assert_eq!(s1.cmap, ColorMap::Water);
    assert_valid_png(&slice_alpha);

    let slice_vel = dir.join("slice_vel.png");
    let s2 = render_volume_slice_png(
        &vf,
        &SliceRenderOptions {
            field: "u_mag".to_string(),
            axis: SliceAxis::Y,
            coord: Some(0.0),
            width: 320,
            ..SliceRenderOptions::default()
        },
        &slice_vel,
    )
    .expect("render u_mag slice");
    assert_eq!(s2.cmap, ColorMap::Viridis);
    assert_valid_png(&slice_vel);

    let wave = vf.extract_wave_field(0.0, false).expect("extract wave");
    let wave_png = dir.join("wave_eta.png");
    let ws = render_wave_field_png(
        &wave,
        &WaveRenderOptions {
            width: 320,
            ..WaveRenderOptions::default()
        },
        &wave_png,
    )
    .expect("render wave heatmap");
    assert!(ws.max_abs_eta_m > 0.01);
    assert_valid_png(&wave_png);

    let iso = vf
        .extract_isosurface_mesh("alpha", 0.5, "free_surface")
        .expect("extract alpha=0.5 isosurface");
    assert!(iso.tris.len() > 20);
    let vtr = dir.join("tank.vtr");
    vf.write_vtr(&vtr).expect("write vtr");
    let vtr_txt = fs::read_to_string(&vtr).expect("read vtr");
    assert!(vtr_txt.contains("<RectilinearGrid"));
    assert!(vtr_txt.contains("Name=\"vorticity_mag\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn video_sequence_apng_storyboard_and_split_stacking() {
    use lam_render::{VideoOutputConfig, VideoSequenceWriter, stack_frames_vertical};

    let dir = temp_dir("video_seq");
    let apng = dir.join("anim.apng");
    let sb = dir.join("storyboard.png");
    let frames_dir = dir.join("frames");

    let mut writer = VideoSequenceWriter::new(VideoOutputConfig {
        fps: 12,
        apng: Some(apng.clone()),
        mp4: None,
        storyboard: Some(sb.clone()),
        frames_dir: Some(frames_dir.clone()),
        storyboard_cols: 2,
        storyboard_max_frames: 4,
    })
    .expect("init video writer");

    for k in 0..4u8 {
        let top = vec![40 + k * 40; 32 * 20 * 3];
        let bot = vec![20 + k * 30; 32 * 12 * 3];
        let (w, h, stacked) = stack_frames_vertical(32, 20, &top, 12, &bot).expect("stack");
        assert_eq!((w, h), (32, 36));
        writer.push_frame(w, h, stacked).expect("push frame");
    }
    let summary = writer.finish().expect("finish sequence");
    assert_eq!(summary.frame_count, 4);
    assert_eq!((summary.width, summary.height), (32, 36));
    assert_valid_png(&apng);
    assert_valid_png(&sb);
    assert!(frames_dir.join("frame_0003.png").is_file());
    let apng_bytes = fs::read(&apng).unwrap();
    assert!(apng_bytes.windows(4).any(|w| w == b"acTL"));
    assert!(apng_bytes.windows(4).any(|w| w == b"fdAT"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sdf_render_session_and_jpeg_encoding() {
    use lam_render::{encode_rgb_jpeg, render_wave_field_rgb};

    let rt = test_runtime();
    let baker = MeshSdfBaker::new(&rt).expect("init baker");
    let mesh = MeshArtifact::unit_box(2.4, 0.5, 0.34);
    let (brick, _) = baker
        .bake_mesh(
            &mesh,
            &SdfBakeConfig {
                resolution: 32,
                sym_axis: 1,
                ..SdfBakeConfig::default()
            },
        )
        .expect("bake box sdf");

    let renderer = SdfRaymarchRenderer::new(&rt).expect("init raymarcher");
    let opts = SdfRenderOptions {
        width: 192,
        height: 128,
        mode: SdfRenderMode::Shaded,
        show_water: true,
        show_lines: true,
        ssaa: 1,
        ..SdfRenderOptions::default()
    };

    let direct_rgb = renderer
        .render_rgb(&brick, None, None, &opts)
        .expect("direct render_rgb");
    let mut session = renderer
        .create_session(&brick, None)
        .expect("create cached session");
    let session_rgb = session
        .render_rgb(&renderer, &opts)
        .expect("session render_rgb");
    assert_eq!(direct_rgb, session_rgb, "cached session must match one-shot render");

    let jpg = encode_rgb_jpeg(opts.width, opts.height, &session_rgb, 80).expect("encode jpeg");
    assert!(jpg.len() > 256, "JPEG should be non-trivial");
    assert_eq!(&jpg[..2], &[0xFF, 0xD8], "JPEG SOI marker");
    assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9], "JPEG EOI marker");
    assert!(
        jpg.len() < session_rgb.len() / 4,
        "JPEG should compress significantly (jpg={} raw={})",
        jpg.len(),
        session_rgb.len()
    );

    // Swap a wave field onto the cached session and verify wave heatmap RGB encoding too.
    let (nx, ny) = (24, 16);
    let mut eta = vec![0.0_f32; nx * ny];
    for ix in 0..nx {
        for iy in 0..ny {
            eta[ix * ny + iy] = 0.04 * ((ix as f32) * 0.4).sin() * ((iy as f32) * 0.3).cos();
        }
    }
    let wf = WaveFieldArtifact {
        name: "test_wave".to_string(),
        nx,
        ny,
        origin: [-2.5, 0.0],
        spacing: [0.25, 0.15],
        sym_y: true,
        eta,
    };
    session
        .set_wave(&renderer, Some(&wf))
        .expect("attach wave to session");
    assert!(session.has_wave());
    let wave_rgb = session
        .render_rgb(&renderer, &opts)
        .expect("render with wave");
    assert_ne!(wave_rgb, session_rgb, "wave field should visibly affect rendered frame");

    let (ww, wh, wrgb, wsum) = render_wave_field_rgb(
        &wf,
        &WaveRenderOptions {
            width: 240,
            ..WaveRenderOptions::default()
        },
    )
    .expect("render_wave_field_rgb");
    assert_eq!(wrgb.len(), (ww as usize) * (wh as usize) * 3);
    assert!(wsum.max_abs_eta_m > 0.01);
    let wjpg = encode_rgb_jpeg(ww, wh, &wrgb, 82).expect("encode wave jpeg");
    assert_eq!(&wjpg[..2], &[0xFF, 0xD8]);

    // Update @grad adjoint sensitivity buffers in-place on the cached session and render Adjoint mode.
    let bad_err = session.set_adjoint(&renderer, Some((&[0.1_f32; 3], &[0.1_f32; 2])));
    assert!(bad_err.is_err(), "mismatched adjoint buffer lengths must be rejected");

    let d_pool = vec![0.5_f32; brick.pool.len()];
    let d_coarse = vec![-0.25_f32; brick.coarse.len()];
    session
        .set_adjoint(&renderer, Some((&d_pool, &d_coarse)))
        .expect("set adjoint on session");
    let adj_opts = SdfRenderOptions {
        mode: SdfRenderMode::Adjoint,
        adj_scale: 2.0,
        ..opts
    };
    let adj_rgb = session
        .render_rgb(&renderer, &adj_opts)
        .expect("render adjoint mode");
    assert_eq!(adj_rgb.len(), (adj_opts.width as usize) * (adj_opts.height as usize) * 3);
    assert_ne!(adj_rgb, wave_rgb, "adjoint heatmap mode should differ from shaded mode");
}
