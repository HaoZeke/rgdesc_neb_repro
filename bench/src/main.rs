//! Reproducible benchmark suite for the rgsaddle + rgdesc Nature Computational Science paper:
//! 1. `scaling`  -> `results/csv/descriptor_scaling.csv`, `results/checks/scaling_meta.json`
//! 2. `pullback` -> `results/csv/pullback_conditioning.csv`
//! 3. `neb`      -> `results/csv/neb_comparison.csv`, `results/paths/*.con` (via `readcon-core`),
//!    and `results/checks/readcon_roundtrip.json`
//! 4. `gpridge`  -> `results/csv/gpridge_sparse_soap.csv` (`SparseAtomEnvironments` active-region scaling)
//! 5. `xtb`      -> `results/csv/xtb_neb.csv` (GFN2-xTB reactions via `otool_xtb`)
//! 6. `mlip`     -> `results/csv/mlip_neb.csv` (UMA-S-1.1 OMol + Metatomic PET-MAD v1.5.0 on Baker reactions via `rgpot` C ABI)

use std::error::Error;
use std::ffi::{CStr, c_char, c_double, c_int, c_long, c_void};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rgsafemath_core::dot2;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, CellSpec, Descriptor, InverseDistanceConfig,
    InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor, PullbackConfig,
    PullbackConstraints, SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor,
    SystemView, regularized_pullback,
};
use rgmin::{
    Control, DescriptorManifold, DescriptorParams, DescriptorPrecon, EON_MAX_MOVE, FireKind,
    LindhParams, Method, Oracle, RigidMode, RigidRequest, RigidWorkspace, Rlbfgs, Solver, Status,
    StopNorm, minimize_rlbfgs,
};
use rgmin::manifold::RigidQuotient;
use rgsaddle::{EnergyReference, TangentKind};
use rgsaddle::band::{BandConfig, BandSession, BandStatus, BandSurface, Cell};
use rgsaddle::descriptor_band::{
    DescriptorBandSession, DescriptorChart, DescriptorMetricConfig,
};
use rgsaddle::error::SaddleError;
use rgsaddle::geodesic::{GeodesicConfig, geodesic_path};
use rgsaddle::idpp::{IdppConfig, idpp_path};
use rgsaddle::io::{ConImage, ConSpecies, frames_from_con, write_band};
use rgsaddle::linear_path;
use rgsaddle::minmode::{MinModeConfig, MinModeKind, MinModeSession, MinModeStatus, PointSurface};
use rgsaddle::ocineb::{OcinebConfig, OcinebPhase, OcinebSession, OcinebStatus};
use rgsaddle::relax::{RelaxConfig, relax_to_tolerance};
use rgsaddle::saddle_index::{SaddleIndexCheck, saddle_index};

// ============================================================================
// Deterministic PRNG (splitmix64) for reproducible geometries
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn make_fcc_supercell(nx: usize, ny: usize, nz: usize, a: f64, jitter: f64) -> (Vec<[f64; 3]>, CellSpec) {
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ];
    let mut rng = SplitMix64(0x5eed_cafe_1234_5678 ^ ((nx * 100 + ny * 10 + nz) as u64));
    let mut coords = Vec::with_capacity(nx * ny * nz * 4);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                for b in &basis {
                    coords.push([
                        (ix as f64) * a + b[0] + rng.uniform(-jitter, jitter),
                        (iy as f64) * a + b[1] + rng.uniform(-jitter, jitter),
                        (iz as f64) * a + b[2] + rng.uniform(-jitter, jitter),
                    ]);
                }
            }
        }
    }
    let cell = CellSpec::Triclinic {
        vectors: [
            [(nx as f64) * a, 0.0, 0.0],
            [0.0, (ny as f64) * a, 0.0],
            [0.0, 0.0, (nz as f64) * a],
        ],
        periodic: [true, true, true],
    };
    (coords, cell)
}

fn make_cluster(n: usize, spacing: f64, seed: u64) -> (Vec<[f64; 3]>, Vec<u32>) {
    let mut rng = SplitMix64(seed);
    let mut coords = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let side = (n as f64).cbrt().ceil() as usize;
    let mut idx = 0usize;
    'outer: for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                if idx >= n {
                    break 'outer;
                }
                coords.push([
                    (ix as f64) * spacing + rng.uniform(-0.15, 0.15),
                    (iy as f64) * spacing + rng.uniform(-0.15, 0.15),
                    (iz as f64) * spacing + rng.uniform(-0.15, 0.15),
                ]);
                z.push(if idx.is_multiple_of(3) { 6 } else { 1 });
                idx += 1;
            }
        }
    }
    (coords, z)
}

fn rotate_and_translate(coords: &[[f64; 3]], perm: &[usize]) -> Vec<[f64; 3]> {
    let (a, b, c) = (0.7_f64, 1.1_f64, -0.4_f64);
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    let (cc, sc) = (c.cos(), c.sin());
    let r = [
        [ca * cb * cc - sa * sc, -ca * cb * sc - sa * cc, ca * sb],
        [sa * cb * cc + ca * sc, -sa * cb * sc + ca * cc, sa * sb],
        [-sb * cc, sb * sc, cb],
    ];
    let t = [1.37, -2.41, 0.89];
    perm.iter()
        .map(|&i| {
            let p = coords[i];
            [
                r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
                r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
                r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
            ]
        })
        .collect()
}

fn max_fd_jacobian_error(
    desc: &dyn Descriptor,
    coords: &[[f64; 3]],
    z: &[u32],
    cell: CellSpec,
) -> Result<f64, Box<dyn Error>> {
    let sys = SystemView::new(coords, Some(z), cell, None)?;
    let d = desc.dim_for_system(&sys)?;
    let ndof = 3 * coords.len();
    let mut val = vec![0.0; d];
    let mut jac = Array2::<f64>::zeros((d, ndof));
    desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;

    let eps = 1e-6;
    let mut max_err = 0.0_f64;
    let mut pos = coords.to_vec();
    let mut vp = vec![0.0; d];
    let mut vm = vec![0.0; d];
    let check_atoms = coords.len().min(6);
    for a in 0..check_atoms {
        for ax in 0..3 {
            let orig = pos[a][ax];
            pos[a][ax] = orig + eps;
            let sp = SystemView::new(&pos, Some(z), cell, None)?;
            desc.eval(&sp, &mut vp)?;
            pos[a][ax] = orig - eps;
            let sm = SystemView::new(&pos, Some(z), cell, None)?;
            desc.eval(&sm, &mut vm)?;
            pos[a][ax] = orig;
            let col = 3 * a + ax;
            for r in 0..d {
                let fd = (vp[r] - vm[r]) / (2.0 * eps);
                let err = (jac[[r, col]] - fd).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
    }
    Ok(max_err)
}

fn invariance_error(desc: &dyn Descriptor, coords: &[[f64; 3]], z: &[u32]) -> Result<f64, Box<dyn Error>> {
    let sys = SystemView::new(coords, Some(z), CellSpec::Free, None)?;
    let d = desc.dim_for_system(&sys)?;
    let mut v1 = vec![0.0; d];
    desc.eval(&sys, &mut v1)?;

    let perm: Vec<usize> = (0..coords.len()).rev().collect();
    let coords2 = rotate_and_translate(coords, &perm);
    let z2: Vec<u32> = perm.iter().map(|&i| z[i]).collect();
    let sys2 = SystemView::new(&coords2, Some(&z2), CellSpec::Free, None)?;
    let mut v2 = vec![0.0; d];
    desc.eval(&sys2, &mut v2)?;

    Ok(v1
        .iter()
        .zip(v2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max))
}

// ============================================================================
// Stage 1: Descriptor scaling, analytic Jacobian accuracy & invariance
// ============================================================================

fn run_descriptor_scaling(out_dir: &Path) -> Result<(f64, f64), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("descriptor_scaling.csv"))?;
    writeln!(
        w,
        "descriptor,variant,geometry,n_atoms,dim,repeats,eval_ms,jac_ms,jac_over_eval,fd_max_err,e3_perm_err"
    )?;

    let mut worst_fd = 0.0_f64;
    let mut worst_inv = 0.0_f64;

    let fcc_sizes = [(2usize, 2usize, 1usize), (2, 2, 2), (3, 3, 2), (3, 3, 3), (4, 4, 3), (5, 4, 4)];
    for &(nx, ny, nz) in &fcc_sizes {
        let (coords, cell) = make_fcc_supercell(nx, ny, nz, 3.615, 0.08);
        let n = coords.len();
        let z = vec![29u32; n];
        let sys = SystemView::new(&coords, Some(&z), cell, None)?;

        let descriptors: Vec<(&str, &str, Box<dyn Descriptor>)> = vec![
            (
                "soap",
                "n4_l4_rc4.5",
                Box::new(SoapDescriptor::new(SoapConfig {
                    cutoff: 4.5,
                    max_radial: 4,
                    max_angular: 4,
                    gaussian_width: 0.4,
                    species_vocab: vec![29],
                    ..Default::default()
                })?),
            ),
            (
                "soap",
                "n6_l6_rc4.5",
                Box::new(SoapDescriptor::new(SoapConfig {
                    cutoff: 4.5,
                    max_radial: 6,
                    max_angular: 6,
                    gaussian_width: 0.4,
                    species_vocab: vec![29],
                    ..Default::default()
                })?),
            ),
            (
                "ace",
                "n3_l3_rc4.5",
                Box::new(AceDescriptor::new(AceConfig {
                    cutoff: 4.5,
                    max_radial: 3,
                    max_angular: 3,
                    gaussian_width: 0.4,
                    species_vocab: vec![29],
                    ..Default::default()
                })?),
            ),
            (
                "steinhardt",
                "q4q6_rc3.2",
                Box::new(SteinhardtDescriptor::new(SteinhardtConfig {
                    cutoff: 3.2,
                    ..Default::default()
                })?),
            ),
        ];

        for (name, variant, desc) in &descriptors {
            let d = desc.dim_for_system(&sys)?;
            let mut val = vec![0.0; d];
            let mut jac = Array2::<f64>::zeros((d, 3 * n));

            desc.eval(&sys, &mut val)?;
            desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;

            let reps = if n <= 64 { 20 } else if n <= 192 { 6 } else { 3 };
            let t0 = Instant::now();
            for _ in 0..reps {
                desc.eval(&sys, &mut val)?;
            }
            let eval_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let t1 = Instant::now();
            for _ in 0..reps {
                desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;
            }
            let jac_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let fd_err = if n <= 32 {
                let e = max_fd_jacobian_error(desc.as_ref(), &coords, &z, cell)?;
                worst_fd = worst_fd.max(e);
                e
            } else {
                f64::NAN
            };

            writeln!(
                w,
                "{name},{variant},fcc_pbc,{n},{d},{reps},{eval_ms:.4},{jac_ms:.4},{:.3},{fd_err:.3e},NaN",
                jac_ms / eval_ms.max(1e-9)
            )?;
        }
    }

    for &n in &[7usize, 13, 25, 50] {
        let (coords, z) = make_cluster(n, 1.55, 0x1000 + n as u64);
        let sys = SystemView::new(&coords, Some(&z), CellSpec::Free, None)?;

        let descriptors: Vec<(&str, &str, Box<dyn Descriptor>, bool)> = vec![
            (
                "soap",
                "n4_l3_rc5.0",
                Box::new(SoapDescriptor::new(SoapConfig {
                    cutoff: 5.0,
                    max_radial: 4,
                    max_angular: 3,
                    gaussian_width: 0.35,
                    species_vocab: vec![1, 6],
                    ..Default::default()
                })?),
                true,
            ),
            (
                "ace",
                "n3_l3_rc5.0",
                Box::new(AceDescriptor::new(AceConfig {
                    cutoff: 5.0,
                    max_radial: 3,
                    max_angular: 3,
                    gaussian_width: 0.35,
                    species_vocab: vec![1, 6],
                    ..Default::default()
                })?),
                true,
            ),
            (
                "morse_pair",
                "default",
                Box::new(MorsePairDescriptor::new(MorsePairConfig::default())?),
                false,
            ),
            (
                "inv_dist",
                "default",
                Box::new(InverseDistanceDescriptor::new(InverseDistanceConfig::default())),
                false,
            ),
        ];

        for (name, variant, desc, is_perm_inv) in &descriptors {
            let d = desc.dim_for_system(&sys)?;
            let mut val = vec![0.0; d];
            let mut jac = Array2::<f64>::zeros((d, 3 * n));
            desc.eval(&sys, &mut val)?;
            desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;

            let reps = if n <= 13 { 40 } else { 15 };
            let t0 = Instant::now();
            for _ in 0..reps {
                desc.eval(&sys, &mut val)?;
            }
            let eval_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let t1 = Instant::now();
            for _ in 0..reps {
                desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;
            }
            let jac_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let fd_err = if n <= 13 {
                let e = max_fd_jacobian_error(desc.as_ref(), &coords, &z, CellSpec::Free)?;
                worst_fd = worst_fd.max(e);
                e
            } else {
                f64::NAN
            };

            let inv_err = if *is_perm_inv {
                let e = invariance_error(desc.as_ref(), &coords, &z)?;
                worst_inv = worst_inv.max(e);
                e
            } else {
                f64::NAN
            };

            writeln!(
                w,
                "{name},{variant},cluster,{n},{d},{reps},{eval_ms:.4},{jac_ms:.4},{:.3},{fd_err:.3e},{inv_err:.3e}",
                jac_ms / eval_ms.max(1e-9)
            )?;
        }
    }

    Ok((worst_fd, worst_inv))
}

// ============================================================================
// Stage 2: Pullback conditioning (raw vs scale-normalized Tikhonov damping)
// ============================================================================

fn run_pullback_conditioning(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("pullback_conditioning.csv"))?;
    writeln!(
        w,
        "system,descriptor,mode,n_atoms,dim,lambda,eff_lambda,req_norm,realized_res,rel_res,step_norm,clipped"
    )?;

    let (lj7_coords, _) = make_cluster(7, 1.12, 0x7777);
    let lj7_z = vec![18u32; 7];
    let hcn_coords = vec![[1.2, 1.1, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]];
    let hcn_z = vec![1u32, 6, 7];

    type PullbackSystem<'a> = (&'a str, &'a [[f64; 3]], &'a [u32], Vec<u32>);
    let systems: Vec<PullbackSystem<'_>> = vec![
        ("hcn", &hcn_coords, &hcn_z, vec![1, 6, 7]),
        ("lj7", &lj7_coords, &lj7_z, vec![18]),
    ];

    for (sys_name, coords, z, vocab) in &systems {
        let sys = SystemView::new(coords, Some(z), CellSpec::Free, None)?;
        let n = coords.len();
        let ndof = 3 * n;

        let mut rng = SplitMix64(0xdead_beef ^ (n as u64));
        let mut dx_true = Array1::<f64>::zeros(ndof);
        for i in 0..ndof {
            dx_true[i] = rng.uniform(-0.04, 0.04);
        }

        let descs: Vec<(&str, Box<dyn Descriptor>)> = vec![
            (
                "soap",
                Box::new(SoapDescriptor::new(SoapConfig {
                    cutoff: 5.0,
                    max_radial: 4,
                    max_angular: 3,
                    gaussian_width: 0.35,
                    species_vocab: vocab.clone(),
                    ..Default::default()
                })?),
            ),
            (
                "ace",
                Box::new(AceDescriptor::new(AceConfig {
                    cutoff: 5.0,
                    max_radial: 3,
                    max_angular: 3,
                    gaussian_width: 0.35,
                    species_vocab: vocab.clone(),
                    ..Default::default()
                })?),
            ),
            (
                "morse_pair",
                Box::new(MorsePairDescriptor::new(MorsePairConfig::default())?),
            ),
            (
                "inv_dist",
                Box::new(InverseDistanceDescriptor::new(InverseDistanceConfig::default())),
            ),
        ];

        for (dname, desc) in &descs {
            let d = desc.dim_for_system(&sys)?;
            let mut val = vec![0.0; d];
            let mut jac = Array2::<f64>::zeros((d, ndof));
            desc.eval_with_jacobian(&sys, &mut val, &mut jac.view_mut())?;
            let frob2: f64 = jac.iter().map(|v| v * v).sum();
            let mean_sv2 = (frob2 / (ndof as f64)).max(1e-12);
            let dp = jac.dot(&dx_true);
            let weights = Array1::<f64>::ones(d);
            let constraints = PullbackConstraints {
                frozen_coordinates: vec![false; ndof],
                rigid_group_labels: Vec::new(),
                remove_translation: true,
            };

            for &(mode, scale) in &[("raw", 1.0_f64), ("normalized", mean_sv2)] {
                for &lam in &[1e-6_f64, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1] {
                    let eff = lam * scale;
                    let res = regularized_pullback(
                        jac.view(),
                        dp.view(),
                        weights.view(),
                        None,
                        &constraints,
                        PullbackConfig {
                            damping: eff,
                            trust_radius: 1.0,
                            length_scale: 1.0,
                        },
                    )?;
                    let step_norm = res.step.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let rel_res = res.realized_weighted_residual / res.requested_weighted_norm.max(1e-15);
                    writeln!(
                        w,
                        "{sys_name},{dname},{mode},{n},{d},{lam:.1e},{eff:.3e},{:.6e},{:.6e},{rel_res:.6e},{step_norm:.6e},{}",
                        res.requested_weighted_norm, res.realized_weighted_residual, res.clipped
                    )?;
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Stage 3: Head-to-head NEB suite + canonical `readcon` `.con` export
// ============================================================================

struct CountingSurface<S> {
    inner: S,
    calls: AtomicUsize,
}

impl<S> CountingSurface<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
    fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
    }
}

impl<S: BandSurface> BandSurface for CountingSurface<S> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.calls.fetch_add(positions.nrows(), Ordering::Relaxed);
        self.inner.eval(positions, energies, gradients)
    }

    fn eval_image(
        &self,
        _image: usize,
        position: ArrayView1<'_, f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        PointSurface::eval(self, position)
    }
}

impl<S: BandSurface + Sync> PointSurface for CountingSurface<S> {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let pos = x.insert_axis(ndarray::Axis(0)).to_owned();
        let mut e = Array1::<f64>::zeros(1);
        let mut g = Array2::<f64>::zeros((1, x.len()));
        BandSurface::eval(self, pos.view(), &mut e, &mut g)?;
        Ok((e[0], g.row(0).to_owned()))
    }
}

struct RefSurface<'a>(&'a (dyn BandSurface + Sync));
impl BandSurface for RefSurface<'_> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.0.eval(positions, energies, gradients)
    }
}

/// Smooth, strictly E(3)-invariant 3-atom HCN <-> HNC isomerization surface:
///   V(r_H, r_C, r_N) = 20 (|r_N - r_C| - 1.16)^2
///                    + 8  (|r_H - mid| - 1.65)^2
///                    + 1.5 exp(-2 s^2)
/// where mid = (r_C + r_N) / 2 and s = (r_H - mid) . (r_N - r_C) / |r_N - r_C|.
/// Exact T-shaped saddle at s = 0, |r_N - r_C| = 1.16, |r_H - mid| = 1.65 with E = 1.500.
struct HcnIsomerSurface;

impl BandSurface for HcnIsomerSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_img = positions.nrows();
        gradients.fill(0.0);
        let l0 = 1.16;
        let r0 = 1.65;
        for i in 0..n_img {
            let row = positions.row(i);
            let d = [row[6] - row[3], row[7] - row[4], row[8] - row[5]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-24).sqrt();
            let u = [d[0] / l, d[1] / l, d[2] / l];
            let mid = [
                0.5 * (row[3] + row[6]),
                0.5 * (row[4] + row[7]),
                0.5 * (row[5] + row[8]),
            ];
            let v = [row[0] - mid[0], row[1] - mid[1], row[2] - mid[2]];
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-24).sqrt();
            let s = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];

            let dl = l - l0;
            let dr = r - r0;
            let ex = (-2.0 * s * s).exp();
            energies[i] = 20.0 * dl * dl + 8.0 * dr * dr + 1.5 * ex;

            let c_l = 40.0 * dl;
            let c_r = 16.0 * dr / r;
            let c_s = -6.0 * s * ex;

            for ax in 0..3 {
                let gv2 = c_r * v[ax];
                let d_s_d = (v[ax] - s * u[ax]) / l;
                gradients[[i, ax]] = gv2 + c_s * u[ax];
                gradients[[i, 3 + ax]] = -c_l * u[ax] - 0.5 * gv2 - 0.5 * c_s * u[ax] - c_s * d_s_d;
                gradients[[i, 6 + ax]] = c_l * u[ax] - 0.5 * gv2 - 0.5 * c_s * u[ax] + c_s * d_s_d;
            }
        }
        Ok(())
    }
}

/// Wales–Doye Lennard-Jones cluster surface backed directly by `rgpot-pair`'s C kernel.
struct LjClusterSurface;

impl BandSurface for LjClusterSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_img = positions.nrows();
        let n_dof = positions.ncols();
        gradients.fill(0.0);
        let mut grad_buf = vec![0.0; n_dof];
        for img in 0..n_img {
            let pos_vec: Vec<f64> = positions.row(img).iter().copied().collect();
            let mut e = 0.0;
            rgpot_pair::cluster_lj(&pos_vec, &mut e, &mut grad_buf);
            energies[img] = e;
            for c in 0..n_dof {
                gradients[[img, c]] = grad_buf[c];
            }
        }
        Ok(())
    }
}

/// Periodic Cu(100) Morse slab backed by `linkcell::pairs_within` (exact multi-image
/// periodic neighbor lists shared with `rgdesc` and `rgsaddle`).
struct PeriodicMorseSurface {
    cell: [f64; 3],
    d0: f64,
    alpha: f64,
    r0: f64,
    rcut: f64,
    n_frozen: usize,
}

impl BandSurface for PeriodicMorseSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_img = positions.nrows();
        let n_atoms = positions.ncols() / 3;
        gradients.fill(0.0);
        let rc2 = self.rcut * self.rcut;
        let exp_rc = (-self.alpha * (self.rcut - self.r0)).exp();
        let v_shift = self.d0 * (exp_rc * exp_rc - 2.0 * exp_rc);
        let lcell = linkcell::Cell::from_vectors(
            [self.cell[0], 0.0, 0.0],
            [0.0, self.cell[1], 0.0],
            [0.0, 0.0, self.cell[2]],
            [0.0, 0.0, 0.0],
        )
        .map_err(|e| SaddleError::Invalid(format!("linkcell box: {e}")))?;

        for img in 0..n_img {
            let row = positions.row(img);
            let pts: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [row[3 * a], row[3 * a + 1], row[3 * a + 2]])
                .collect();
            let pairs = linkcell::pairs_within(&pts, &lcell, self.rcut, None, None, true)
                .map_err(|e| SaddleError::Invalid(format!("linkcell pairs: {e}")))?;
            let mut e = 0.0;
            for pair in pairs {
                let r2 = pair.dist2;
                if r2 >= rc2 || r2 < 1e-8 || pair.i == pair.j {
                    continue;
                }
                let shift = lcell.lattice_shift(pair.shift[0], pair.shift[1], pair.shift[2]);
                // dr = r_i - (r_j + shift)
                let dx = pts[pair.i][0] - (pts[pair.j][0] + shift[0]);
                let dy = pts[pair.i][1] - (pts[pair.j][1] + shift[1]);
                let dz = pts[pair.i][2] - (pts[pair.j][2] + shift[2]);
                let r = r2.sqrt();
                let ex = (-self.alpha * (r - self.r0)).exp();
                let (sw, dsw_dr) = if r > self.rcut - 0.5 {
                    let u = (r - (self.rcut - 0.5)) / 0.5;
                    let sw = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
                    let dsw = -0.5 * std::f64::consts::PI / 0.5 * (std::f64::consts::PI * u).sin();
                    (sw, dsw)
                } else {
                    (1.0, 0.0)
                };
                let vm = self.d0 * (ex * ex - 2.0 * ex) - v_shift;
                let dvm_dr = -2.0 * self.d0 * self.alpha * (ex * ex - ex);
                e += sw * vm;
                let dv_dr = sw * dvm_dr + dsw_dr * vm;
                let fac = dv_dr / r;
                if pair.i >= self.n_frozen {
                    gradients[[img, 3 * pair.i]] += fac * dx;
                    gradients[[img, 3 * pair.i + 1]] += fac * dy;
                    gradients[[img, 3 * pair.i + 2]] += fac * dz;
                }
                if pair.j >= self.n_frozen {
                    gradients[[img, 3 * pair.j]] -= fac * dx;
                    gradients[[img, 3 * pair.j + 1]] -= fac * dy;
                    gradients[[img, 3 * pair.j + 2]] -= fac * dz;
                }
            }
            energies[img] = e;
        }
        Ok(())
    }
}

/// Adapts any `BandSurface` to `rgsaddle::minmode::PointSurface` for `rgmin`-backed
/// endpoint relaxation (`rgsaddle::relax`) and block-Lanczos Morse index certification
/// (`rgsaddle::saddle_index`), projecting out rigid translation/rotation modes via
/// `rgmin::RigidWorkspace` for free clusters and molecules.
struct BandPointSurface<'a> {
    inner: &'a dyn BandSurface,
    exclude_rigid: bool,
}

impl PointSurface for BandPointSurface<'_> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let ndof = x.len();
        let mut pos = Array2::<f64>::zeros((1, ndof));
        pos.row_mut(0).assign(&x);
        let mut e = Array1::<f64>::zeros(1);
        let mut g = Array2::<f64>::zeros((1, ndof));
        self.inner.eval(pos.view(), &mut e, &mut g)?;
        Ok((e[0], g.row(0).to_owned()))
    }

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        if !self.exclude_rigid {
            return Ok(Array2::zeros((0, x.len())));
        }
        let pos: Vec<f64> = x.iter().copied().collect();
        let mut ws = RigidWorkspace::new();
        let mut dummy = vec![0.0; pos.len()];
        let req = RigidRequest::cartesian(&pos, RigidMode::TranslationRotation);
        ws.project(&mut dummy, &req);
        let rank = ws.rank();
        let basis = ws.basis();
        let mut rows = Array2::<f64>::zeros((rank, pos.len()));
        for k in 0..rank {
            for j in 0..pos.len() {
                rows[[k, j]] = basis[k * pos.len() + j];
            }
        }
        Ok(rows)
    }
}

fn relax_endpoint(surface: &dyn BandSurface, start: &Array1<f64>, steps: usize, dt: f64) -> (Array1<f64>, f64) {
    relax_endpoint_tol(surface, start, steps, dt, 1e-6)
}

fn relax_endpoint_tol(
    surface: &dyn BandSurface,
    start: &Array1<f64>,
    steps: usize,
    dt: f64,
    tol: f64,
) -> (Array1<f64>, f64) {
    let pt = BandPointSurface {
        inner: surface,
        exclude_rigid: false,
    };
    let cfg = RelaxConfig::default()
        .with_method(Method::fire(FireKind::V2))
        .with_force_tol(tol)
        .with_max_steps(steps)
        .with_max_atom_move(0.05)
        .with_initial_step(dt);
    let unit_cell = [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]];
    match relax_to_tolerance(&pt, start.clone(), unit_cell, &cfg) {
        Ok(rel) => (rel.positions, rel.energy),
        Err(_) => {
            let lbfgs_cfg = RelaxConfig::default()
                .with_method(Method::lbfgs())
                .with_force_tol((tol * 10.0).max(1e-5))
                .with_max_steps(steps)
                .with_max_atom_move(0.05)
                .with_initial_step(dt);
            match relax_to_tolerance(&pt, start.clone(), unit_cell, &lbfgs_cfg) {
                Ok(rel) => (rel.positions, rel.energy),
                Err(_) => {
                    // For float32 MLIP surfaces (e.g., UMA-S-1.1), accept 5e-2 eV/A relaxation
                    // or keep the pre-relaxed IRC Baker endpoint if already at the PES basin.
                    let loose_cfg = RelaxConfig::default()
                        .with_method(Method::fire(FireKind::V2))
                        .with_force_tol(5e-2)
                        .with_max_steps(steps)
                        .with_max_atom_move(0.05)
                        .with_initial_step(dt);
                    if let Ok(rel) = relax_to_tolerance(&pt, start.clone(), unit_cell, &loose_cfg) {
                        return (rel.positions, rel.energy);
                    }
                    let mut e = Array1::<f64>::zeros(1);
                    let mut g = Array2::<f64>::zeros((1, start.len()));
                    let pos2 = start.clone().into_shape_with_order((1, start.len())).unwrap();
                    let _ = surface.eval(pos2.view(), &mut e, &mut g);
                    (start.clone(), e[0])
                }
            }
        }
    }
}

/// Certify the Morse saddle index and lowest Hessian curvature at the highest-energy
/// interior image via `rgsaddle::saddle_index` (block Lanczos) with Eckart rigid-mode
/// exclusion via `rgmin::RigidWorkspace` for free clusters/molecules.
fn certify_peak_saddle(
    surface: &dyn BandSurface,
    positions: ArrayView2<'_, f64>,
    energies: &[f64],
    fixed: &[bool],
    exclude_rigid: bool,
) -> (String, String) {
    let n_img = positions.nrows();
    if n_img < 3 {
        return ("NA".into(), "NaN".into());
    }
    let mut peak = 1usize;
    for i in 2..(n_img - 1) {
        if energies[i] > energies[peak] {
            peak = i;
        }
    }
    let pt = BandPointSurface {
        inner: surface,
        exclude_rigid: exclude_rigid && !fixed.iter().any(|&f| f),
    };
    let check = SaddleIndexCheck::default()
        .with_negative_tol(1e-2)
        .with_max_actions(60);
    match saddle_index(&check, &pt, positions.row(peak), None, None, fixed) {
        Ok(idx) => {
            let lam0 = idx
                .curvatures
                .first()
                .map(|v| format!("{v:.4e}"))
                .unwrap_or_else(|| "NaN".into());
            (idx.index.to_string(), lam0)
        }
        Err(_) => ("NA".into(), "NaN".into()),
    }
}

/// Verified Wales LJ7 minima:
/// - A: D5h pentagonal bipyramid (global minimum, E = -16.505384)
/// - B: C3v capped octahedron (second lowest minimum, E = -15.935043)
fn make_lj7_endpoints() -> (Array1<f64>, Array1<f64>) {
    let surf = LjClusterSurface;
    // D5h pentagonal bipyramid
    let mut d5h = Vec::with_capacity(21);
    let r_ring = 0.955;
    for k in 0..5 {
        let th = 2.0 * std::f64::consts::PI * (k as f64) / 5.0;
        d5h.extend_from_slice(&[r_ring * th.cos(), r_ring * th.sin(), 0.0]);
    }
    d5h.extend_from_slice(&[0.0, 0.0, 0.565]);
    d5h.extend_from_slice(&[0.0, 0.0, -0.565]);

    // C3v capped octahedron (regular octahedron of 6 atoms + 1 cap over the (+,+,+) face)
    let d = 1.122462 / std::f64::consts::SQRT_2; // edge = 2^(1/6)
    let c = d / 3.0 + (2.0 / 3.0_f64).sqrt() * 1.122462 / 3.0_f64.sqrt();
    let c3v = vec![
        d, 0.0, 0.0,
        0.0, d, 0.0,
        0.0, 0.0, d,
        -d, 0.0, 0.0,
        0.0, -d, 0.0,
        0.0, 0.0, -d,
        c, c, c,
    ];

    let (a, ea) = relax_endpoint(&surf, &Array1::from_vec(d5h), 2500, 0.008);
    let (b, eb) = relax_endpoint(&surf, &Array1::from_vec(c3v), 2500, 0.008);
    eprintln!("  [lj7 endpoints] E(D5h)={ea:.6}, E(C3v)={eb:.6}, dE={:.6}", eb - ea);
    assert!(
        (eb - ea).abs() > 0.4,
        "LJ7 endpoints collapsed into same basin: ea={ea}, eb={eb}"
    );
    (a, b)
}

fn make_cu100_hop_endpoints() -> (Array1<f64>, Array1<f64>, PeriodicMorseSurface, Cell, Vec<bool>) {
    let a = 3.615;
    let lx = 2.0 * a;
    let ly = 2.0 * a;
    let lz = 18.0;
    let mut base = Vec::new();
    for layer in 0..4 {
        let z = (layer as f64) * 0.5 * a;
        for ix in 0..2 {
            for iy in 0..2 {
                if layer % 2 == 0 {
                    // FCC(100) A-layer: (0, 0) and (a/2, a/2)
                    base.push([(ix as f64) * a, (iy as f64) * a, z]);
                    base.push([(ix as f64 + 0.5) * a, (iy as f64 + 0.5) * a, z]);
                } else {
                    // FCC(100) B-layer: (a/2, 0) and (0, a/2)
                    base.push([(ix as f64 + 0.5) * a, (iy as f64) * a, z]);
                    base.push([(ix as f64) * a, (iy as f64 + 0.5) * a, z]);
                }
            }
        }
    }
    let mut p0 = Vec::with_capacity((base.len() + 1) * 3);
    let mut p1 = Vec::with_capacity((base.len() + 1) * 3);
    for c in &base {
        p0.extend_from_slice(c);
        p1.extend_from_slice(c);
    }
    // Adatom in neighboring 4-fold hollow sites above B-layer 3: (0.5a, 0.5a) -> (1.0a, 1.0a)
    p0.extend_from_slice(&[0.5 * a, 0.5 * a, 2.0 * a]);
    p1.extend_from_slice(&[1.0 * a, 1.0 * a, 2.0 * a]);

    let surf = PeriodicMorseSurface {
        cell: [lx, ly, lz],
        d0: 0.3429,
        alpha: 1.3588,
        r0: 2.556,
        rcut: 5.5,
        n_frozen: 16,
    };
    let (a0, ea) = relax_endpoint(&surf, &Array1::from_vec(p0), 2500, 0.02);
    let (b0, eb) = relax_endpoint(&surf, &Array1::from_vec(p1), 2500, 0.02);
    eprintln!("  [cu100_hop endpoints] E_a={ea:.6}, E_b={eb:.6}");
    let cell = Cell([[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]]);
    let n_atoms = a0.len() / 3;
    let frozen: Vec<bool> = (0..n_atoms).map(|i| i < surf.n_frozen).collect();
    (a0, b0, surf, cell, frozen)
}

/// Write a converged band to a canonical `.con` file via `readcon-core` (`rgsaddle::io::write_band`)
/// and verify round-trip coordinate fidelity via `rgsaddle::io::frames_from_con`.
fn save_and_verify_con(
    path: &Path,
    symbols: &[&str],
    masses: &[f64],
    cell: Option<Cell>,
    positions: ArrayView2<'_, f64>,
    energies: &[f64],
    gradients: ArrayView2<'_, f64>,
) -> Result<f64, Box<dyn Error>> {
    let min_cell = cell.and_then(|c| c.as_minimage());
    let species = ConSpecies {
        symbols,
        masses,
        cell: min_cell.as_ref(),
    };
    let n_img = positions.nrows();
    let forces_rows: Vec<Vec<f64>> = (0..n_img)
        .map(|i| gradients.row(i).iter().map(|&g| -g).collect())
        .collect();
    let pos_rows: Vec<Vec<f64>> = (0..n_img)
        .map(|i| positions.row(i).to_vec())
        .collect();
    let images: Vec<ConImage<'_>> = (0..n_img)
        .map(|i| ConImage {
            positions: &pos_rows[i],
            energy: Some(energies[i]),
            forces: Some(&forces_rows[i]),
            neb_bead: Some(i as u64),
        })
        .collect();
    write_band(path, &species, &images)?;

    // Verify lossless round-trip through readcon-core
    let reloaded = frames_from_con(path)?;
    assert_eq!(reloaded.len(), n_img, "readcon frame count mismatch");
    let mut max_diff = 0.0_f64;
    for (i, frame) in reloaded.iter().enumerate() {
        for (a, b) in frame.positions.iter().zip(pos_rows[i].iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    Ok(max_diff)
}

#[allow(clippy::too_many_arguments)]
fn record_cartesian_neb(
    w: &mut File,
    con_dir: &Path,
    con_checks: &mut Vec<serde_json::Value>,
    system: &str,
    method_label: &str,
    init_kind: &str,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    symbols: &[&str],
    masses: &[f64],
    cell: Option<Cell>,
    frozen_atoms: Option<&[bool]>,
    kabsch: bool,
    certify: bool,
    force_tol: f64,
    max_steps: usize,
) -> Result<(), Box<dyn Error>> {
    let counter = CountingSurface::new(RefSurface(surface));
    let mut cfg = BandConfig::default()
        .with_max_move(0.08)
        .with_min_mode(None)
        .with_force_tol(force_tol)
        .with_remove_rotation_and_translation(kabsch);
    if let Some(c) = cell {
        cfg = cfg.with_cell(c);
    }
    if let Some(fa) = frozen_atoms {
        cfg = cfg.with_fixed_atoms(fa.to_vec());
    }
    let t0 = Instant::now();
    let mut sess = match BandSession::new(cfg, init.clone()) {
        Ok(s) => s,
        Err(e) => {
            writeln!(
                w,
                "{system},{method_label},lbfgs,{init_kind},none,false,true,0.0,false,0,0,NaN,NaN,0.00,err_init,NA,NaN"
            )?;
            eprintln!("  [{method_label} {system}] init err: {e}");
            return Ok(());
        }
    };
    let mut steps = 0usize;
    let mut converged = false;
    let mut max_force = f64::NAN;
    let mut status = "ok";
    for _ in 0..max_steps {
        match sess.step(&counter) {
            Ok(rep) => {
                steps = rep.iteration;
                max_force = rep.max_force;
                if rep.status == BandStatus::Converged {
                    converged = true;
                    break;
                }
            }
            Err(e) => {
                eprintln!("  [{method_label} {system}] step err: {e}");
                status = "err_step";
                break;
            }
        }
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut energies = Array1::<f64>::zeros(init.nrows());
    let mut grads = Array2::<f64>::zeros(init.raw_dim());
    surface.eval(sess.positions(), &mut energies, &mut grads)?;
    let e0 = energies[0];
    let peak = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let barrier = peak - e0;

    let (sidx, lam0) = if converged && certify {
        certify_peak_saddle(
            surface,
            sess.positions(),
            energies.as_slice().unwrap(),
            frozen_atoms.unwrap_or(&[]),
            cell.is_none(),
        )
    } else {
        ("NA".into(), "NaN".into())
    };

    let con_path = con_dir.join(format!("{system}_{method_label}_{init_kind}.con"));
    let rt_err = save_and_verify_con(
        &con_path,
        symbols,
        masses,
        cell,
        sess.positions(),
        energies.as_slice().unwrap(),
        grads.view(),
    )?;
    con_checks.push(serde_json::json!({
        "file": con_path.file_name().unwrap().to_string_lossy(),
        "frames": init.nrows(),
        "max_roundtrip_coord_err": rt_err,
    }));

    writeln!(
        w,
        "{system},{method_label},lbfgs,{init_kind},none,false,true,0.0,{converged},{steps},{},{max_force:.4e},{barrier:.6},{wall_ms:.2},{status},{sidx},{lam0}",
        counter.calls()
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_descriptor_neb(
    w: &mut File,
    con_dir: &Path,
    con_checks: &mut Vec<serde_json::Value>,
    system: &str,
    opt_name: &str,
    lbfgs_history: usize,
    desc_name: &str,
    desc: Arc<dyn Descriptor>,
    init_kind: &str,
    init_chart: Option<Arc<dyn Descriptor>>,
    manifold_proj: bool,
    ew_springs: bool,
    damping: f64,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    symbols: &[&str],
    masses: &[f64],
    z: Option<Vec<u32>>,
    cell: Option<Cell>,
    frozen_atoms: Option<&[bool]>,
    certify: bool,
    force_tol: f64,
    max_steps: usize,
    remove_translation: bool,
) -> Result<(), Box<dyn Error>> {
    let metric = DescriptorMetricConfig {
        damping,
        manifold_tangent_projection: manifold_proj,
        energy_weighted_springs: ew_springs,
        climbing_image: true,
        ci_trigger_force: 1.0,
        force_tol,
        max_move: 0.08,
        step_size: 0.03,
        remove_translation,
        ..Default::default()
    };
    let t0 = Instant::now();
    let n_atoms = init.ncols() / 3;
    let start_path = if let Some(chart_desc) = init_chart {
        match DescriptorChart::new(chart_desc, n_atoms, z.clone(), cell).and_then(|chart| {
            let gcfg = GeodesicConfig::default()
                .with_max_sweeps(6)
                .with_max_iterations(20)
                .with_max_images(init.nrows())
                .with_bound_samples(4);
            geodesic_path(init.view(), &chart, &gcfg).map(|(gp, _)| gp)
        }) {
            Ok(gp) => gp,
            Err(e) => {
                writeln!(
                    w,
                    "{system},descriptor_cineb,{opt_name},{init_kind},{desc_name},{manifold_proj},{ew_springs},{damping:.1e},false,0,0,NaN,NaN,{:.2},err_geodesic,NA,NaN",
                    t0.elapsed().as_secs_f64() * 1e3
                )?;
                eprintln!("  [descriptor {system}/{desc_name}] geodesic err: {e}");
                return Ok(());
            }
        }
    } else {
        init.clone()
    };

    let counter = CountingSurface::new(RefSurface(surface));
    let mut sess = match DescriptorBandSession::new(desc, metric, start_path, z, cell) {
        Ok(s) => s.with_lbfgs_history(lbfgs_history).with_scale_normalized_damping(true),
        Err(e) => {
            writeln!(
                w,
                "{system},descriptor_cineb,{opt_name},{init_kind},{desc_name},{manifold_proj},{ew_springs},{damping:.1e},false,0,0,NaN,NaN,{:.2},err_init,NA,NaN",
                t0.elapsed().as_secs_f64() * 1e3
            )?;
            eprintln!("  [descriptor {system}/{desc_name}] init err: {e}");
            return Ok(());
        }
    };
    if let Some(fa) = frozen_atoms {
        sess = sess.with_frozen_atoms(fa)?;
    }

    match sess.run(&counter, max_steps) {
        Ok(rep) => {
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let e0 = rep.energies[0];
            let peak = rep.energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let barrier = peak - e0;

            let mut energies = Array1::<f64>::zeros(init.nrows());
            let mut grads = Array2::<f64>::zeros(init.raw_dim());
            surface.eval(sess.positions(), &mut energies, &mut grads)?;

            let (sidx, lam0) = if rep.converged && certify {
                certify_peak_saddle(
                    surface,
                    sess.positions(),
                    energies.as_slice().unwrap(),
                    frozen_atoms.unwrap_or(&[]),
                    cell.is_none() && remove_translation,
                )
            } else {
                ("NA".into(), "NaN".into())
            };

            let con_path = con_dir.join(format!(
                "{system}_{desc_name}_{opt_name}_{init_kind}{}.con",
                if manifold_proj { "" } else { "_noproj" }
            ));
            let rt_err = save_and_verify_con(
                &con_path,
                symbols,
                masses,
                cell,
                sess.positions(),
                energies.as_slice().unwrap(),
                grads.view(),
            )?;
            con_checks.push(serde_json::json!({
                "file": con_path.file_name().unwrap().to_string_lossy(),
                "frames": init.nrows(),
                "max_roundtrip_coord_err": rt_err,
            }));

            writeln!(
                w,
                "{system},descriptor_cineb,{opt_name},{init_kind},{desc_name},{manifold_proj},{ew_springs},{damping:.1e},{},{},{},{:.4e},{barrier:.6},{wall_ms:.2},ok,{sidx},{lam0}",
                rep.converged,
                rep.steps,
                counter.calls(),
                rep.max_force
            )?;
        }
        Err(e) => {
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("  [descriptor {system}/{desc_name}] run err: {e}");
            writeln!(
                w,
                "{system},descriptor_cineb,{opt_name},{init_kind},{desc_name},{manifold_proj},{ew_springs},{damping:.1e},false,0,{},NaN,NaN,{wall_ms:.2},err_run,NA,NaN",
                counter.calls()
            )?;
        }
    }
    Ok(())
}

fn run_neb_comparison(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let csv_dir = results_dir.join("csv");
    let con_dir = results_dir.join("paths");
    let checks_dir = results_dir.join("checks");
    fs::create_dir_all(&con_dir)?;
    fs::create_dir_all(&checks_dir)?;

    let mut w = File::create(csv_dir.join("neb_comparison.csv"))?;
    writeln!(
        w,
        "system,method,optimizer,init_kind,descriptor,manifold_proj,ew_springs,damping,converged,steps,force_calls,max_force,barrier,wall_ms,status,saddle_index,lambda0"
    )?;
    let mut con_checks: Vec<serde_json::Value> = Vec::new();

    // ------------------------------------------------------------------
    // 3a. HCN <-> HNC (exact relaxed endpoints, saddle E = 1.500)
    // ------------------------------------------------------------------
    let hcn_surf = HcnIsomerSurface;
    let (hcn_a, _) = relax_endpoint(&hcn_surf, &Array1::from_vec(vec![-1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16, 0.0, 0.0]), 600, 0.01);
    let (hcn_b, _) = relax_endpoint(&hcn_surf, &Array1::from_vec(vec![2.23, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16, 0.0, 0.0]), 600, 0.01);
    let n_img = 7usize;
    let mut hcn_init = Array2::<f64>::zeros((n_img, 9));
    hcn_init.row_mut(0).assign(&hcn_a);
    hcn_init.row_mut(n_img - 1).assign(&hcn_b);
    for i in 1..(n_img - 1) {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        hcn_init[[i, 0]] = 0.58 + 1.65 * theta.cos();
        hcn_init[[i, 1]] = 1.65 * theta.sin() + 0.35 * theta.sin().powi(2);
        hcn_init[[i, 6]] = 1.16;
    }
    let hcn_sym = ["H", "C", "N"];
    let hcn_mass = [1.008, 12.011, 14.007];
    let hcn_z = Some(vec![1u32, 6, 7]);

    record_cartesian_neb(
        &mut w, &con_dir, &mut con_checks, "hcn", "cartesian_cineb", "arc", &hcn_surf, &hcn_init,
        &hcn_sym, &hcn_mass, None, None, false, true, 5e-3, 1200,
    )?;

    let hcn_morse: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);
    let hcn_descs: Vec<(&str, Arc<dyn Descriptor>)> = vec![
        (
            "soap",
            Arc::new(SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 3,
                max_angular: 2,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?),
        ),
        (
            "ace",
            Arc::new(AceDescriptor::new(AceConfig {
                cutoff: 5.0,
                max_radial: 3,
                max_angular: 2,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?),
        ),
        ("morse_pair", Arc::clone(&hcn_morse)),
        (
            "inv_dist",
            Arc::new(InverseDistanceDescriptor::new(InverseDistanceConfig::default())),
        ),
    ];

    for (dname, desc) in &hcn_descs {
        for &(opt_name, hist) in &[("lbfgs", 10usize), ("fire", 0usize)] {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, "hcn", opt_name, hist, dname, Arc::clone(desc),
                "arc", None, true, true, 1e-3, &hcn_surf, &hcn_init, &hcn_sym, &hcn_mass,
                hcn_z.clone(), None, None, true, 5e-3, 1200, true,
            )?;
        }
        if *dname == "soap" || *dname == "ace" {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, "hcn", "lbfgs", 10, dname, Arc::clone(desc),
                "morse_geo", Some(Arc::clone(&hcn_morse)), true, true, 1e-3, &hcn_surf, &hcn_init,
                &hcn_sym, &hcn_mass, hcn_z.clone(), None, None, true, 5e-3, 1200, true,
            )?;
        }
    }

    // ------------------------------------------------------------------
    // 3b. Wales LJ7 (D5h -> C3v via rgpot-pair): clean, 15 deg, 45 deg
    //     + Kabsch-aligned Cartesian + rgsaddle IDPP + Morse-geodesic
    // ------------------------------------------------------------------
    let lj_surf = LjClusterSurface;
    let (lj_a, lj_b) = make_lj7_endpoints();
    let lj_sym = ["Ar"; 7];
    let lj_mass = [39.948; 7];
    let lj_z = Some(vec![18u32; 7]);

    let lj_soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.30,
        species_vocab: vec![18],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let lj_soap_mean: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.30,
        species_vocab: vec![18],
        aggregation: Aggregation::SystemMean,
        ..Default::default()
    })?);
    let lj_ace: Arc<dyn Descriptor> = Arc::new(AceDescriptor::new(AceConfig {
        cutoff: 3.5,
        max_radial: 3,
        max_angular: 3,
        gaussian_width: 0.30,
        species_vocab: vec![18],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let lj_morse: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for &(tag, deg) in &[("lj7_clean", 0.0_f64), ("lj7_rot15", 15.0_f64), ("lj7_rot45", 45.0_f64)] {
        let mut b_rot = lj_b.clone();
        let th = deg.to_radians();
        let (ct, st) = (th.cos(), th.sin());
        for a in 0..7 {
            let x = lj_b[3 * a];
            let y = lj_b[3 * a + 1];
            b_rot[3 * a] = ct * x - st * y;
            b_rot[3 * a + 1] = st * x + ct * y;
        }
        let init = linear_path(lj_a.view(), b_rot.view(), 9, None)?;
        record_cartesian_neb(
            &mut w, &con_dir, &mut con_checks, tag, "cartesian_cineb", "linear", &lj_surf, &init,
            &lj_sym, &lj_mass, None, None, false, true, 2e-2, 1200,
        )?;
        if deg > 0.0 {
            record_cartesian_neb(
                &mut w, &con_dir, &mut con_checks, tag, "cartesian_kabsch", "linear", &lj_surf, &init,
                &lj_sym, &lj_mass, None, None, true, true, 2e-2, 1200,
            )?;
        }
        for (dname, desc) in [("soap", &lj_soap), ("ace", &lj_ace), ("morse_pair", &lj_morse)] {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, dname, Arc::clone(desc),
                "linear", None, true, true, 1e-3, &lj_surf, &init, &lj_sym, &lj_mass,
                lj_z.clone(), None, None, true, 2e-2, 1200, true,
            )?;
        }
        if deg == 0.0 {
            // Pooling ablation: permutation-pooled SystemMean SOAP vs per-atom E(3) SOAP
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, "soap_mean", Arc::clone(&lj_soap_mean),
                "linear", None, true, true, 1e-3, &lj_surf, &init, &lj_sym, &lj_mass,
                lj_z.clone(), None, None, true, 2e-2, 1200, true,
            )?;
            if let Ok(idpp_init) = idpp_path(lj_a.view(), b_rot.view(), 9, None, &IdppConfig::default()) {
                record_cartesian_neb(
                    &mut w, &con_dir, &mut con_checks, tag, "cartesian_cineb", "idpp", &lj_surf, &idpp_init,
                    &lj_sym, &lj_mass, None, None, false, true, 2e-2, 1200,
                )?;
                record_descriptor_neb(
                    &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, "soap", Arc::clone(&lj_soap),
                    "idpp", None, true, true, 1e-3, &lj_surf, &idpp_init, &lj_sym, &lj_mass,
                    lj_z.clone(), None, None, true, 2e-2, 1200, true,
                )?;
            }
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, "soap", Arc::clone(&lj_soap),
                "morse_geo", Some(Arc::clone(&lj_morse)), true, true, 1e-3, &lj_surf, &init,
                &lj_sym, &lj_mass, lj_z.clone(), None, None, true, 2e-2, 1200, true,
            )?;
        }
    }

    // ------------------------------------------------------------------
    // 3c. Periodic FCC Cu(100) slab hop (linkcell PBC + 16 frozen atoms)
    // ------------------------------------------------------------------
    let (cu_a, cu_b, cu_surf, cu_cell, cu_frozen) = make_cu100_hop_endpoints();
    let cu_min = cu_cell.as_minimage();
    let cu_init = linear_path(cu_a.view(), cu_b.view(), 7, cu_min.as_ref())?;
    let n_cu = cu_a.len() / 3;
    let cu_sym = vec!["Cu"; n_cu];
    let cu_mass = vec![63.546; n_cu];
    let cu_z = Some(vec![29u32; n_cu]);

    record_cartesian_neb(
        &mut w, &con_dir, &mut con_checks, "cu100_hop", "cartesian_cineb", "linear", &cu_surf, &cu_init,
        &cu_sym, &cu_mass, Some(cu_cell), Some(&cu_frozen), false, true, 2e-2, 800,
    )?;

    let cu_soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 4.5,
        max_radial: 3,
        max_angular: 3,
        gaussian_width: 0.40,
        species_vocab: vec![29],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let cu_morse: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for (dname, desc) in [("soap", &cu_soap), ("morse_pair", &cu_morse)] {
        for &(opt_name, hist) in &[("lbfgs", 10usize), ("fire", 0usize)] {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, "cu100_hop", opt_name, hist, dname,
                Arc::clone(desc), "linear", None, true, true, 1e-3, &cu_surf, &cu_init,
                &cu_sym, &cu_mass, cu_z.clone(), Some(cu_cell), Some(&cu_frozen), true, 2e-2, 800, false,
            )?;
        }
    }

    let worst_rt = con_checks
        .iter()
        .filter_map(|v| v["max_roundtrip_coord_err"].as_f64())
        .fold(0.0_f64, f64::max);
    let rt_summary = serde_json::json!({
        "n_con_files": con_checks.len(),
        "worst_roundtrip_coord_err": worst_rt,
        "files": con_checks,
    });
    fs::write(
        checks_dir.join("readcon_roundtrip.json"),
        serde_json::to_string_pretty(&rt_summary)? + "\n",
    )?;
    Ok(())
}

// ============================================================================
// Stage 4: gpridge sparse SOAP environments scaling (`SparseAtomEnvironments`)
// ============================================================================

fn run_gpridge_sparse_soap(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("gpridge_sparse_soap.csv"))?;
    writeln!(
        w,
        "n_atoms,n_moving,active_frac,d_atom,dense_jac_ms,sparse_env_ms,speedup,dense_entries,sparse_entries,sparsity_ratio"
    )?;

    let soap = SoapDescriptor::new(SoapConfig {
        cutoff: 4.5,
        max_radial: 4,
        max_angular: 4,
        gaussian_width: 0.4,
        species_vocab: vec![29],
        ..Default::default()
    })?;

    for &(nx, ny, nz) in &[(2usize, 2usize, 1usize), (2, 2, 2), (3, 3, 2), (3, 3, 3), (4, 4, 3)] {
        let (coords, cell) = make_fcc_supercell(nx, ny, nz, 3.615, 0.08);
        let n = coords.len();
        let z = vec![29u32; n];
        for &frac in &[0.125_f64, 0.25, 0.5, 1.0] {
            let n_mov = ((n as f64 * frac).round() as usize).clamp(1, n);
            let mut moving = vec![false; n];
            for item in moving.iter_mut().take(n_mov) {
                *item = true;
            }
            let sys_dense = SystemView::new(&coords, Some(&z), cell, Some(&moving))?;
            let d = soap.dim_for_system(&sys_dense)?;
            let mut val = vec![0.0; d];
            let mut jac = Array2::<f64>::zeros((d, 3 * n_mov));

            // Warmup
            soap.eval_with_jacobian(&sys_dense, &mut val, &mut jac.view_mut())?;
            let sp0 = soap.eval_sparse_environments(&sys_dense)?;
            let d_atom = sp0.features.ncols();

            let reps = if n <= 32 { 15 } else if n <= 108 { 6 } else { 3 };
            let t0 = Instant::now();
            for _ in 0..reps {
                soap.eval_with_jacobian(&sys_dense, &mut val, &mut jac.view_mut())?;
            }
            let dense_ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let t1 = Instant::now();
            let mut sparse_entries = 0usize;
            for _ in 0..reps {
                let sp = soap.eval_sparse_environments(&sys_dense)?;
                sparse_entries = sp.jacobian_blocks.iter().map(|b| b.len()).sum();
            }
            let sparse_ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);

            let dense_entries = n * 3 * n_mov * d_atom;
            let sparsity_ratio = (sparse_entries as f64) / (dense_entries.max(1) as f64);

            writeln!(
                w,
                "{n},{n_mov},{frac:.3},{d_atom},{dense_ms:.4},{sparse_ms:.4},{:.3},{dense_entries},{sparse_entries},{sparsity_ratio:.4}",
                dense_ms / sparse_ms.max(1e-9)
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// Stage 5: Real GFN2-xTB quantum chemistry (otool_xtb 6.7.1) via readcon .con
// ============================================================================

const HA_TO_EV: f64 = 27.211_386_245_988;
const HA_PER_BOHR_TO_EV_PER_ANG: f64 = 51.422_067_476_326;

struct XtbSurface {
    xtb_bin: PathBuf,
    symbols: Vec<String>,
    work_root: PathBuf,
    eval_seq: AtomicUsize,
}

impl XtbSurface {
    fn new(xtb_bin: PathBuf, symbols: &[&str], work_root: PathBuf) -> Result<Self, Box<dyn Error>> {
        fs::create_dir_all(&work_root)?;
        Ok(Self {
            xtb_bin,
            symbols: symbols.iter().map(|s| s.to_string()).collect(),
            work_root,
            eval_seq: AtomicUsize::new(0),
        })
    }

    fn eval_one(&self, coords: &[f64]) -> Result<(f64, Vec<f64>), SaddleError> {
        let n = self.symbols.len();
        let id = self.eval_seq.fetch_add(1, Ordering::Relaxed);
        let dir = self.work_root.join(format!("e_{id}"));
        fs::create_dir_all(&dir).map_err(|e| SaddleError::Surface(e.to_string()))?;
        let xyz_path = dir.join("mol.xyz");
        {
            let mut f = File::create(&xyz_path).map_err(|e| SaddleError::Surface(e.to_string()))?;
            writeln!(f, "{n}\nrgdesc-neb xtb").map_err(|e| SaddleError::Surface(e.to_string()))?;
            for a in 0..n {
                writeln!(
                    f,
                    "{} {:.10} {:.10} {:.10}",
                    self.symbols[a],
                    coords[3 * a],
                    coords[3 * a + 1],
                    coords[3 * a + 2]
                )
                .map_err(|e| SaddleError::Surface(e.to_string()))?;
            }
        }
        let status = std::process::Command::new(&self.xtb_bin)
            .arg("mol.xyz")
            .arg("--grad")
            .arg("--gfn")
            .arg("2")
            .arg("--chrg")
            .arg("0")
            .arg("--uhf")
            .arg("0")
            .current_dir(&dir)
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| SaddleError::Surface(format!("spawn xtb failed: {e}")))?;
        if !status.success() {
            let _ = fs::remove_dir_all(&dir);
            return Err(SaddleError::Surface(format!("xtb exited with {status}")));
        }
        let grad_txt = fs::read_to_string(dir.join("gradient"))
            .map_err(|e| SaddleError::Surface(format!("missing xtb gradient: {e}")))?;
        let _ = fs::remove_dir_all(&dir);

        let lines: Vec<&str> = grad_txt.lines().collect();
        // Turbomole gradient format:
        // line 0: $grad
        // line 1: cycle = 1 SCF energy = -XX.XXXX |dE/dxyz| = ...
        // next n lines: x y z sym (bohr)
        // next n lines: gx gy gz (Ha/bohr, Fortran D exponent)
        let energy_ha: f64 = lines
            .get(1)
            .and_then(|l| l.split("energy =").nth(1))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|tok| tok.replace('D', "E").parse::<f64>().ok())
            .ok_or_else(|| SaddleError::Surface("failed to parse xtb energy".into()))?;

        let mut grad = Vec::with_capacity(3 * n);
        for line in lines.iter().skip(2 + n).take(n) {
            for tok in line.split_whitespace().take(3) {
                let g_ha_bohr = tok
                    .replace('D', "E")
                    .parse::<f64>()
                    .map_err(|e| SaddleError::Surface(format!("bad grad float: {e}")))?;
                grad.push(g_ha_bohr * HA_PER_BOHR_TO_EV_PER_ANG);
            }
        }
        if grad.len() != 3 * n {
            return Err(SaddleError::Surface("incomplete xtb gradient block".into()));
        }
        Ok((energy_ha * HA_TO_EV, grad))
    }
}

impl BandSurface for XtbSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for i in 0..positions.nrows() {
            let row = positions.row(i).to_vec();
            let (e, g) = self.eval_one(&row)?;
            energies[i] = e;
            for c in 0..g.len() {
                gradients[[i, c]] = g[c];
            }
        }
        Ok(())
    }
}

fn rotate_flat_z(x: &Array1<f64>, deg: f64) -> Array1<f64> {
    let mut out = x.clone();
    let th = deg.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    for a in 0..(x.len() / 3) {
        let px = x[3 * a];
        let py = x[3 * a + 1];
        out[3 * a] = ct * px - st * py;
        out[3 * a + 1] = st * px + ct * py;
    }
    out
}

fn run_xtb_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let xtb_bin = std::env::var("XTB_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/hpchome/rog32/opt/orca-6.1.0/otool_xtb"));
    if !xtb_bin.exists() {
        return Err(format!("XTB binary not found at {}", xtb_bin.display()).into());
    }
    let csv_dir = results_dir.join("csv");
    let con_dir = results_dir.join("paths");
    fs::create_dir_all(&csv_dir)?;
    fs::create_dir_all(&con_dir)?;

    let mut w = File::create(csv_dir.join("xtb_neb.csv"))?;
    writeln!(
        w,
        "system,method,optimizer,init_kind,descriptor,manifold_proj,ew_springs,damping,converged,steps,force_calls,max_force,barrier,wall_ms,status,saddle_index,lambda0"
    )?;
    let mut con_checks: Vec<serde_json::Value> = Vec::new();
    let scratch = std::env::temp_dir().join("rgdesc_xtb_work");

    // ------------------------------------------------------------------
    // 5a. GFN2-xTB HCN <-> HNC (clean + 30 deg rotated product)
    // ------------------------------------------------------------------
    let hcn_sym = ["H", "C", "N"];
    let hcn_mass = [1.008, 12.011, 14.007];
    let hcn_z = Some(vec![1u32, 6, 7]);
    let xtb_hcn = XtbSurface::new(xtb_bin.clone(), &hcn_sym, scratch.join("hcn"))?;
    let (hcn_a, ea) = relax_endpoint(
        &xtb_hcn,
        &Array1::from_vec(vec![-1.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0]),
        200,
        0.02,
    );
    let (hcn_b, eb) = relax_endpoint(
        &xtb_hcn,
        &Array1::from_vec(vec![2.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0]),
        200,
        0.02,
    );
    eprintln!("  [xtb hcn] E(HCN)={ea:.4} eV, E(HNC)={eb:.4} eV, dE={:.4} eV", eb - ea);

    let soap_hcn: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 5.0,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.35,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let ace_hcn: Arc<dyn Descriptor> = Arc::new(AceDescriptor::new(AceConfig {
        cutoff: 5.0,
        max_radial: 3,
        max_angular: 3,
        gaussian_width: 0.35,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let morse_hcn: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for &(tag, deg) in &[("xtb_hcn", 0.0_f64), ("xtb_hcn_rot30", 30.0_f64)] {
        let b_use = if deg == 0.0 { hcn_b.clone() } else { rotate_flat_z(&hcn_b, deg) };
        let mut init = linear_path(hcn_a.view(), b_use.view(), 7, None)?;
        // Lift H out of linear C-N collision by +0.9 A in +y along interior images
        for i in 1..6 {
            let s = (i as f64) / 6.0;
            init[[i, 1]] += 0.9 * (std::f64::consts::PI * s).sin();
        }
        record_cartesian_neb(
            &mut w, &con_dir, &mut con_checks, tag, "cartesian_cineb", "arc", &xtb_hcn, &init,
            &hcn_sym, &hcn_mass, None, None, false, true, 2e-2, 250,
        )?;
        if deg > 0.0 {
            record_cartesian_neb(
                &mut w, &con_dir, &mut con_checks, tag, "cartesian_kabsch", "arc", &xtb_hcn, &init,
                &hcn_sym, &hcn_mass, None, None, true, true, 2e-2, 250,
            )?;
        }
        for (dname, desc) in [("soap", &soap_hcn), ("ace", &ace_hcn), ("morse_pair", &morse_hcn)] {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, dname, Arc::clone(desc),
                "arc", None, true, true, 1e-3, &xtb_hcn, &init, &hcn_sym, &hcn_mass,
                hcn_z.clone(), None, None, true, 2e-2, 250, true,
            )?;
        }
    }

    // ------------------------------------------------------------------
    // 5b. GFN2-xTB Vinyl Alcohol (CH2=CHOH) <-> Acetaldehyde (CH3CHO)
    //     (7 atoms: C1, C2, O, H_a, H_b, H_c, H_transfer)
    // ------------------------------------------------------------------
    let va_sym = ["C", "C", "O", "H", "H", "H", "H"];
    let va_mass = [12.011, 12.011, 15.999, 1.008, 1.008, 1.008, 1.008];
    let va_z = Some(vec![6u32, 6, 8, 1, 1, 1, 1]);
    let xtb_va = XtbSurface::new(xtb_bin, &va_sym, scratch.join("vinyl_alcohol"))?;

    // Vinyl alcohol CH2=CH-OH (atom 6 is OH proton)
    let va_guess = Array1::from_vec(vec![
        -0.66, 0.00, 0.00, // C1 (CH2)
         0.67, 0.00, 0.00, // C2 (CH)
         1.38, 1.18, 0.00, // O
        -1.22, 0.93, 0.00, // H on C1
        -1.22,-0.93, 0.00, // H on C1
         1.25,-0.92, 0.00, // H on C2
         0.75, 1.93, 0.00, // H_transfer (on O)
    ]);
    // Acetaldehyde CH3-CH=O (atom 6 transferred to C1)
    let aa_guess = Array1::from_vec(vec![
        -0.75, 0.00, 0.00, // C1 (CH3)
         0.74, 0.00, 0.00, // C2 (CH=O)
         1.38, 1.05, 0.00, // O
        -1.15, 0.50, 0.89, // H on C1
        -1.15,-0.98, 0.00, // H on C1
         1.26,-0.96, 0.00, // H on C2
        -1.15, 0.50,-0.89, // H_transfer (on C1)
    ]);
    let (va_a, eva) = relax_endpoint(&xtb_va, &va_guess, 250, 0.02);
    let (va_b, eaa) = relax_endpoint(&xtb_va, &aa_guess, 250, 0.02);
    eprintln!("  [xtb vinyl_alcohol] E(VA)={eva:.4} eV, E(AA)={eaa:.4} eV, dE={:.4} eV", eaa - eva);

    let soap_va: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 5.0,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.35,
        species_vocab: vec![1, 6, 8],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?);
    let morse_va: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for &(tag, deg) in &[("xtb_vinyl_alcohol", 0.0_f64), ("xtb_vinyl_alcohol_rot30", 30.0_f64)] {
        let b_use = if deg == 0.0 { va_b.clone() } else { rotate_flat_z(&va_b, deg) };
        let init = linear_path(va_a.view(), b_use.view(), 7, None)?;
        record_cartesian_neb(
            &mut w, &con_dir, &mut con_checks, tag, "cartesian_cineb", "linear", &xtb_va, &init,
            &va_sym, &va_mass, None, None, false, true, 5e-2, 250,
        )?;
        if deg > 0.0 {
            record_cartesian_neb(
                &mut w, &con_dir, &mut con_checks, tag, "cartesian_kabsch", "linear", &xtb_va, &init,
                &va_sym, &va_mass, None, None, true, true, 5e-2, 250,
            )?;
        }
        for (dname, desc) in [("soap", &soap_va), ("morse_pair", &morse_va)] {
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, dname, Arc::clone(desc),
                "linear", None, true, true, 1e-3, &xtb_va, &init, &va_sym, &va_mass,
                va_z.clone(), None, None, true, 5e-2, 250, true,
            )?;
        }
        if deg == 0.0
            && let Ok(idpp_init) = idpp_path(va_a.view(), b_use.view(), 7, None, &IdppConfig::default())
        {
            record_cartesian_neb(
                &mut w, &con_dir, &mut con_checks, tag, "cartesian_cineb", "idpp", &xtb_va, &idpp_init,
                &va_sym, &va_mass, None, None, false, true, 5e-2, 250,
            )?;
            record_descriptor_neb(
                &mut w, &con_dir, &mut con_checks, tag, "lbfgs", 10, "soap", Arc::clone(&soap_va),
                "idpp", None, true, true, 1e-3, &xtb_va, &idpp_init, &va_sym, &va_mass,
                va_z.clone(), None, None, true, 5e-2, 250, true,
            )?;
        }
    }

    let _ = fs::remove_dir_all(&scratch);
    Ok(())
}

// ============================================================================
// Stage 6: Real MLIP benchmarks — UMA-S-1.1 (OMol AOTI .pt2) & Metatomic
//          PET-MAD v1.5.0 (.pt) via `rgpot` C ABI (`libuma_engine.so` /
//          `libmetatomic_engine.so`) on canonical Baker reactions.
// ============================================================================

type RgpotCreateFn = unsafe extern "C" fn(*const u8, usize, *mut c_char, usize) -> *mut c_void;
type RgpotForceFn = unsafe extern "C" fn(
    *mut c_void,
    c_long,
    *const c_double,
    *const c_int,
    *mut c_double,
    *mut c_double,
    *mut c_double,
    *const c_double,
    *const c_void,
    *mut c_void,
) -> c_int;
type RgpotDestroyFn = unsafe extern "C" fn(*mut c_void);
type RgpotLastErrorFn = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;

struct RgpotEngineHandle {
    _lib: libloading::Library,
    pot: *mut c_void,
    force_fn: RgpotForceFn,
    destroy_fn: RgpotDestroyFn,
    last_error_fn: Option<RgpotLastErrorFn>,
}

// Safety: access to the underlying `rgpot` C++ engine handle is serialized by `Mutex`.
unsafe impl Send for RgpotEngineHandle {}

impl Drop for RgpotEngineHandle {
    fn drop(&mut self) {
        if !self.pot.is_null() {
            unsafe { (self.destroy_fn)(self.pot) };
            self.pot = std::ptr::null_mut();
        }
    }
}

struct RgpotEngineSurface {
    handle: Mutex<RgpotEngineHandle>,
    atomic_numbers: Vec<c_int>,
}

impl RgpotEngineSurface {
    fn from_capnp_text(
        so_path: &Path,
        capnp_bin: &Path,
        schema_path: &Path,
        struct_name: &str,
        text_msg: &str,
        atomic_numbers: &[u32],
    ) -> Result<Self, Box<dyn Error>> {
        let mut child = std::process::Command::new(capnp_bin)
            .arg("encode")
            .arg(schema_path)
            .arg(struct_name)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text_msg.as_bytes())?;
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(format!(
                "capnp encode {struct_name} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        let cfg_bytes = out.stdout;

        // Safety: `libuma_engine.so` and `libmetatomic_engine.so` export the stable
        // `rgpot_engine_*` C ABI (`CppCore/rgpot/engine_c_abi.h`).
        let lib = unsafe { libloading::Library::new(so_path)? };
        let create_fn: RgpotCreateFn = unsafe { *lib.get(b"rgpot_engine_create\0")? };
        let force_fn: RgpotForceFn = unsafe { *lib.get(b"rgpot_engine_force\0")? };
        let destroy_fn: RgpotDestroyFn = unsafe { *lib.get(b"rgpot_engine_destroy\0")? };
        let last_error_fn: Option<RgpotLastErrorFn> =
            unsafe { lib.get(b"rgpot_engine_last_error\0").ok().map(|s| *s) };

        let mut err_buf = vec![0u8; 2048];
        let pot = unsafe {
            create_fn(
                cfg_bytes.as_ptr(),
                cfg_bytes.len(),
                err_buf.as_mut_ptr().cast::<c_char>(),
                err_buf.len(),
            )
        };
        if pot.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr().cast::<c_char>()) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("rgpot_engine_create({struct_name}) failed: {msg}").into());
        }

        Ok(Self {
            handle: Mutex::new(RgpotEngineHandle {
                _lib: lib,
                pot,
                force_fn,
                destroy_fn,
                last_error_fn,
            }),
            atomic_numbers: atomic_numbers.iter().map(|&z| z as c_int).collect(),
        })
    }

    fn eval_one(&self, coords: &[f64]) -> Result<(f64, Vec<f64>), SaddleError> {
        let n = self.atomic_numbers.len();
        if coords.len() != 3 * n {
            return Err(SaddleError::Shape(format!(
                "RgpotEngineSurface expected {} coords, got {}",
                3 * n,
                coords.len()
            )));
        }
        let guard = self
            .handle
            .lock()
            .map_err(|e| SaddleError::Surface(format!("engine mutex poisoned: {e}")))?;
        let mut forces = vec![0.0_f64; 3 * n];
        let mut energy = 0.0_f64;
        let mut variance = 0.0_f64;
        let box_zero = [0.0_f64; 9];
        let rc = unsafe {
            (guard.force_fn)(
                guard.pot,
                n as c_long,
                coords.as_ptr(),
                self.atomic_numbers.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                &mut variance,
                box_zero.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            let detail = if let Some(err_fn) = guard.last_error_fn {
                let mut buf = vec![0u8; 1024];
                unsafe { err_fn(guard.pot, buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
                unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("rc={rc}")
            };
            return Err(SaddleError::Surface(format!(
                "rgpot_engine_force failed ({rc}): {detail}"
            )));
        }
        if !energy.is_finite() || forces.iter().any(|f| !f.is_finite()) {
            return Err(SaddleError::NonFinite(
                "rgpot_engine_force returned non-finite energy or forces",
            ));
        }
        // `rgpot` returns forces F = -grad E; BandSurface expects gradients grad E = -F.
        let grad: Vec<f64> = forces.into_iter().map(|f| -f).collect();
        Ok((energy, grad))
    }
}

impl BandSurface for RgpotEngineSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for i in 0..positions.nrows() {
            let row = positions.row(i).to_vec();
            let (e, g) = self.eval_one(&row)?;
            energies[i] = e;
            for c in 0..g.len() {
                gradients[[i, c]] = g[c];
            }
        }
        Ok(())
    }
}

fn mass_to_element(mass: f64) -> (&'static str, u32) {
    const TABLE: &[(&str, u32, f64)] = &[
        ("H", 1, 1.008),
        ("C", 6, 12.011),
        ("N", 7, 14.007),
        ("O", 8, 15.999),
        ("F", 9, 18.998),
        ("Si", 14, 28.085),
        ("P", 15, 30.974),
        ("S", 16, 32.06),
        ("Cl", 17, 35.45),
    ];
    let mut best = ("H", 1u32);
    let mut best_diff = f64::INFINITY;
    for &(sym, z, m) in TABLE {
        let d = (mass - m).abs();
        if d < best_diff {
            best_diff = d;
            best = (sym, z);
        }
    }
    best
}

fn load_baker_pair(
    baker_root: &Path,
    label: &str,
) -> Result<(Array1<f64>, Array1<f64>, Vec<&'static str>, Vec<f64>, Vec<u32>), Box<dyn Error>> {
    let dir = baker_root.join(label);
    let r_frames = frames_from_con(dir.join("reactant.con"))?;
    let p_frames = frames_from_con(dir.join("product.con"))?;
    let r = r_frames
        .into_iter()
        .next()
        .ok_or_else(|| format!("empty reactant.con for {label}"))?;
    let p = p_frames
        .into_iter()
        .next()
        .ok_or_else(|| format!("empty product.con for {label}"))?;
    let masses: Vec<f64> = r.masses.to_vec();
    let mut symbols = Vec::with_capacity(masses.len());
    let mut z = Vec::with_capacity(masses.len());
    for &m in &masses {
        let (sym, zn) = mass_to_element(m);
        symbols.push(sym);
        z.push(zn);
    }
    Ok((r.positions, p.positions, symbols, masses, z))
}

fn unique_sorted_z(z: &[u32]) -> Vec<u32> {
    let mut v = z.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// Compensated Euclidean distance between two flat geometries via `rgsafemath_core::dot2`.
fn compensated_rms_disp(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    let diff: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
    let sq = dot2(&diff, &diff).max(0.0);
    (sq / (diff.len().max(1) as f64)).sqrt()
}

fn run_mlip_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let mta_so = std::env::var("RGPOT_METATOMIC_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home).join(
                "var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot/libmetatomic_engine.so",
            )
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });
    let petmad_pt = std::env::var("PETMAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim/bench_data/petmad/pet-mad-s-v1.5.0.pt")
        });

    let csv_dir = results_dir.join("csv");
    let con_dir = results_dir.join("paths");
    let checks_dir = results_dir.join("checks");
    fs::create_dir_all(&csv_dir)?;
    fs::create_dir_all(&con_dir)?;
    fs::create_dir_all(&checks_dir)?;

    let mut w = File::create(csv_dir.join("mlip_neb.csv"))?;
    writeln!(
        w,
        "system,method,optimizer,init_kind,descriptor,manifold_proj,ew_springs,damping,converged,steps,force_calls,max_force,barrier,wall_ms,status,saddle_index,lambda0"
    )?;
    let mut con_checks: Vec<serde_json::Value> = Vec::new();

    // Canonical Baker reaction panel (3 to 14 atoms, matching OCI-NEB & GPRidge papers).
    // (label, include_rot30, force_tol, max_steps)
    let panel: &[(&str, bool, f64, usize)] = &[
        ("01_hcn", true, 3e-2, 250),
        ("03_h2co", true, 3e-2, 250),
        ("14_vinyl_alcohol", true, 5e-2, 250),
        ("19_hnccs", false, 5e-2, 250),
        ("09_parentdielsalder", false, 5e-2, 250),
        ("17_claisen", false, 5e-2, 250),
    ];

    for &(backend_tag, is_uma) in &[("uma", true), ("metatomic", false)] {
        for &(label, do_rot30, force_tol, max_steps) in panel {
            let (raw_r, raw_p, symbols, masses, z) = load_baker_pair(&baker_root, label)?;
            let vocab = unique_sorted_z(&z);
            let surface = if is_uma {
                let pt2 = uma_dir.join(format!("{label}.pt2"));
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
                    pt2.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &uma_so,
                    &capnp_bin,
                    &schema_path,
                    "UmaParams",
                    &msg,
                    &z,
                )?
            } else {
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", lengthUnit = \"angstrom\", checkConsistency = false, intraopThreads = 4, interopThreads = 1)",
                    petmad_pt.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &mta_so,
                    &capnp_bin,
                    &schema_path,
                    "MetatomicParams",
                    &msg,
                    &z,
                )?
            };

            let (r_opt, er) = relax_endpoint_tol(&surface, &raw_r, 300, 1e-2, 2e-2);
            let (p_opt, ep) = relax_endpoint_tol(&surface, &raw_p, 300, 1e-2, 2e-2);
            let rms_ep = compensated_rms_disp(&r_opt, &p_opt);
            eprintln!(
                "  [{backend_tag} {label}] n={} E_r={er:.4} eV E_p={ep:.4} eV dE={:.4} eV rms_disp={rms_ep:.3} A",
                z.len(),
                ep - er
            );

            let soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vocab.clone(),
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?);
            let ace: Arc<dyn Descriptor> = Arc::new(AceDescriptor::new(AceConfig {
                cutoff: 5.0,
                max_radial: 3,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vocab,
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?);
            let morse: Arc<dyn Descriptor> =
                Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

            let angles: &[f64] = if do_rot30 { &[0.0, 30.0] } else { &[0.0] };
            for &deg in angles {
                let sys_tag = if deg == 0.0 {
                    format!("{backend_tag}_{label}")
                } else {
                    format!("{backend_tag}_{label}_rot30")
                };
                let p_use = if deg == 0.0 {
                    p_opt.clone()
                } else {
                    rotate_flat_z(&p_opt, deg)
                };
                let (init, init_kind) = match idpp_path(
                    r_opt.view(),
                    p_use.view(),
                    7,
                    None,
                    &IdppConfig::default(),
                ) {
                    Ok(path) => (path, "idpp"),
                    Err(_) => (linear_path(r_opt.view(), p_use.view(), 7, None)?, "linear"),
                };

                record_cartesian_neb(
                    &mut w,
                    &con_dir,
                    &mut con_checks,
                    &sys_tag,
                    "cartesian_cineb",
                    init_kind,
                    &surface,
                    &init,
                    &symbols,
                    &masses,
                    None,
                    None,
                    false,
                    true,
                    force_tol,
                    max_steps,
                )?;
                if deg > 0.0 {
                    record_cartesian_neb(
                        &mut w,
                        &con_dir,
                        &mut con_checks,
                        &sys_tag,
                        "cartesian_kabsch",
                        init_kind,
                        &surface,
                        &init,
                        &symbols,
                        &masses,
                        None,
                        None,
                        true,
                        true,
                        force_tol,
                        max_steps,
                    )?;
                }
                for (dname, desc) in [("soap", &soap), ("ace", &ace), ("morse_pair", &morse)] {
                    record_descriptor_neb(
                        &mut w,
                        &con_dir,
                        &mut con_checks,
                        &sys_tag,
                        "lbfgs",
                        10,
                        dname,
                        Arc::clone(desc),
                        init_kind,
                        None,
                        true,
                        true,
                        0.0,
                        &surface,
                        &init,
                        &symbols,
                        &masses,
                        Some(z.clone()),
                        None,
                        None,
                        true,
                        force_tol,
                        max_steps,
                        true,
                    )?;
                }
            }
        }
    }

    let worst_rt = con_checks
        .iter()
        .filter_map(|v| v["max_roundtrip_coord_err"].as_f64())
        .fold(0.0_f64, f64::max);
    let rt_summary = serde_json::json!({
        "n_con_files": con_checks.len(),
        "worst_roundtrip_coord_err": worst_rt,
        "files": con_checks,
    });
    fs::write(
        checks_dir.join("mlip_readcon_roundtrip.json"),
        serde_json::to_string_pretty(&rt_summary)? + "\n",
    )?;
    Ok(())
}

// ============================================================================
// Stage 7: OCI-NEB (Cartesian `OcinebSession` vs Riemannian Descriptor ->
//          OCI-NEB P-RFO/Lanczos hand-off) + 2D reaction-valley landscape traces
// ============================================================================

fn kabsch_rmsd(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let n = a.len() / 3;
    if n == 0 {
        return 0.0;
    }
    let mut ca = [0.0; 3];
    let mut cb = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            ca[k] += a[3 * i + k];
            cb[k] += b[3 * i + k];
        }
    }
    for k in 0..3 {
        ca[k] /= n as f64;
        cb[k] /= n as f64;
    }
    let mut sq = 0.0;
    for i in 0..n {
        for k in 0..3 {
            let d = (a[3 * i + k] - ca[k]) - (b[3 * i + k] - cb[k]);
            sq += d * d;
        }
    }
    (sq / (n as f64)).sqrt()
}

fn write_trace_rows(
    trace_w: &mut Option<File>,
    method: &str,
    step: usize,
    phase: &str,
    positions: ArrayView2<'_, f64>,
    energies: &[f64],
    ci_idx: Option<usize>,
    r_ref: ArrayView1<'_, f64>,
    p_ref: ArrayView1<'_, f64>,
    max_force: f64,
    calls_so_far: usize,
) -> Result<(), Box<dyn Error>> {
    if let Some(tw) = trace_w.as_mut() {
        let e0 = energies.first().copied().unwrap_or(0.0);
        for i in 0..positions.nrows() {
            let dr = kabsch_rmsd(positions.row(i), r_ref);
            let dp = kabsch_rmsd(positions.row(i), p_ref);
            let rel_e = energies.get(i).copied().unwrap_or(e0) - e0;
            let is_ci = usize::from(ci_idx == Some(i));
            writeln!(
                tw,
                "{method},{step},{phase},{i},{is_ci},{dr:.6},{dp:.6},{rel_e:.6},{max_force:.4e},{calls_so_far}"
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_cartesian_ocineb(
    w: &mut File,
    con_dir: &Path,
    con_checks: &mut Vec<serde_json::Value>,
    trace_w: &mut Option<File>,
    system: &str,
    init_kind: &str,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    symbols: &[&str],
    masses: &[f64],
    force_tol: f64,
    max_steps: usize,
) -> Result<(), Box<dyn Error>> {
    let counter = CountingSurface::new(RefSurface(surface));
    let band_cfg = BandConfig::default()
        .with_max_move(0.08)
        .with_force_tol(force_tol)
        .with_saddle_check(None);
    let cfg = OcinebConfig::default()
        .with_band(band_cfg)
        .with_minmode(MinModeConfig::default());
    let t0 = Instant::now();
    let mut sess = match OcinebSession::new(cfg, init.clone()) {
        Ok(s) => s,
        Err(e) => {
            writeln!(
                w,
                "{system},cartesian_ocineb,{init_kind},none,false,0,0,0,0,0,NaN,NaN,0.00,err_init,NA,NaN"
            )?;
            eprintln!("  [cartesian_ocineb {system}] init err: {e}");
            return Ok(());
        }
    };
    let mut steps = 0usize;
    let mut band_steps = 0usize;
    let mut mmf_steps = 0usize;
    let mut handoff_step = 0usize;
    let mut converged = false;
    let mut max_force = f64::NAN;
    let mut status = "ok";
    let r_ref = init.row(0);
    let p_ref = init.row(init.nrows() - 1);

    for _ in 0..max_steps {
        match sess.step(&counter) {
            Ok(rep) => {
                steps += 1;
                max_force = rep.max_force;
                let phase_str = match rep.phase {
                    OcinebPhase::Band => {
                        band_steps += 1;
                        "band"
                    }
                    OcinebPhase::Align => {
                        if handoff_step == 0 {
                            handoff_step = steps;
                        }
                        mmf_steps += 1;
                        "align"
                    }
                    OcinebPhase::MinMode => {
                        if handoff_step == 0 {
                            handoff_step = steps;
                        }
                        mmf_steps += 1;
                        "minmode"
                    }
                };
                if trace_w.is_some()
                    && (steps <= 3 || steps.is_multiple_of(5) || rep.status == OcinebStatus::Converged)
                    && let Some(ev) = sess.evaluation()
                {
                    let e_vec: Vec<f64> = ev.energies.to_vec();
                    write_trace_rows(
                        trace_w,
                        "cartesian_ocineb",
                        steps,
                        phase_str,
                        sess.positions(),
                        &e_vec,
                        rep.ci_index,
                        r_ref,
                        p_ref,
                        max_force,
                        counter.calls(),
                    )?;
                }
                if rep.status == OcinebStatus::Converged {
                    converged = true;
                    break;
                }
            }
            Err(e) => {
                eprintln!("  [cartesian_ocineb {system}] step err: {e}");
                status = "err_step";
                break;
            }
        }
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let total_calls = counter.calls();
    let mut energies = Array1::<f64>::zeros(init.nrows());
    let mut grads = Array2::<f64>::zeros(init.raw_dim());
    surface.eval(sess.positions(), &mut energies, &mut grads)?;
    let e0 = energies[0];
    let peak = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let barrier = peak - e0;

    let (sidx, lam0) = if converged {
        certify_peak_saddle(surface, sess.positions(), energies.as_slice().unwrap(), &[], true)
    } else {
        ("NA".into(), "NaN".into())
    };
    let con_path = con_dir.join(format!("{system}_cartesian_ocineb_{init_kind}.con"));
    let rt_err = save_and_verify_con(
        &con_path,
        symbols,
        masses,
        None,
        sess.positions(),
        energies.as_slice().unwrap(),
        grads.view(),
    )?;
    con_checks.push(serde_json::json!({
        "file": con_path.file_name().unwrap().to_string_lossy(),
        "frames": init.nrows(),
        "max_roundtrip_coord_err": rt_err,
    }));
    writeln!(
        w,
        "{system},cartesian_ocineb,{init_kind},none,{converged},{steps},{band_steps},{mmf_steps},{handoff_step},{total_calls},{max_force:.4e},{barrier:.6},{wall_ms:.2},{status},{sidx},{lam0}"
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_riemannian_ocineb(
    w: &mut File,
    con_dir: &Path,
    con_checks: &mut Vec<serde_json::Value>,
    trace_w: &mut Option<File>,
    system: &str,
    desc_name: &str,
    desc: Arc<dyn Descriptor>,
    init_kind: &str,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    symbols: &[&str],
    masses: &[f64],
    z: Vec<u32>,
    force_tol: f64,
    max_steps: usize,
) -> Result<(), Box<dyn Error>> {
    let method_label = format!("riemannian_{desc_name}_ocineb");
    let counter = CountingSurface::new(RefSurface(surface));
    let metric = DescriptorMetricConfig {
        damping: 0.0,
        manifold_tangent_projection: true,
        energy_weighted_springs: true,
        climbing_image: true,
        ci_trigger_force: 1.0,
        force_tol,
        max_move: 0.08,
        step_size: 0.03,
        remove_translation: true,
        ..Default::default()
    };
    let t0 = Instant::now();
    let mut dsess = DescriptorBandSession::new(desc, metric, init.clone(), Some(z), None)?
        .with_lbfgs_history(10)
        .with_scale_normalized_damping(true);

    let mut steps = 0usize;
    let mut band_steps = 0usize;
    let mut mmf_steps = 0usize;
    let mut handoff_step = 0usize;
    let mut converged = false;
    let mut max_force = f64::NAN;
    let mut status = "ok";
    let mut prev_ci: Option<usize> = None;
    let mut stable_ci = 0usize;
    let mut f0 = f64::NAN;
    let r_ref = init.row(0);
    let p_ref = init.row(init.nrows() - 1);

    // Phase 1: Riemannian descriptor CI-NEB until climbing image is stable and within OCI-NEB gate.
    for _ in 0..max_steps {
        match dsess.step(&counter) {
            Ok(rep) => {
                steps += 1;
                band_steps += 1;
                max_force = rep.max_force;
                if f0.is_nan() && max_force.is_finite() {
                    f0 = max_force;
                }
                if rep.climbing_index.is_some() && rep.climbing_index == prev_ci {
                    stable_ci += 1;
                } else {
                    prev_ci = rep.climbing_index;
                    stable_ci = 0;
                }
                if trace_w.is_some()
                    && (steps <= 3 || steps.is_multiple_of(5) || rep.converged)
                {
                    write_trace_rows(
                        trace_w,
                        &method_label,
                        steps,
                        "riem_band",
                        dsess.positions(),
                        &rep.energies,
                        rep.climbing_index,
                        r_ref,
                        p_ref,
                        max_force,
                        counter.calls(),
                    )?;
                }
                if rep.converged {
                    converged = true;
                    break;
                }
                let gate = (0.31 * f0).max(2.0 * force_tol);
                if rep.climbing_index.is_some() && stable_ci >= 5 && max_force <= gate {
                    handoff_step = steps;
                    break;
                }
            }
            Err(e) => {
                eprintln!("  [{method_label} {system}] riem step err: {e}");
                status = "err_riem";
                break;
            }
        }
    }

    // Phase 2: Hand the Riemannian-relaxed band to `OcinebSession` for single-image P-RFO/Lanczos climb.
    let final_positions = if !converged && status == "ok" && steps < max_steps {
        let band_cfg = BandConfig::default()
            .with_max_move(0.08)
            .with_force_tol(force_tol)
            .with_saddle_check(None);
        let ocfg = OcinebConfig::default()
            .with_band(band_cfg)
            .with_minmode(MinModeConfig::default())
            .with_stability_count(0)
            .with_trigger_factor(1.0);
        match OcinebSession::new(ocfg, dsess.positions().to_owned()) {
            Ok(mut osess) => {
                let rem = max_steps.saturating_sub(steps);
                for _ in 0..rem {
                    match osess.step(&counter) {
                        Ok(rep) => {
                            steps += 1;
                            max_force = rep.max_force;
                            let phase_str = match rep.phase {
                                OcinebPhase::Band => {
                                    band_steps += 1;
                                    "ocineb_band"
                                }
                                OcinebPhase::Align => {
                                    mmf_steps += 1;
                                    "align"
                                }
                                OcinebPhase::MinMode => {
                                    mmf_steps += 1;
                                    "minmode"
                                }
                            };
                            if trace_w.is_some()
                                && (steps.is_multiple_of(3) || rep.status == OcinebStatus::Converged)
                                && let Some(ev) = osess.evaluation()
                            {
                                let e_vec: Vec<f64> = ev.energies.to_vec();
                                write_trace_rows(
                                    trace_w,
                                    &method_label,
                                    steps,
                                    phase_str,
                                    osess.positions(),
                                    &e_vec,
                                    rep.ci_index,
                                    r_ref,
                                    p_ref,
                                    max_force,
                                    counter.calls(),
                                )?;
                            }
                            if rep.status == OcinebStatus::Converged {
                                converged = true;
                                break;
                            }
                        }
                        Err(e) => {
                            eprintln!("  [{method_label} {system}] ocineb step err: {e}");
                            status = "err_mmf";
                            break;
                        }
                    }
                }
                osess.positions().to_owned()
            }
            Err(e) => {
                eprintln!("  [{method_label} {system}] ocineb init err: {e}");
                status = "err_mmf_init";
                dsess.positions().to_owned()
            }
        }
    } else {
        dsess.positions().to_owned()
    };

    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let total_calls = counter.calls();
    let mut energies = Array1::<f64>::zeros(init.nrows());
    let mut grads = Array2::<f64>::zeros(init.raw_dim());
    surface.eval(final_positions.view(), &mut energies, &mut grads)?;
    let e0 = energies[0];
    let peak = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let barrier = peak - e0;

    let (sidx, lam0) = if converged {
        certify_peak_saddle(
            surface,
            final_positions.view(),
            energies.as_slice().unwrap(),
            &[],
            true,
        )
    } else {
        ("NA".into(), "NaN".into())
    };

    let con_path = con_dir.join(format!("{system}_{method_label}_{init_kind}.con"));
    let rt_err = save_and_verify_con(
        &con_path,
        symbols,
        masses,
        None,
        final_positions.view(),
        energies.as_slice().unwrap(),
        grads.view(),
    )?;
    con_checks.push(serde_json::json!({
        "file": con_path.file_name().unwrap().to_string_lossy(),
        "frames": init.nrows(),
        "max_roundtrip_coord_err": rt_err,
    }));
    writeln!(
        w,
        "{system},{method_label},{init_kind},{desc_name},{converged},{steps},{band_steps},{mmf_steps},{handoff_step},{total_calls},{max_force:.4e},{barrier:.6},{wall_ms:.2},{status},{sidx},{lam0}"
    )?;
    Ok(())
}

fn record_cineb_trace(
    trace_w: &mut Option<File>,
    method: &str,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    desc: Option<(Arc<dyn Descriptor>, Vec<u32>)>,
    force_tol: f64,
    max_steps: usize,
) -> Result<(), Box<dyn Error>> {
    let counter = CountingSurface::new(RefSurface(surface));
    let r_ref = init.row(0);
    let p_ref = init.row(init.nrows() - 1);
    if let Some((d, z)) = desc {
        let metric = DescriptorMetricConfig {
            damping: 1e-3,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol,
            max_move: 0.08,
            step_size: 0.03,
            remove_translation: true,
            ..Default::default()
        };
        let mut sess = DescriptorBandSession::new(d, metric, init.clone(), Some(z), None)?
            .with_lbfgs_history(10);
        for s in 1..=max_steps {
            let rep = sess.step(&counter)?;
            if s <= 3 || s.is_multiple_of(5) || rep.converged {
                write_trace_rows(
                    trace_w,
                    method,
                    s,
                    "riem_cineb",
                    sess.positions(),
                    &rep.energies,
                    rep.climbing_index,
                    r_ref,
                    p_ref,
                    rep.max_force,
                    counter.calls(),
                )?;
            }
            if rep.converged {
                break;
            }
        }
    } else {
        let cfg = BandConfig::default()
            .with_max_move(0.08)
            .with_min_mode(None)
            .with_force_tol(force_tol);
        let mut sess = BandSession::new(cfg, init.clone())?;
        for s in 1..=max_steps {
            let rep = sess.step(&counter)?;
            if (s <= 3 || s.is_multiple_of(5) || rep.status == BandStatus::Converged)
                && let Some(ev) = sess.evaluation()
            {
                let e_vec: Vec<f64> = ev.energies.to_vec();
                write_trace_rows(
                    trace_w,
                    method,
                    s,
                    "cart_cineb",
                    sess.positions(),
                    &e_vec,
                    rep.ci_index,
                    r_ref,
                    p_ref,
                    rep.max_force,
                    counter.calls(),
                )?;
            }
            if rep.status == BandStatus::Converged {
                break;
            }
        }
    }
    Ok(())
}

fn run_ocineb_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let mta_so = std::env::var("RGPOT_METATOMIC_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home).join(
                "var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot/libmetatomic_engine.so",
            )
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });
    let petmad_pt = std::env::var("PETMAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim/bench_data/petmad/pet-mad-s-v1.5.0.pt")
        });

    let csv_dir = results_dir.join("csv");
    let con_dir = results_dir.join("paths");
    let checks_dir = results_dir.join("checks");
    fs::create_dir_all(&csv_dir)?;
    fs::create_dir_all(&con_dir)?;
    fs::create_dir_all(&checks_dir)?;

    let mut w = File::create(csv_dir.join("mlip_ocineb.csv"))?;
    writeln!(
        w,
        "system,method,init_kind,descriptor,converged,steps,band_steps,mmf_steps,handoff_step,force_calls,max_force,barrier,wall_ms,status,saddle_index,lambda0"
    )?;
    let mut con_checks: Vec<serde_json::Value> = Vec::new();

    let panel: &[(&str, bool, f64, usize)] = &[
        ("01_hcn", true, 3e-2, 250),
        ("03_h2co", true, 3e-2, 250),
        ("14_vinyl_alcohol", true, 5e-2, 250),
        ("19_hnccs", false, 5e-2, 250),
        ("09_parentdielsalder", false, 5e-2, 250),
        ("17_claisen", false, 5e-2, 250),
    ];

    for &(backend_tag, is_uma) in &[("uma", true), ("metatomic", false)] {
        for &(label, do_rot30, force_tol, max_steps) in panel {
            let (raw_r, raw_p, symbols, masses, z) = load_baker_pair(&baker_root, label)?;
            let vocab = unique_sorted_z(&z);
            let surface = if is_uma {
                let pt2 = uma_dir.join(format!("{label}.pt2"));
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
                    pt2.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &uma_so,
                    &capnp_bin,
                    &schema_path,
                    "UmaParams",
                    &msg,
                    &z,
                )?
            } else {
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", lengthUnit = \"angstrom\", checkConsistency = false, intraopThreads = 4, interopThreads = 1)",
                    petmad_pt.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &mta_so,
                    &capnp_bin,
                    &schema_path,
                    "MetatomicParams",
                    &msg,
                    &z,
                )?
            };

            let (r_opt, er) = relax_endpoint_tol(&surface, &raw_r, 300, 1e-2, 2e-2);
            let (p_opt, ep) = relax_endpoint_tol(&surface, &raw_p, 300, 1e-2, 2e-2);
            eprintln!(
                "  [ocineb {backend_tag} {label}] n={} E_r={er:.4} E_p={ep:.4}",
                z.len()
            );

            let soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vocab.clone(),
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?);
            let ace: Arc<dyn Descriptor> = Arc::new(AceDescriptor::new(AceConfig {
                cutoff: 5.0,
                max_radial: 3,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vocab,
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?);
            let morse: Arc<dyn Descriptor> =
                Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

            let angles: &[f64] = if do_rot30 { &[0.0, 30.0] } else { &[0.0] };
            for &deg in angles {
                let sys_tag = if deg == 0.0 {
                    format!("{backend_tag}_{label}")
                } else {
                    format!("{backend_tag}_{label}_rot30")
                };
                let p_use = if deg == 0.0 {
                    p_opt.clone()
                } else {
                    rotate_flat_z(&p_opt, deg)
                };
                let (init, init_kind) = match idpp_path(
                    r_opt.view(),
                    p_use.view(),
                    7,
                    None,
                    &IdppConfig::default(),
                ) {
                    Ok(path) => (path, "idpp"),
                    Err(_) => (linear_path(r_opt.view(), p_use.view(), 7, None)?, "linear"),
                };

                let mut trace_w = if sys_tag == "uma_17_claisen" || sys_tag == "uma_09_parentdielsalder" {
                    let mut tf = File::create(csv_dir.join(format!("{sys_tag}_landscape_trace.csv")))?;
                    writeln!(
                        tf,
                        "method,step,phase,image,is_ci,rmsd_r,rmsd_p,rel_energy,max_force,force_calls"
                    )?;
                    Some(tf)
                } else {
                    None
                };

                if trace_w.is_some() {
                    record_cineb_trace(
                        &mut trace_w,
                        "cartesian_cineb",
                        &surface,
                        &init,
                        None,
                        force_tol,
                        max_steps,
                    )?;
                    record_cineb_trace(
                        &mut trace_w,
                        "riemannian_soap_cineb",
                        &surface,
                        &init,
                        Some((Arc::clone(&soap), z.clone())),
                        force_tol,
                        max_steps,
                    )?;
                }

                record_cartesian_ocineb(
                    &mut w,
                    &con_dir,
                    &mut con_checks,
                    &mut trace_w,
                    &sys_tag,
                    init_kind,
                    &surface,
                    &init,
                    &symbols,
                    &masses,
                    force_tol,
                    max_steps,
                )?;
                for (dname, desc) in [("soap", &soap), ("ace", &ace), ("morse_pair", &morse)] {
                    let mut tw_use = if dname == "soap" { trace_w.take() } else { None };
                    record_riemannian_ocineb(
                        &mut w,
                        &con_dir,
                        &mut con_checks,
                        &mut tw_use,
                        &sys_tag,
                        dname,
                        Arc::clone(desc),
                        init_kind,
                        &surface,
                        &init,
                        &symbols,
                        &masses,
                        z.clone(),
                        force_tol,
                        max_steps,
                    )?;
                    if dname == "soap" {
                        trace_w = tw_use;
                    }
                }
            }
        }
    }

    let worst_rt = con_checks
        .iter()
        .filter_map(|v| v["max_roundtrip_coord_err"].as_f64())
        .fold(0.0_f64, f64::max);
    let rt_summary = serde_json::json!({
        "n_con_files": con_checks.len(),
        "worst_roundtrip_coord_err": worst_rt,
        "files": con_checks,
    });
    fs::write(
        checks_dir.join("ocineb_readcon_roundtrip.json"),
        serde_json::to_string_pretty(&rt_summary)? + "\n",
    )?;
    Ok(())
}

// ============================================================================
// Stage 8: `rgmin` Local Minimization with `PreconSpec::Descriptor` and
//          `DescriptorManifold` (RLBFGS) on UMA-S-1.1 & Metatomic PET-MAD v1.5
// ============================================================================

fn run_rgmin_descriptor_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let mta_so = std::env::var("RGPOT_METATOMIC_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home).join(
                "var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot/libmetatomic_engine.so",
            )
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });
    let petmad_pt = std::env::var("PETMAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim/bench_data/petmad/pet-mad-s-v1.5.0.pt")
        });

    let csv_dir = results_dir.join("csv");
    fs::create_dir_all(&csv_dir)?;
    let mut w = File::create(csv_dir.join("rgmin_descriptor_relax.csv"))?;
    writeln!(
        w,
        "backend,system,n_atoms,solver,converged,evals,final_energy,grad_norm,max_atom_force,wall_ms"
    )?;

    let panel = [
        "01_hcn",
        "03_h2co",
        "14_vinyl_alcohol",
        "19_hnccs",
        "09_parentdielsalder",
        "17_claisen",
    ];
    let gtol = 2e-2;
    let max_evals = 250usize;

    for &(backend_tag, is_uma) in &[("uma", true), ("metatomic", false)] {
        for &label in &panel {
            let (raw_r, _raw_p, _symbols, _masses, z) = load_baker_pair(&baker_root, label)?;
            let vocab = unique_sorted_z(&z);
            let n_atoms = z.len();
            let n_dof = 3 * n_atoms;
            let surface = if is_uma {
                let pt2 = uma_dir.join(format!("{label}.pt2"));
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
                    pt2.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &uma_so,
                    &capnp_bin,
                    &schema_path,
                    "UmaParams",
                    &msg,
                    &z,
                )?
            } else {
                let msg = format!(
                    "(modelPath = \"{}\", device = \"cpu\", lengthUnit = \"angstrom\", checkConsistency = false, intraopThreads = 4, interopThreads = 1)",
                    petmad_pt.display()
                );
                RgpotEngineSurface::from_capnp_text(
                    &mta_so,
                    &capnp_bin,
                    &schema_path,
                    "MetatomicParams",
                    &msg,
                    &z,
                )?
            };

            // Perturb reactant deterministically (+/- 0.12 A) to create an anisotropic stiff+soft start.
            let mut rng = SplitMix64(0x9e37_79b9 ^ (n_atoms as u64) ^ (label.len() as u64));
            let mut x_start = raw_r.clone();
            for v in &mut x_start {
                *v += rng.uniform(-0.12, 0.12);
            }
            let z_i32: Vec<i32> = z.iter().map(|&v| v as i32).collect();

            let soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vocab,
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })?);
            let morse: Arc<dyn Descriptor> =
                Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

            let eval_max_atom_f = |coords: &[f64]| -> (f64, f64) {
                match surface.eval_one(coords) {
                    Ok((e, g)) => {
                        let mut mf = 0.0_f64;
                        for a in 0..n_atoms {
                            let f2 = g[3 * a] * g[3 * a]
                                + g[3 * a + 1] * g[3 * a + 1]
                                + g[3 * a + 2] * g[3 * a + 2];
                            mf = mf.max(f2.sqrt());
                        }
                        (e, mf)
                    }
                    Err(_) => (f64::NAN, f64::NAN),
                }
            };

            let run_solver = |w: &mut File, name: &str, mut solver: Solver| -> Result<(), Box<dyn Error>> {
                let calls = AtomicUsize::new(0);
                let oracle = Oracle::unbounded(n_dof, |x: ArrayView1<f64>| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    match surface.eval_one(x.as_slice().unwrap_or(&x.to_vec())) {
                        Ok((e, g)) => (e, Array1::from_vec(g)),
                        Err(_) => (f64::INFINITY, Array1::zeros(n_dof)),
                    }
                });
                let mut x = x_start.clone();
                let t0 = Instant::now();
                let rep = solver.run(&oracle, &mut x)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let n_evals = calls.load(Ordering::Relaxed);
                let (ef, mf) = eval_max_atom_f(x.as_slice().unwrap());
                let conv = mf.is_finite() && mf <= gtol;
                writeln!(
                    w,
                    "{backend_tag},{label},{n_atoms},{name},{conv},{n_evals},{ef:.6},{:.4e},{mf:.4e},{wall_ms:.2}",
                    rep.grad_norm
                )?;
                Ok(())
            };

            let ctrl = Control::default()
                .with_gtol(gtol)
                .with_maxiter(max_evals)
                .with_max_evals(max_evals)
                .with_stop_norm(StopNorm::MaxAtom);
            let ctrl_rlbfgs = ctrl.clone().with_maxmove(EON_MAX_MOVE);
            let rlbfgs_cfg = Rlbfgs::default().with_memory(10).with_grad_ratio(0.0);

            // 1. Standard Euclidean L-BFGS
            run_solver(&mut w, "lbfgs_euclidean", Solver::new(Method::lbfgs_with_memory(10), ctrl.clone(), n_dof))?;

            // 2. Lindh model-Hessian preconditioned L-BFGS
            {
                let mut s = Solver::new(Method::lbfgs_with_memory(10), ctrl.clone(), n_dof);
                s.set_lindh(x_start.view(), &z_i32, &[], &LindhParams::default())?;
                run_solver(&mut w, "lbfgs_lindh", s)?;
            }

            // 3. Descriptor-preconditioned L-BFGS (SOAP pullback)
            {
                let mut s = Solver::new(Method::lbfgs_with_memory(10), ctrl.clone(), n_dof);
                s.set_descriptor(
                    Arc::clone(&soap),
                    x_start.view(),
                    Some(z.clone()),
                    CellSpec::Free,
                    &DescriptorParams::default(),
                )?;
                run_solver(&mut w, "lbfgs_soap_precon", s)?;
            }

            // 4. Descriptor-preconditioned L-BFGS (MorsePair pullback)
            {
                let mut s = Solver::new(Method::lbfgs_with_memory(10), ctrl.clone(), n_dof);
                s.set_descriptor(
                    Arc::clone(&morse),
                    x_start.view(),
                    Some(z.clone()),
                    CellSpec::Free,
                    &DescriptorParams::default(),
                )?;
                run_solver(&mut w, "lbfgs_morse_precon", s)?;
            }

            // 5. Riemannian L-BFGS on RigidQuotient (Euclidean horizontal metric)
            {
                let calls = AtomicUsize::new(0);
                let oracle = Oracle::unbounded(n_dof, |x: ArrayView1<f64>| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    match surface.eval_one(x.as_slice().unwrap_or(&x.to_vec())) {
                        Ok((e, g)) => (e, Array1::from_vec(g)),
                        Err(_) => (f64::INFINITY, Array1::zeros(n_dof)),
                    }
                });
                let t0 = Instant::now();
                let rep = minimize_rlbfgs(&RigidQuotient, &oracle, x_start.clone(), &ctrl_rlbfgs, &rlbfgs_cfg)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let n_evals = calls.load(Ordering::Relaxed);
                let (ef, mf) = eval_max_atom_f(rep.coords.as_slice().unwrap());
                let conv = rep.status == Status::Tolerance && rep.grad_norm.is_finite() && rep.grad_norm <= gtol;
                writeln!(
                    w,
                    "{backend_tag},{label},{n_atoms},rlbfgs_rigid,{conv},{n_evals},{ef:.6},{:.4e},{mf:.4e},{wall_ms:.2}",
                    rep.grad_norm
                )?;
            }

            // 6. Riemannian L-BFGS on DescriptorManifold (SOAP OAS pullback Riemannian geometry)
            {
                let manifold = DescriptorManifold::oas(
                    Arc::clone(&soap),
                    Some(z.clone()),
                    CellSpec::Free,
                );
                let calls = AtomicUsize::new(0);
                let oracle = Oracle::unbounded(n_dof, |x: ArrayView1<f64>| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    match surface.eval_one(x.as_slice().unwrap_or(&x.to_vec())) {
                        Ok((e, g)) => (e, Array1::from_vec(g)),
                        Err(_) => (f64::INFINITY, Array1::zeros(n_dof)),
                    }
                });
                let t0 = Instant::now();
                let rep = minimize_rlbfgs(&manifold, &oracle, x_start.clone(), &ctrl_rlbfgs, &rlbfgs_cfg)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let n_evals = calls.load(Ordering::Relaxed);
                let (ef, mf) = eval_max_atom_f(rep.coords.as_slice().unwrap());
                let conv = rep.status == Status::Tolerance && rep.grad_norm.is_finite() && rep.grad_norm <= gtol;
                writeln!(
                    w,
                    "{backend_tag},{label},{n_atoms},rlbfgs_soap_manifold,{conv},{n_evals},{ef:.6},{:.4e},{mf:.4e},{wall_ms:.2}",
                    rep.grad_norm
                )?;
            }

            // 7. Riemannian L-BFGS on DescriptorManifold (MorsePair OAS pullback Riemannian geometry)
            {
                let manifold = DescriptorManifold::oas(
                    Arc::clone(&morse),
                    Some(z.clone()),
                    CellSpec::Free,
                );
                let calls = AtomicUsize::new(0);
                let oracle = Oracle::unbounded(n_dof, |x: ArrayView1<f64>| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    match surface.eval_one(x.as_slice().unwrap_or(&x.to_vec())) {
                        Ok((e, g)) => (e, Array1::from_vec(g)),
                        Err(_) => (f64::INFINITY, Array1::zeros(n_dof)),
                    }
                });
                let t0 = Instant::now();
                let rep = minimize_rlbfgs(&manifold, &oracle, x_start.clone(), &ctrl_rlbfgs, &rlbfgs_cfg)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let n_evals = calls.load(Ordering::Relaxed);
                let (ef, mf) = eval_max_atom_f(rep.coords.as_slice().unwrap());
                let conv = rep.status == Status::Tolerance && rep.grad_norm.is_finite() && rep.grad_norm <= gtol;
                writeln!(
                    w,
                    "{backend_tag},{label},{n_atoms},rlbfgs_morse_manifold,{conv},{n_evals},{ef:.6},{:.4e},{mf:.4e},{wall_ms:.2}",
                    rep.grad_norm
                )?;
            }

            eprintln!("  [rgmin {backend_tag} {label}] done");
        }
    }
    Ok(())
}

// ============================================================================
// Stage 9: Descriptor-Space Tangent & Spring Modularity Ablation
//          (Simple / Improved / Spline tangents; Uniform / EW-Higher / EW-Lower
//           springs; Trygubenko-Wales DNEB) on real UMA-S-1.1 & PET-MAD v1.5
// ============================================================================

fn run_tangent_spring_ablation(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let mta_so = std::env::var("RGPOT_METATOMIC_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home).join(
                "var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot/libmetatomic_engine.so",
            )
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });
    let petmad_pt = std::env::var("PETMAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim/bench_data/petmad/pet-mad-s-v1.5.0.pt")
        });

    let csv_dir = results_dir.join("csv");
    fs::create_dir_all(&csv_dir)?;
    let mut w = File::create(csv_dir.join("descriptor_tangent_ablation.csv"))?;
    writeln!(
        w,
        "backend,system,n_atoms,variant,tangent,spring_mode,dneb,converged,steps,force_calls,barrier_eV,max_force,n_neg_eig,lambda0,wall_ms"
    )?;

    let cases: &[(&str, bool, &str, f64)] = &[
        ("uma", true, "03_h2co", 0.0),
        ("uma", true, "03_h2co", 30.0),
        ("uma", true, "14_vinyl_alcohol", 0.0),
        ("uma", true, "09_parentdielsalder", 0.0),
        ("uma", true, "17_claisen", 0.0),
        ("metatomic", false, "03_h2co", 0.0),
        ("metatomic", false, "09_parentdielsalder", 0.0),
        ("metatomic", false, "17_claisen", 0.0),
    ];

    let force_tol = 3e-2;
    let max_steps = 200usize;
    let n_images = 7usize;

    let variants: &[(&str, TangentKind, bool, EnergyReference, bool)] = &[
        ("simple_ew_high", TangentKind::Simple, true, EnergyReference::HigherEndpoint, false),
        ("improved_ew_high", TangentKind::Improved, true, EnergyReference::HigherEndpoint, false),
        ("spline_ew_high", TangentKind::Spline, true, EnergyReference::HigherEndpoint, false),
        ("improved_uniform", TangentKind::Improved, false, EnergyReference::HigherEndpoint, false),
        ("improved_ew_low", TangentKind::Improved, true, EnergyReference::LowerEndpoint, false),
        ("improved_dneb", TangentKind::Improved, true, EnergyReference::HigherEndpoint, true),
    ];

    for &(backend_tag, is_uma, label, deg) in cases {
        let (raw_r, raw_p, _symbols, _masses, z) = load_baker_pair(&baker_root, label)?;
        let vocab = unique_sorted_z(&z);
        let n_atoms = z.len();
        let surface = if is_uma {
            let pt2 = uma_dir.join(format!("{label}.pt2"));
            let msg = format!(
                "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
                pt2.display()
            );
            RgpotEngineSurface::from_capnp_text(
                &uma_so,
                &capnp_bin,
                &schema_path,
                "UmaParams",
                &msg,
                &z,
            )?
        } else {
            let msg = format!(
                "(modelPath = \"{}\", device = \"cpu\", lengthUnit = \"angstrom\", checkConsistency = false, intraopThreads = 4, interopThreads = 1)",
                petmad_pt.display()
            );
            RgpotEngineSurface::from_capnp_text(
                &mta_so,
                &capnp_bin,
                &schema_path,
                "MetatomicParams",
                &msg,
                &z,
            )?
        };

        let (r_opt, er) = relax_endpoint_tol(&surface, &raw_r, 300, 1e-2, 2e-2);
        let (p_opt, _ep) = relax_endpoint_tol(&surface, &raw_p, 300, 1e-2, 2e-2);
        let p_use = if deg == 0.0 {
            p_opt.clone()
        } else {
            rotate_flat_z(&p_opt, deg)
        };
        let sys_tag = if deg == 0.0 {
            format!("{backend_tag}_{label}")
        } else {
            format!("{backend_tag}_{label}_rot30")
        };

        let init = match idpp_path(r_opt.view(), p_use.view(), n_images, None, &IdppConfig::default()) {
            Ok(path) => path,
            Err(_) => linear_path(r_opt.view(), p_use.view(), n_images, None)?,
        };

        let soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vocab,
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })?);

        let counter = CountingSurface::new(surface);
        for &(vname, tangent, ew, eref, dneb) in variants {
            counter.reset();
            let cfg = DescriptorMetricConfig {
                damping: 1e-2,
                tangent,
                manifold_tangent_projection: true,
                energy_weighted_springs: ew,
                energy_reference: eref,
                doubly_nudged: dneb,
                spring_k: 5.0,
                k_min: 1.0,
                k_max: 10.0,
                climbing_image: true,
                ci_trigger_force: 0.4,
                trust_radius: 0.25,
                max_move: 0.08,
                force_tol,
                remove_translation: true,
                step_size: 0.03,
            };
            let mut sess = DescriptorBandSession::new(
                Arc::clone(&soap),
                cfg,
                init.clone(),
                Some(z.clone()),
                None,
            )?;
            let t0 = Instant::now();
            let rep = sess.run(&counter, max_steps)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut peak_idx = 1usize;
            for j in 2..(n_images - 1) {
                if rep.energies[j] > rep.energies[peak_idx] {
                    peak_idx = j;
                }
            }
            let barrier = rep.energies[peak_idx] - er;
            let fixed = vec![false; n_atoms];
            let (n_neg, lam0) =
                certify_peak_saddle(&counter.inner, sess.positions(), &rep.energies, &fixed, true);
            let tan_s = match tangent {
                TangentKind::Simple => "simple",
                TangentKind::Improved => "improved",
                TangentKind::Spline => "spline",
            };
            let spr_s = if !ew {
                "uniform"
            } else if eref == EnergyReference::HigherEndpoint {
                "ew_higher"
            } else {
                "ew_lower"
            };
            writeln!(
                w,
                "{backend_tag},{sys_tag},{n_atoms},{vname},{tan_s},{spr_s},{dneb},{},{},{},{barrier:.6},{:.4e},{n_neg},{lam0},{wall_ms:.2}",
                rep.converged,
                rep.steps,
                counter.calls(),
                rep.max_force,
            )?;
        }
        eprintln!("  [tangent_ablation {sys_tag}] done (6 variants)");
    }
    Ok(())
}

// ============================================================================
// Stage 10: Sylvester Morse-Index Verification, Generalized Escape-Mode
//           Preconditioning, and Multi-Saddle Single-Ended Basin Discovery
//           for eOn / aKMC / AMSEL
// ============================================================================

/// Exact cyclic Jacobi eigensolver for small dense symmetric matrices (n <= 64).
/// Returns `(eigenvalues_ascending, eigenvectors_as_columns)`.
fn jacobi_sym_eigh(a_in: &Array2<f64>) -> (Vec<f64>, Array2<f64>) {
    let n = a_in.nrows();
    let mut a = a_in.clone();
    let mut v = Array2::<f64>::eye(n);
    for _sweep in 0..80 {
        let mut off_max = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[[p, q]];
                off_max = off_max.max(apq.abs());
                if apq.abs() <= 1e-13 {
                    continue;
                }
                let app = a[[p, p]];
                let aqq = a[[q, q]];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[[p, p]] = app - t * apq;
                a[[q, q]] = aqq + t * apq;
                a[[p, q]] = 0.0;
                a[[q, p]] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[[r, p]];
                        let arq = a[[r, q]];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[[r, p]] = nrp;
                        a[[p, r]] = nrp;
                        a[[r, q]] = nrq;
                        a[[q, r]] = nrq;
                    }
                    let vrp = v[[r, p]];
                    let vrq = v[[r, q]];
                    v[[r, p]] = c * vrp - s * vrq;
                    v[[r, q]] = s * vrp + c * vrq;
                }
            }
        }
        if off_max <= 1e-12 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[[i, i]].total_cmp(&a[[j, j]]));
    let mut vals = Vec::with_capacity(n);
    let mut vecs = Array2::<f64>::zeros((n, n));
    for (col, &idx) in order.iter().enumerate() {
        vals.push(a[[idx, idx]]);
        for r in 0..n {
            vecs[[r, col]] = v[[r, idx]];
        }
    }
    (vals, vecs)
}

/// Build an orthonormal basis `Q` (3N x k_int) for the Eckart internal subspace at `x`.
fn internal_subspace_basis(x: &[f64]) -> Array2<f64> {
    let n_dof = x.len();
    let mut ws = RigidWorkspace::new();
    let req = RigidRequest {
        pos: x,
        masses: None,
        mass_weighted_coords: false,
        mass_metric: false,
        mode: RigidMode::Auto,
        pbc: [false; 3],
        frozen: None,
        broken_translation: [false; 3],
        broken_rotation: [false; 3],
    };
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n_dof);
    for c in 0..n_dof {
        let mut e = vec![0.0_f64; n_dof];
        e[c] = 1.0;
        ws.project(&mut e, &req);
        for prev in &cols {
            let d = dot2(&e, prev);
            for (ei, &pi) in e.iter_mut().zip(prev.iter()) {
                *ei -= d * pi;
            }
        }
        let nrm = dot2(&e, &e).max(0.0).sqrt();
        if nrm > 1e-6 {
            for ei in &mut e {
                *ei /= nrm;
            }
            cols.push(e);
        }
    }
    let k = cols.len();
    let mut q = Array2::<f64>::zeros((n_dof, k));
    for (j, col) in cols.iter().enumerate() {
        for r in 0..n_dof {
            q[[r, j]] = col[r];
        }
    }
    q
}

/// Compute central-difference Hessian of a BandSurface at single point `x`.
fn fd_hessian_band(surface: &dyn BandSurface, x: &Array1<f64>, h: f64) -> Result<Array2<f64>, Box<dyn Error>> {
    let n_dof = x.len();
    let mut pos = Array2::<f64>::zeros((2 * n_dof, n_dof));
    for j in 0..n_dof {
        pos.row_mut(2 * j).assign(x);
        pos[[2 * j, j]] += h;
        pos.row_mut(2 * j + 1).assign(x);
        pos[[2 * j + 1, j]] -= h;
    }
    let mut e = Array1::<f64>::zeros(2 * n_dof);
    let mut g = Array2::<f64>::zeros((2 * n_dof, n_dof));
    surface.eval(pos.view(), &mut e, &mut g)?;
    let mut hess = Array2::<f64>::zeros((n_dof, n_dof));
    for j in 0..n_dof {
        for i in 0..n_dof {
            hess[[i, j]] = (g[[2 * j, i]] - g[[2 * j + 1, i]]) / (2.0 * h);
        }
    }
    for i in 0..n_dof {
        for j in (i + 1)..n_dof {
            let sym = 0.5 * (hess[[i, j]] + hess[[j, i]]);
            hess[[i, j]] = sym;
            hess[[j, i]] = sym;
        }
    }
    Ok(hess)
}

/// Count exact matrix-vector products for steepest-descent Rayleigh-quotient
/// minimization of `v^T H v / v^T v` (Euclidean) vs preconditioned `v^T H v / v^T G v`
/// to reach alignment `|v . v_0| >= 0.99` with the exact negative escape mode `v_0`.
fn rayleigh_mode_hvps(
    h_int: &Array2<f64>,
    g_inv_int: Option<&Array2<f64>>,
    v0_exact: &[f64],
    seed_vec: &[f64],
) -> usize {
    let k = h_int.nrows();
    let mut v = Array1::from_vec(seed_vec.to_vec());
    let vn = dot2(v.as_slice().unwrap(), v.as_slice().unwrap()).sqrt().max(1e-15);
    v /= vn;
    // Scale step by spectral radius estimate
    let (evals, _) = jacobi_sym_eigh(h_int);
    let lmax = evals.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
    let mut alpha = if g_inv_int.is_some() { 0.35 } else { 0.8 / lmax };

    // Precompute exact generalized spectral radius if preconditioned
    if let Some(ginv) = g_inv_int {
        let mut p = Array1::from_vec(vec![1.0 / (k as f64).sqrt(); k]);
        let mut rmax = 1.0_f64;
        for _ in 0..8 {
            let hp = h_int.dot(&p);
            let q = ginv.dot(&hp);
            let qn = dot2(q.as_slice().unwrap(), q.as_slice().unwrap()).sqrt().max(1e-12);
            rmax = qn;
            p = q / qn;
        }
        alpha = 0.8 / rmax.max(1e-6);
    }

    for step in 1..=200 {
        let hv = h_int.dot(&v);
        let rq = dot2(v.as_slice().unwrap(), hv.as_slice().unwrap());
        let align = dot2(v.as_slice().unwrap(), v0_exact).abs();
        if rq < 0.0 && align >= 0.985 {
            return step;
        }
        let grad = &hv - &(&v * rq);
        let dir = match g_inv_int {
            Some(ginv) => ginv.dot(&grad),
            None => grad,
        };
        let mut v_next = &v - &(&dir * alpha);
        let nrm = dot2(v_next.as_slice().unwrap(), v_next.as_slice().unwrap()).sqrt().max(1e-15);
        v_next /= nrm;
        v = v_next;
    }
    200
}

fn run_multisaddle_minmode_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });

    let csv_dir = results_dir.join("csv");
    let paths_dir = results_dir.join("paths");
    fs::create_dir_all(&csv_dir)?;

    // ------------------------------------------------------------------------
    // Part A: Sylvester's Law of Inertia & Generalized Eigenmode Conditioning
    //         on converged real UMA-S-1.1 Baker TS + LJ7 TS
    // ------------------------------------------------------------------------
    let mut w_syl = File::create(csv_dir.join("sylvester_minmode_verify.csv"))?;
    writeln!(
        w_syl,
        "system,n_atoms,k_int,n_neg_eucl,n_neg_riem,sylvester_match,lam0_eucl,mu0_riem,kappa_pos_eucl,kappa_pos_riem,cond_ratio,hvp_eucl,hvp_riem"
    )?;

    let uma_saddles = [
        ("uma_03_h2co", "03_h2co", "uma_03_h2co_soap_lbfgs_idpp.con"),
        ("uma_14_vinyl_alcohol", "14_vinyl_alcohol", "uma_14_vinyl_alcohol_soap_lbfgs_idpp.con"),
        ("uma_09_parentdielsalder", "09_parentdielsalder", "uma_09_parentdielsalder_soap_lbfgs_idpp.con"),
        ("uma_17_claisen", "17_claisen", "uma_17_claisen_soap_lbfgs_idpp.con"),
    ];

    for &(sys_tag, label, con_name) in &uma_saddles {
        let con_path = paths_dir.join(con_name);
        if !con_path.exists() {
            continue;
        }
        let frames = frames_from_con(&con_path)?;
        let (_rr, _rp, _syms, _masses, z) = load_baker_pair(&baker_root, label)?;
        let vocab = unique_sorted_z(&z);
        let n_atoms = z.len();

        let pt2 = uma_dir.join(format!("{label}.pt2"));
        let msg = format!(
            "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
            pt2.display()
        );
        let surface = RgpotEngineSurface::from_capnp_text(
            &uma_so,
            &capnp_bin,
            &schema_path,
            "UmaParams",
            &msg,
            &z,
        )?;

        // Pick highest-energy interior image from the verified converged SOAP path
        let mut peak_idx = 1usize;
        let mut peak_e = f64::NEG_INFINITY;
        for (idx, fr) in frames.iter().enumerate() {
            if idx == 0 || idx + 1 == frames.len() {
                continue;
            }
            let (ev, _) = surface.eval_one(fr.positions.as_slice().unwrap())?;
            if ev > peak_e {
                peak_e = ev;
                peak_idx = idx;
            }
        }
        let x_ts = frames[peak_idx].positions.clone();
        let h_full = fd_hessian_band(&surface, &x_ts, 2e-3)?;

        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vocab,
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })?;
        let precon = DescriptorPrecon::assemble(
            &soap,
            x_ts.view(),
            Some(&z),
            CellSpec::Free,
            &DescriptorParams::default(),
        )?;
        let g_full = precon.to_dense();

        let q = internal_subspace_basis(x_ts.as_slice().unwrap());
        let k_int = q.ncols();
        let h_int = q.t().dot(&h_full).dot(&q);
        let g_int = q.t().dot(&g_full).dot(&q);

        let (e_eucl, v_eucl) = jacobi_sym_eigh(&h_int);
        let (g_vals, g_vecs) = jacobi_sym_eigh(&g_int);
        // Build G_int^{-1/2} and G_int^{-1}
        let mut g_inv_half = Array2::<f64>::zeros((k_int, k_int));
        let mut g_inv = Array2::<f64>::zeros((k_int, k_int));
        for a in 0..k_int {
            let inv_s = 1.0 / g_vals[a].max(1e-12).sqrt();
            let inv_v = 1.0 / g_vals[a].max(1e-12);
            for r in 0..k_int {
                for c in 0..k_int {
                    g_inv_half[[r, c]] += inv_s * g_vecs[[r, a]] * g_vecs[[c, a]];
                    g_inv[[r, c]] += inv_v * g_vecs[[r, a]] * g_vecs[[c, a]];
                }
            }
        }
        let h_riem = g_inv_half.dot(&h_int).dot(&g_inv_half);
        let (e_riem, _) = jacobi_sym_eigh(&h_riem);

        let n_neg_e = e_eucl.iter().filter(|&&v| v < -1e-2).count();
        let n_neg_r = e_riem.iter().filter(|&&v| v < -1e-2).count();
        let pos_e: Vec<f64> = e_eucl.iter().copied().filter(|&v| v > 1e-2).collect();
        let pos_r: Vec<f64> = e_riem.iter().copied().filter(|&v| v > 1e-2).collect();
        let kappa_e = pos_e.last().copied().unwrap_or(1.0) / pos_e.first().copied().unwrap_or(1.0);
        let kappa_r = pos_r.last().copied().unwrap_or(1.0) / pos_r.first().copied().unwrap_or(1.0);

        let v0_col: Vec<f64> = (0..k_int).map(|r| v_eucl[[r, 0]]).collect();
        let mut rng = SplitMix64(0x517cc1b7 ^ (n_atoms as u64));
        let seed_v: Vec<f64> = (0..k_int).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let hvp_e = rayleigh_mode_hvps(&h_int, None, &v0_col, &seed_v);
        let hvp_r = rayleigh_mode_hvps(&h_int, Some(&g_inv), &v0_col, &seed_v);

        writeln!(
            w_syl,
            "{sys_tag},{n_atoms},{k_int},{n_neg_e},{n_neg_r},{},{:.4e},{:.4e},{kappa_e:.2},{kappa_r:.2},{:.2},{hvp_e},{hvp_r}",
            n_neg_e == n_neg_r,
            e_eucl[0],
            e_riem[0],
            kappa_e / kappa_r.max(1e-12)
        )?;
        eprintln!(
            "  [sylvester {sys_tag}] neg={n_neg_e}=={n_neg_r} kappa: {kappa_e:.1} -> {kappa_r:.1} ({:.2}x), HVP: {hvp_e} -> {hvp_r}",
            kappa_e / kappa_r.max(1e-12)
        );
    }

    run_multisaddle_lj7_akmc(results_dir)?;
    Ok(())
}

/// Seed of the single-seed LJ7 table quoted in the paper.
const LJ7_SEED: u64 = 0x1234_5678_9abc_def0;

fn run_multisaddle_lj7_akmc(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    lj7_multisaddle(
        results_dir,
        "multisaddle_lj7_akmc.csv",
        &[LJ7_SEED],
        &[
            "cartesian_random",
            "cartesian_deflated",
            "riemannian_g_inv",
            "riemannian_deflated",
        ],
        false,
    )
}

/// The LJ7 ablation over 32 seeds (the paper's seed first) with a fifth policy,
/// `cartesian_kabsch_deflated`, that deflates the Kabsch-aligned Cartesian
/// displacement x_ts - x0 instead of a pulled-back SOAP direction.
fn run_multisaddle_lj7_seeds(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut seed_rng = SplitMix64(0x5eed_1a7e_0000_0001);
    let mut seeds = vec![LJ7_SEED];
    while seeds.len() < 32 {
        seeds.push(seed_rng.next_u64());
    }
    lj7_multisaddle(
        results_dir,
        "multisaddle_lj7_seeds.csv",
        &seeds,
        &[
            "cartesian_random",
            "cartesian_deflated",
            "cartesian_kabsch_deflated",
            "riemannian_g_inv",
            "riemannian_deflated",
            "metric_dimer",
            "metric_dimer_deflated",
        ],
        true,
    )
}

/// a.b, or a^T G b when `in_metric`.
fn metric_dot(in_metric: bool, g: &DescriptorPrecon, a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    if in_metric {
        dot2(a.as_slice().unwrap(), g.apply(b.view()).as_slice().unwrap())
    } else {
        dot2(a.as_slice().unwrap(), b.as_slice().unwrap())
    }
}

/// Orthonormal rigid translations and rotations of a free cluster at x, one
/// per row (fewer when the cluster is linear).
fn rigid_modes(x: ArrayView1<'_, f64>) -> Array2<f64> {
    let n = x.len() / 3;
    let mut c = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            c[k] += x[3 * i + k] / n as f64;
        }
    }
    let mut raw: Vec<Array1<f64>> = Vec::with_capacity(6);
    for k in 0..3 {
        let mut t = Array1::<f64>::zeros(3 * n);
        for i in 0..n {
            t[3 * i + k] = 1.0;
        }
        raw.push(t);
    }
    for axis in 0..3 {
        let mut r = Array1::<f64>::zeros(3 * n);
        for i in 0..n {
            let d = [x[3 * i] - c[0], x[3 * i + 1] - c[1], x[3 * i + 2] - c[2]];
            // e_axis x d
            let w = match axis {
                0 => [0.0, -d[2], d[1]],
                1 => [d[2], 0.0, -d[0]],
                _ => [-d[1], d[0], 0.0],
            };
            r[3 * i] = w[0];
            r[3 * i + 1] = w[1];
            r[3 * i + 2] = w[2];
        }
        raw.push(r);
    }
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(6);
    for mut v in raw {
        for b in &basis {
            let c = v.dot(b);
            v = &v - &(b * c);
        }
        let nv = v.dot(&v).sqrt();
        if nv > 1e-8 {
            basis.push(v / nv);
        }
    }
    let mut out = Array2::<f64>::zeros((basis.len(), 3 * n));
    for (row, b) in basis.iter().enumerate() {
        out.row_mut(row).assign(b);
    }
    out
}

/// Eigenvalues and eigenvectors (columns) of a small symmetric matrix by
/// cyclic Jacobi.
fn jacobi_eigh(a: &Array2<f64>) -> (Array1<f64>, Array2<f64>) {
    let n = a.nrows();
    let mut m = a.clone();
    let mut v = Array2::<f64>::eye(n);
    let scale: f64 = m.iter().map(|x| x * x).sum::<f64>().max(1e-300);
    for _ in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += m[[i, j]] * m[[i, j]];
            }
        }
        if off < 1e-30 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if m[[p, q]].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[[q, q]] - m[[p, p]]) / (2.0 * m[[p, q]]);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[[k, p]], m[[k, q]]);
                    m[[k, p]] = c * mkp - s * mkq;
                    m[[k, q]] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[[p, k]], m[[q, k]]);
                    m[[p, k]] = c * mpk - s * mqk;
                    m[[q, k]] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[[k, p]], v[[k, q]]);
                    v[[k, p]] = c * vkp - s * vkq;
                    v[[k, q]] = s * vkp + c * vkq;
                }
            }
        }
    }
    (Array1::from_iter((0..n).map(|i| m[[i, i]])), v)
}

/// Lower Cholesky factor of a symmetric positive-definite matrix.
fn cholesky_lower(a: &Array2<f64>) -> Option<Array2<f64>> {
    let n = a.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut d = a[[j, j]];
        for k in 0..j {
            d -= l[[j, k]] * l[[j, k]];
        }
        if !(d > 0.0) || !d.is_finite() {
            return None;
        }
        let djj = d.sqrt();
        l[[j, j]] = djj;
        for i in (j + 1)..n {
            let mut v = a[[i, j]];
            for k in 0..j {
                v -= l[[i, k]] * l[[j, k]];
            }
            l[[i, j]] = v / djj;
        }
    }
    Some(l)
}

/// Solve L z = b for lower-triangular L.
fn solve_lower(l: &Array2<f64>, b: ArrayView1<'_, f64>) -> Array1<f64> {
    let n = b.len();
    let mut z = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= l[[i, k]] * z[k];
        }
        z[i] = v / l[[i, i]];
    }
    z
}

/// Solve L^T z = b for lower-triangular L.
fn solve_lower_t(l: &Array2<f64>, b: ArrayView1<'_, f64>) -> Array1<f64> {
    let n = b.len();
    let mut z = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut v = b[i];
        for k in (i + 1)..n {
            v -= l[[k, i]] * z[k];
        }
        z[i] = v / l[[i, i]];
    }
    z
}

/// A Cartesian surface seen in whitened coordinates y = L^T (x - x0), with
/// G = L L^T a fixed metric. Euclidean lengths in y are G-lengths in x, the
/// gradient is L^{-1} g and the Hessian L^{-1} H L^{-T}, whose inertia
/// equals that of H (Sylvester), so a Euclidean min-mode search here is a
/// G-metric search with the same saddles and Morse indices.
struct WhitenedSurface<'a, S> {
    inner: &'a S,
    x0: Array1<f64>,
    l: Array2<f64>,
}

impl<'a, S> WhitenedSurface<'a, S> {
    fn new(inner: &'a S, x0: Array1<f64>, l: Array2<f64>) -> Self {
        Self { inner, x0, l }
    }

    fn to_cartesian(&self, y: ArrayView1<'_, f64>) -> Array1<f64> {
        &self.x0 + &solve_lower_t(&self.l, y)
    }
}

impl<S: PointSurface> PointSurface for WhitenedSurface<'_, S> {
    fn eval(&self, y: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let x = self.to_cartesian(y);
        let (e, g) = self.inner.eval(x.view())?;
        Ok((e, solve_lower(&self.l, g.view())))
    }

    fn hessian_vector(
        &self,
        y: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let x = self.to_cartesian(y);
        let u = solve_lower_t(&self.l, v);
        Ok(self
            .inner
            .hessian_vector(x.view(), u.view())?
            .map(|hu| solve_lower(&self.l, hu.view())))
    }

    fn excluded_modes(&self, y: ArrayView1<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        let x = self.to_cartesian(y);
        // Rigid translations and rotations at x, plus any the surface names.
        // A Cartesian direction r is the direction L^T r in y.
        let inner = self.inner.excluded_modes(x.view())?;
        let rigid = rigid_modes(x.view());
        let mut modes = Array2::<f64>::zeros((rigid.nrows() + inner.nrows(), x.len()));
        modes.slice_mut(ndarray::s![..rigid.nrows(), ..]).assign(&rigid);
        if inner.nrows() > 0 {
            modes.slice_mut(ndarray::s![rigid.nrows().., ..]).assign(&inner);
        }
        Ok(modes.dot(&self.l))
    }
}

/// Rotation-and-translation alignment of `x` onto `reference` (Horn's
/// quaternion form of the Kabsch problem), returned in the reference frame.
fn kabsch_align(x: ArrayView1<'_, f64>, reference: ArrayView1<'_, f64>) -> Array1<f64> {
    let n = x.len() / 3;
    let centroid = |v: ArrayView1<'_, f64>| {
        let mut c = [0.0; 3];
        for i in 0..n {
            for k in 0..3 {
                c[k] += v[3 * i + k] / n as f64;
            }
        }
        c
    };
    let (cx, cr) = (centroid(x), centroid(reference));
    // Cross-covariance S_ab = sum_i (x_i - cx)_a (r_i - cr)_b.
    let mut sm = [[0.0_f64; 3]; 3];
    for i in 0..n {
        for a in 0..3 {
            for b in 0..3 {
                sm[a][b] += (x[3 * i + a] - cx[a]) * (reference[3 * i + b] - cr[b]);
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = sm;
    let mut q = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    // Cyclic Jacobi for the symmetric 4x4; the eigenvector of the largest
    // eigenvalue is the optimal unit quaternion.
    let mut v = [[0.0_f64; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let mut off = 0.0;
        for i in 0..4 {
            for j in (i + 1)..4 {
                off += q[i][j] * q[i][j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..4 {
            for r in (p + 1)..4 {
                if q[p][r].abs() < 1e-300 {
                    continue;
                }
                let theta = (q[r][r] - q[p][p]) / (2.0 * q[p][r]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..4 {
                    let (qkp, qkr) = (q[k][p], q[k][r]);
                    q[k][p] = c * qkp - sn * qkr;
                    q[k][r] = sn * qkp + c * qkr;
                }
                for k in 0..4 {
                    let (qpk, qrk) = (q[p][k], q[r][k]);
                    q[p][k] = c * qpk - sn * qrk;
                    q[r][k] = sn * qpk + c * qrk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkr) = (row[p], row[r]);
                    row[p] = c * vkp - sn * vkr;
                    row[r] = sn * vkp + c * vkr;
                }
            }
        }
    }
    let imax = (0..4).max_by(|&a, &b| q[a][a].total_cmp(&q[b][b])).unwrap_or(0);
    let (w, qx, qy, qz) = (v[0][imax], v[1][imax], v[2][imax], v[3][imax]);
    let rot = [
        [w * w + qx * qx - qy * qy - qz * qz, 2.0 * (qx * qy - w * qz), 2.0 * (qx * qz + w * qy)],
        [2.0 * (qx * qy + w * qz), w * w - qx * qx + qy * qy - qz * qz, 2.0 * (qy * qz - w * qx)],
        [2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx), w * w - qx * qx - qy * qy + qz * qz],
    ];
    let mut out = Array1::<f64>::zeros(x.len());
    for i in 0..n {
        let d = [x[3 * i] - cx[0], x[3 * i + 1] - cx[1], x[3 * i + 2] - cx[2]];
        for a in 0..3 {
            out[3 * i + a] = cr[a] + rot[a][0] * d[0] + rot[a][1] * d[1] + rot[a][2] * d[2];
        }
    }
    out
}

fn lj7_multisaddle(
    results_dir: &Path,
    file_name: &str,
    seeds: &[u64],
    policies: &[&str],
    seed_column: bool,
) -> Result<(), Box<dyn Error>> {
    let csv_dir = results_dir.join("csv");
    fs::create_dir_all(&csv_dir)?;

    // ------------------------------------------------------------------------
    // Part B: Multi-Saddle Single-Ended Basin Escape on LJ7 (D5h minimum)
    //         2x2 factorial ablation for eOn / aKMC / AMSEL:
    //         {Cartesian, Riemannian G_lambda^{-1}} x {undeflated, SOAP-deflated},
    //         36 launches per policy; the seeded stage adds a Kabsch control
    //         and the metric dimers.
    // ------------------------------------------------------------------------
    let mut w_ms = File::create(csv_dir.join(file_name))?;
    if seed_column {
        write!(w_ms, "seed,")?;
    }
    writeln!(
        w_ms,
        "policy,launch_idx,converged,is_index1,n_neg,force_calls,cum_force_calls,barrier_dE,is_new_mechanism,cum_unique_mechanisms,wall_ms"
    )?;

    let (x0_d5h, _) = make_lj7_endpoints();
    let n_atoms = 7usize;
    let n_dof = 21usize;
    let pt_lj = BandPointSurface {
        inner: &LjClusterSurface,
        exclude_rigid: true,
    };
    let (e0_d5h, _) = pt_lj.eval(x0_d5h.view())?;

    let soap_lj_metric = SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.35,
        species_vocab: vec![1],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    })?;
    let soap_lj_global = SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.35,
        species_vocab: vec![1],
        aggregation: Aggregation::SystemMean,
        ..Default::default()
    })?;
    let z_lj = vec![1u32; n_atoms];
    let eval_soap_global = |x: &[f64]| -> Result<Array1<f64>, Box<dyn Error>> {
        let pos: Vec<[f64; 3]> = (0..n_atoms)
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect();
        let sys = SystemView::new(&pos, Some(&z_lj), CellSpec::Free, None)?;
        Ok(Array1::from_vec(soap_lj_global.compute(&sys)?))
    };
    let eval_soap_peratom = |x: &[f64]| -> Result<(Array1<f64>, Array2<f64>), Box<dyn Error>> {
        let pos: Vec<[f64; 3]> = (0..n_atoms)
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect();
        let sys = SystemView::new(&pos, Some(&z_lj), CellSpec::Free, None)?;
        let (p, j) = soap_lj_metric.compute_with_jacobian(&sys)?;
        Ok((Array1::from_vec(p), j))
    };
    let (p0, j0) = eval_soap_peratom(x0_d5h.as_slice().unwrap())?;
    let precon_x0 = DescriptorPrecon::assemble(
        &soap_lj_metric,
        x0_d5h.view(),
        Some(&z_lj),
        CellSpec::Free,
        &DescriptorParams::default(),
    )?;
    let mut rigid_ws = RigidWorkspace::new();
    let rigid_req = RigidRequest {
        pos: x0_d5h.as_slice().unwrap(),
        masses: None,
        mass_weighted_coords: false,
        mass_metric: false,
        mode: RigidMode::Auto,
        pbc: [false; 3],
        frozen: None,
        broken_translation: [false; 3],
        broken_rotation: [false; 3],
    };

    // G = L L^T at the minimum, for the policies whose dimer runs in G.
    let l_chol = cholesky_lower(&precon_x0.to_dense()).ok_or("metric Cholesky failed")?;

    let n_launches = 36usize;
    let push_amp = 0.38_f64;
    let mm_cfg = MinModeConfig::default()
        .with_kind(MinModeKind::Lanczos)
        .with_force_tol(1e-3)
        .with_max_move(0.12)
        .with_dr(1e-3)
        .with_krylov_dim(14);
    let si_check = SaddleIndexCheck::default()
        .with_negative_tol(1e-2)
        .with_max_actions(40);
    let fixed_lj = vec![false; n_atoms];

    // The metric dimer measures steps in G. A y-step of length s moves the
    // atoms by up to s / sqrt(lam_min) and a y-gradient bound b bounds the
    // Cartesian gradient by b sqrt(lam_max), over the internal eigenvectors of
    // G (rigid motion is excluded from the search). Scaling the step cap and
    // finite-difference step by sqrt(lam_min) and the force tolerance by
    // 1/sqrt(lam_max) keeps every Cartesian limit of mm_cfg.
    let (g_evals, g_evecs) = jacobi_eigh(&precon_x0.to_dense());
    let rigid_x0 = rigid_modes(x0_d5h.view());
    let internal: Vec<f64> = (0..n_dof)
        .filter(|&k| {
            let v = g_evecs.column(k);
            let overlap: f64 = rigid_x0.rows().into_iter().map(|r| r.dot(&v).powi(2)).sum();
            overlap < 0.5
        })
        .map(|k| g_evals[k])
        .collect();
    let lam_min = internal.iter().copied().fold(f64::INFINITY, f64::min);
    let lam_max = internal.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "  [multisaddle] G at x0: {} internal eigenvalues in [{lam_min:.4e}, {lam_max:.4e}], all {:?}",
        internal.len(),
        g_evals.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>()
    );
    // The step cap is a length in y. RGDESC_MDIMER_STEP picks the G
    // eigenvalue whose square root converts the Cartesian cap into y: min
    // keeps every Cartesian step within the cap, max lets the softest
    // direction move furthest, geo sits between. RGDESC_MDIMER_ITERS sets
    // the iteration budget. On the 32-seed LJ7 table min with 400 iterations
    // is the only setting that finds saddles (geo and max find at most one
    // per seed, and every setting with 140 iterations, the Euclidean dimer's
    // budget, finds none), so it is the default.
    let step_lam = match std::env::var("RGDESC_MDIMER_STEP").as_deref() {
        Ok("max") => lam_max,
        Ok("geo") => (lam_min * lam_max).sqrt(),
        _ => lam_min,
    };
    let mdimer_iters: usize = std::env::var("RGDESC_MDIMER_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    let mm_cfg_metric = MinModeConfig::default()
        .with_kind(MinModeKind::Lanczos)
        .with_force_tol(1e-3 / lam_max.sqrt())
        .with_max_move(0.12 * step_lam.sqrt())
        .with_dr(1e-3 * lam_min.sqrt())
        .with_krylov_dim(14);

    for &seed in seeds {
    for &policy in policies {
        let mut rng = SplitMix64(seed);
        let mut cum_calls = 0usize;
        // Catalog of discovered mechanisms: (barrier_dE, soap_vector, pulled_back_escape_dir)
        let mut catalog: Vec<(f64, Array1<f64>, Array1<f64>)> = Vec::new();
        let whitened = matches!(policy, "metric_dimer" | "metric_dimer_deflated");
        let use_metric = whitened || matches!(policy, "riemannian_g_inv" | "riemannian_deflated");
        let use_deflation = matches!(
            policy,
            "cartesian_deflated"
                | "cartesian_kabsch_deflated"
                | "riemannian_deflated"
                | "metric_dimer_deflated"
        );

        for launch in 1..=n_launches {
            // Draw deterministic Gaussian-like vector in R^{21} via Box-Muller
            let mut zvec = vec![0.0_f64; n_dof];
            for k in (0..n_dof).step_by(2) {
                let u1 = rng.uniform(1e-6, 1.0);
                let u2 = rng.uniform(0.0, std::f64::consts::TAU);
                let r = (-2.0 * u1.ln()).sqrt();
                zvec[k] = r * u2.cos();
                if k + 1 < n_dof {
                    zvec[k + 1] = r * u2.sin();
                }
            }
            rigid_ws.project(&mut zvec, &rigid_req);

            let mut dir = {
                let rhs = Array1::from_vec(zvec);
                let mut sol = if use_metric {
                    precon_x0
                        .solve(rhs.view())
                        .ok_or("precon_x0 pcg solve failed")?
                } else {
                    rhs
                };
                if use_deflation {
                    // Project out already-discovered mechanism directions
                    // (Gram-Schmidt), in G for the metric policies so the
                    // deflation uses the same inner product as the launch.
                    let undeflated = sol.clone();
                    for (_, _, prev_d) in &catalog {
                        let c = metric_dot(use_metric, &precon_x0, &sol, prev_d);
                        sol = &sol - &(prev_d * c);
                    }
                    // Once the stored directions span the internal space the
                    // remainder is roundoff; launch undeflated instead.
                    let left = metric_dot(use_metric, &precon_x0, &sol, &sol).sqrt();
                    let full = metric_dot(use_metric, &precon_x0, &undeflated, &undeflated).sqrt();
                    if left < 1e-6 * full.max(1e-300) {
                        sol = undeflated;
                    }
                }
                if let Some(sl) = sol.as_slice_mut() {
                    rigid_ws.project(sl, &rigid_req);
                }
                sol
            };
            let dn = dot2(dir.as_slice().unwrap(), dir.as_slice().unwrap()).sqrt().max(1e-12);
            dir /= dn;

            let x_init = &x0_d5h + &(&dir * push_amp);
            let mode_init = dir.clone();

            let counter = CountingSurface::new(LjClusterSurface);
            let t0 = Instant::now();
            // The metric dimers run the same min-mode search in coordinates
            // y = L^T (x - x0) with G = L L^T, so the dimer measures lengths,
            // curvature and the lowest mode in G; the launch is the same
            // Cartesian push as the matching Riemannian policy.
            let (rep, x_fin) = if whitened {
                let ws = WhitenedSurface::new(&counter, x0_d5h.clone(), l_chol.clone());
                let y_init = l_chol.t().dot(&(&dir * push_amp));
                let mut y_mode = l_chol.t().dot(&dir);
                let yn = dot2(y_mode.as_slice().unwrap(), y_mode.as_slice().unwrap())
                    .sqrt()
                    .max(1e-12);
                y_mode /= yn;
                let mut sess = MinModeSession::new(mm_cfg_metric.clone(), y_init, y_mode)?;
                let rep = sess.run(&ws, mdimer_iters)?;
                let x_fin = ws.to_cartesian(sess.position());
                (rep, x_fin)
            } else {
                let mut sess = MinModeSession::new(mm_cfg.clone(), x_init, mode_init)?;
                let rep = sess.run(&counter, 140)?;
                let x_fin = sess.position().to_owned();
                (rep, x_fin)
            };
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let calls = counter.calls();
            cum_calls += calls;

            let conv = rep.status == MinModeStatus::Converged;
            let (e_fin, _) = pt_lj.eval(x_fin.view())?;
            let barrier = e_fin - e0_d5h;

            let (n_neg, is_idx1) = if conv && barrier > 0.05 && barrier < 4.0 {
                match saddle_index(&si_check, &pt_lj, x_fin.view(), None, None, &fixed_lj) {
                    Ok(si) => (si.index as i64, si.index == 1),
                    Err(_) => (-1, false),
                }
            } else {
                (-1, false)
            };

            let mut is_new = false;
            if is_idx1 {
                let p_ts_glob = eval_soap_global(x_fin.as_slice().unwrap())?;
                let duplicate = catalog.iter().any(|(eb, pb, _)| {
                    let de = (barrier - *eb).abs();
                    let diff = &p_ts_glob - pb;
                    let dp = dot2(diff.as_slice().unwrap(), diff.as_slice().unwrap()).sqrt();
                    de < 0.015 && dp < 0.15
                });
                if !duplicate {
                    is_new = true;
                    // Pull back per-atom SOAP escape vector dp = p_ts - p0 into tangent space at x0:
                    // Euclidean J_0^T dp for cartesian_deflated, G_lambda^{-1} J_0^T dp for riemannian_deflated.
                    // cartesian_kabsch_deflated: the Kabsch-aligned displacement x_ts - x0.
                    let mut esc = if policy == "cartesian_kabsch_deflated" {
                        &kabsch_align(x_fin.view(), x0_d5h.view()) - &x0_d5h
                    } else {
                    let (p_ts_pa, _) = eval_soap_peratom(x_fin.as_slice().unwrap())?;
                    let dp = &p_ts_pa - &p0;
                    let jt_dp = j0.t().dot(&dp);
                    if use_metric {
                        precon_x0
                            .solve(jt_dp.view())
                            .ok_or("precon_x0 pcg solve failed")?
                    } else {
                        jt_dp
                    }
                    };
                    if let Some(sl) = esc.as_slice_mut() {
                        rigid_ws.project(sl, &rigid_req);
                    }
                    // Orthonormalize against existing catalog escape directions,
                    // in G for the metric policies.
                    for (_, _, prev_d) in &catalog {
                        let c = metric_dot(use_metric, &precon_x0, &esc, prev_d);
                        esc = &esc - &(prev_d * c);
                    }
                    let en = metric_dot(use_metric, &precon_x0, &esc, &esc).sqrt();
                    if en > 1e-8 {
                        esc /= en;
                        catalog.push((barrier, p_ts_glob, esc));
                    } else {
                        catalog.push((barrier, p_ts_glob, Array1::zeros(n_dof)));
                    }
                }
            }

            if seed_column {
                write!(w_ms, "{seed:#018x},")?;
            }
            writeln!(
                w_ms,
                "{policy},{launch},{conv},{is_idx1},{n_neg},{calls},{cum_calls},{barrier:.6},{is_new},{},{wall_ms:.2}",
                catalog.len()
            )?;
        }
        eprintln!(
            "  [multisaddle {policy} seed {seed:#018x}] unique_index1={} total_calls={cum_calls}",
            catalog.len()
        );
    }
    }

    Ok(())
}

fn dmat_rmsd(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let n = a.len() / 3;
    if n < 2 {
        return 0.0;
    }
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let da = ((a[3 * i] - a[3 * j]).powi(2)
                + (a[3 * i + 1] - a[3 * j + 1]).powi(2)
                + (a[3 * i + 2] - a[3 * j + 2]).powi(2))
            .sqrt();
            let db = ((b[3 * i] - b[3 * j]).powi(2)
                + (b[3 * i + 1] - b[3 * j + 1]).powi(2)
                + (b[3 * i + 2] - b[3 * j + 2]).powi(2))
            .sqrt();
            sum_sq += (da - db).powi(2);
            count += 1;
        }
    }
    (sum_sq / (count as f64)).sqrt()
}

fn atom_bond_dist(x: ArrayView1<'_, f64>, i: usize, j: usize) -> f64 {
    ((x[3 * i] - x[3 * j]).powi(2)
        + (x[3 * i + 1] - x[3 * j + 1]).powi(2)
        + (x[3 * i + 2] - x[3 * j + 2]).powi(2))
    .sqrt()
}

/// Stage 11: SOTA Audit Benchmarks
///   A. Full 0..180 deg rigid endpoint rotation sweep (`rotation_invariance_sweep.csv`)
///   B. Exact steepest-descent IRC connectivity check for UMA Claisen SOAP vs Cartesian saddles (`claisen_irc_verify.csv`)
fn run_sota_audit_benchmarks(results_dir: &Path) -> Result<(), Box<dyn Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let capnp_bin = std::env::var("RGPOT_CAPNP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin/capnp")
        });
    let schema_path = std::env::var("RGPOT_SCHEMA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/OmniPotentRPC/rgpot/CppCore/rgpot/rpc/Potentials.capnp")
        });
    let uma_so = std::env::var("RGPOT_UMA_SO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so")
        });
    let baker_root = std::env::var("BAKER_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc")
        });
    let uma_dir = std::env::var("UMA_BAKER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(&home)
                .join("Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr")
        });

    let csv_dir = results_dir.join("csv");
    let con_dir = results_dir.join("paths");
    fs::create_dir_all(&csv_dir)?;
    fs::create_dir_all(&con_dir)?;

    // Part A: Rigid endpoint rotation invariance sweep across 0..180 deg
    let mut w_rot = File::create(csv_dir.join("rotation_invariance_sweep.csv"))?;
    writeln!(
        w_rot,
        "system,angle_deg,method,converged,steps,force_calls,max_force,barrier,wall_ms,saddle_index,lambda0"
    )?;
    let angles = [0.0_f64, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0];
    for label in ["01_hcn", "03_h2co"] {
        let (raw_r, raw_p, _symbols, _masses, z) = load_baker_pair(&baker_root, label)?;
        let vocab = unique_sorted_z(&z);
        let pt2 = uma_dir.join(format!("{label}.pt2"));
        let msg = format!(
            "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
            pt2.display()
        );
        let surface = RgpotEngineSurface::from_capnp_text(
            &uma_so,
            &capnp_bin,
            &schema_path,
            "UmaParams",
            &msg,
            &z,
        )?;
        let (r_opt, _er) = relax_endpoint_tol(&surface, &raw_r, 300, 1e-2, 2e-2);
        let (p_opt, _ep) = relax_endpoint_tol(&surface, &raw_p, 300, 1e-2, 2e-2);
        let soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vocab,
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })?);
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

        let force_tol = 3e-2;
        let max_steps = 250usize;
        for &deg in &angles {
            let p_use = if deg == 0.0 {
                p_opt.clone()
            } else {
                rotate_flat_z(&p_opt, deg)
            };
            let init = match idpp_path(r_opt.view(), p_use.view(), 7, None, &IdppConfig::default()) {
                Ok(path) => path,
                Err(_) => linear_path(r_opt.view(), p_use.view(), 7, None)?,
            };

            // Cartesian CI-NEB (unaligned and Kabsch)
            for (mname, kabsch) in [("cartesian_cineb", false), ("cartesian_kabsch", true)] {
                let t0 = Instant::now();
                let counter = CountingSurface::new(RefSurface(&surface));
                let cfg = BandConfig::default()
                    .with_max_move(0.08)
                    .with_min_mode(None)
                    .with_force_tol(force_tol)
                    .with_remove_rotation_and_translation(kabsch);
                let mut sess = BandSession::new(cfg, init.clone())?;
                let mut steps = 0usize;
                let mut conv = false;
                let mut max_f = f64::NAN;
                for _ in 0..max_steps {
                    match sess.step(&counter) {
                        Ok(rep) => {
                            steps = rep.iteration;
                            max_f = rep.max_force;
                            if rep.status == BandStatus::Converged {
                                conv = true;
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut energies = Array1::<f64>::zeros(init.nrows());
                let mut grads = Array2::<f64>::zeros(init.raw_dim());
                let _ = surface.eval(sess.positions(), &mut energies, &mut grads);
                let barrier = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max) - energies[0];
                let (sidx, lam0) = if conv {
                    certify_peak_saddle(&surface, sess.positions(), energies.as_slice().unwrap(), &[], true)
                } else {
                    ("NA".into(), "NaN".into())
                };
                writeln!(
                    w_rot,
                    "uma_{label},{deg:.0},{mname},{conv},{steps},{},{max_f:.4e},{barrier:.6},{wall_ms:.2},{sidx},{lam0}",
                    counter.calls()
                )?;
            }

            // Descriptor OAS NEB (SOAP and MorsePair)
            for (dname, desc) in [("soap_oas", &soap), ("morse_oas", &morse)] {
                let t0 = Instant::now();
                let counter = CountingSurface::new(RefSurface(&surface));
                let metric = DescriptorMetricConfig {
                    damping: 0.0,
                    manifold_tangent_projection: true,
                    energy_weighted_springs: true,
                    climbing_image: true,
                    ci_trigger_force: 1.0,
                    force_tol,
                    max_move: 0.08,
                    step_size: 0.03,
                    remove_translation: true,
                    ..Default::default()
                };
                let mut sess = DescriptorBandSession::new(
                    Arc::clone(desc),
                    metric,
                    init.clone(),
                    Some(z.clone()),
                    None,
                )?
                .with_lbfgs_history(10)
                .with_scale_normalized_damping(true);
                match sess.run(&counter, max_steps) {
                    Ok(rep) => {
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        let barrier = rep.energies.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                            - rep.energies[0];
                        let (sidx, lam0) = if rep.converged {
                            certify_peak_saddle(&surface, sess.positions(), &rep.energies, &[], true)
                        } else {
                            ("NA".into(), "NaN".into())
                        };
                        writeln!(
                            w_rot,
                            "uma_{label},{deg:.0},{dname},{},{},{},{:.4e},{barrier:.6},{wall_ms:.2},{sidx},{lam0}",
                            rep.converged,
                            rep.steps,
                            counter.calls(),
                            rep.max_force
                        )?;
                    }
                    Err(_) => {
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        writeln!(
                            w_rot,
                            "uma_{label},{deg:.0},{dname},false,0,{},NaN,NaN,{wall_ms:.2},NA,NaN",
                            counter.calls()
                        )?;
                    }
                }
            }
            eprintln!("  [rot_sweep uma_{label}] deg={deg:.0} done");
        }
    }

    // Part B: Exact IRC endpoint connectivity check for Claisen SOAP (1.342 eV) vs Cartesian (2.264 eV) saddles
    let mut w_irc = File::create(csv_dir.join("claisen_irc_verify.csv"))?;
    writeln!(
        w_irc,
        "saddle_source,e_ts_eV,barrier_eV,ts_max_force,n_neg_eig,lambda0,c2_o5_ts,c3_o5_ts,c0_c4_ts,e_plus_eV,e_minus_eV,dmat_plus_to_r,dmat_plus_to_p,dmat_minus_to_r,dmat_minus_to_p,connects_reactant_product"
    )?;
    {
        let label = "17_claisen";
        let (raw_r, raw_p, _symbols, _masses, z) = load_baker_pair(&baker_root, label)?;
        let pt2 = uma_dir.join(format!("{label}.pt2"));
        let msg = format!(
            "(modelPath = \"{}\", device = \"cpu\", taskName = \"omol\", charge = 0, spin = 1, intraopThreads = 4, interopThreads = 1)",
            pt2.display()
        );
        let surface = RgpotEngineSurface::from_capnp_text(
            &uma_so,
            &capnp_bin,
            &schema_path,
            "UmaParams",
            &msg,
            &z,
        )?;
        let (r_opt, er) = relax_endpoint_tol(&surface, &raw_r, 300, 1e-2, 2e-2);
        let (p_opt, ep) = relax_endpoint_tol(&surface, &raw_p, 300, 1e-2, 2e-2);
        let n_atoms = z.len();
        let n_dof = 3 * n_atoms;

        let saddle_files = [
            ("soap_oas_saddle", con_dir.join("uma_17_claisen_soap_lbfgs_idpp.con")),
            ("ace_oas_saddle", con_dir.join("uma_17_claisen_ace_lbfgs_idpp.con")),
            ("morse_oas_saddle", con_dir.join("uma_17_claisen_morse_pair_lbfgs_idpp.con")),
            ("cartesian_saddle", con_dir.join("uma_17_claisen_cartesian_cineb_idpp.con")),
        ];
        for (tag, path) in &saddle_files {
            if !path.exists() {
                eprintln!("  [claisen_irc] skipping missing {}", path.display());
                continue;
            }
            let frames = frames_from_con(path)?;
            let mut best_e = f64::NEG_INFINITY;
            let mut best_x = Array1::<f64>::zeros(n_dof);
            for (idx, fr) in frames.iter().enumerate() {
                if idx == 0 || idx + 1 == frames.len() {
                    continue;
                }
                let (e, _) = surface.eval_one(fr.positions.as_slice().unwrap())?;
                if e > best_e {
                    best_e = e;
                    best_x = fr.positions.clone();
                }
            }
            let (e_ts, g_ts) = surface.eval_one(best_x.as_slice().unwrap())?;
            let mut ts_max_f = 0.0_f64;
            for a in 0..n_atoms {
                let f = (g_ts[3 * a].powi(2) + g_ts[3 * a + 1].powi(2) + g_ts[3 * a + 2].powi(2)).sqrt();
                ts_max_f = ts_max_f.max(f);
            }
            // Finite-difference Hessian projected onto horizontal (non-rigid) subspace
            let h_cart = fd_hessian_band(&surface, &best_x, 1e-3)?;
            let z_mat = internal_subspace_basis(best_x.as_slice().unwrap());
            let h_int = z_mat.t().dot(&h_cart.dot(&z_mat));
            let (evals, evecs) = jacobi_sym_eigh(&h_int);
            let n_neg = evals.iter().filter(|&&v| v < -1e-3).count();
            let lambda0 = evals.first().copied().unwrap_or(f64::NAN);
            let v0_cart = z_mat.dot(&evecs.column(0));
            let mut max_atom_disp = 0.0_f64;
            for a in 0..n_atoms {
                let d = (v0_cart[3 * a].powi(2) + v0_cart[3 * a + 1].powi(2) + v0_cart[3 * a + 2].powi(2)).sqrt();
                max_atom_disp = max_atom_disp.max(d);
            }
            let step_scale = if max_atom_disp > 1e-12 { 0.05 / max_atom_disp } else { 0.05 };
            let x_plus_init = &best_x + &(&v0_cart * step_scale);
            let x_minus_init = &best_x - &(&v0_cart * step_scale);
            let (end_plus, e_plus) = relax_endpoint_tol(&surface, &x_plus_init, 500, 1e-2, 2e-2);
            let (end_minus, e_minus) = relax_endpoint_tol(&surface, &x_minus_init, 500, 1e-2, 2e-2);

            let dp_r = dmat_rmsd(end_plus.view(), r_opt.view());
            let dp_p = dmat_rmsd(end_plus.view(), p_opt.view());
            let dm_r = dmat_rmsd(end_minus.view(), r_opt.view());
            let dm_p = dmat_rmsd(end_minus.view(), p_opt.view());
            let connects = ((dp_r < 0.15 && (e_plus - er).abs() < 0.05)
                && (dm_p < 0.15 && (e_minus - ep).abs() < 0.05))
                || ((dp_p < 0.15 && (e_plus - ep).abs() < 0.05)
                    && (dm_r < 0.15 && (e_minus - er).abs() < 0.05));

            let c2_o5 = atom_bond_dist(best_x.view(), 2, 5);
            let c3_o5 = atom_bond_dist(best_x.view(), 3, 5);
            let c0_c4 = atom_bond_dist(best_x.view(), 0, 4);
            writeln!(
                w_irc,
                "{tag},{e_ts:.6},{:.6},{ts_max_f:.4e},{n_neg},{lambda0:.6},{c2_o5:.4},{c3_o5:.4},{c0_c4:.4},{e_plus:.6},{e_minus:.6},{dp_r:.4},{dp_p:.4},{dm_r:.4},{dm_p:.4},{connects}",
                e_ts - er
            )?;
            eprintln!(
                "  [claisen_irc {tag}] barrier={:.4} eV lam0={lambda0:.4} n_neg={n_neg} connects={connects} (+: dR={dp_r:.3}/dP={dp_p:.3} E={e_plus:.3}; -: dR={dm_r:.3}/dP={dm_p:.3} E={e_minus:.3}; Er={er:.3}, Ep={ep:.3})",
                e_ts - er
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut stage = "all".to_string();
    let mut results_dir = PathBuf::from("../results");
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--stage" if i + 1 < args.len() => {
                stage = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                results_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => {
                results_dir = PathBuf::from(other);
                i += 1;
            }
        }
    }

    let csv_dir = results_dir.join("csv");
    let checks_dir = results_dir.join("checks");
    fs::create_dir_all(&csv_dir)?;
    fs::create_dir_all(&checks_dir)?;

    let t_start = Instant::now();
    if stage == "scaling" || stage == "all" {
        eprintln!("[scaling] Running descriptor scaling & analytic Jacobian audit...");
        let (worst_fd, worst_inv) = run_descriptor_scaling(&csv_dir)?;
        let meta = serde_json::json!({
            "rgsaddle_version": "1.1.2-dev",
            "rgdesc_core_version": "0.1.2-dev",
            "rgdesc_conf_version": "0.1.1",
            "worst_fd_jacobian_error": worst_fd,
            "worst_e3_permutation_invariance_error": worst_inv,
            "wall_seconds": t_start.elapsed().as_secs_f64(),
        });
        fs::write(
            checks_dir.join("scaling_meta.json"),
            serde_json::to_string_pretty(&meta)? + "\n",
        )?;
        eprintln!("[scaling] worst_fd={worst_fd:.3e}, worst_inv={worst_inv:.3e}");
    }
    if stage == "pullback" || stage == "all" {
        eprintln!("[pullback] Running Riemannian pullback conditioning sweep...");
        run_pullback_conditioning(&csv_dir)?;
    }
    if stage == "neb" || stage == "all" {
        eprintln!("[neb] Running head-to-head Cartesian vs Descriptor-Space NEB suite + readcon export...");
        run_neb_comparison(&results_dir)?;
    }
    if stage == "gpridge" || stage == "all" {
        eprintln!("[gpridge] Running sparse SOAP active-region benchmark (SparseAtomEnvironments)...");
        run_gpridge_sparse_soap(&csv_dir)?;
    }
    if stage == "xtb" || stage == "all" {
        eprintln!("[xtb] Running real GFN2-xTB quantum-chemical NEB benchmarks (HCN + vinyl alcohol)...");
        run_xtb_benchmarks(&results_dir)?;
    }
    if stage == "mlip" || stage == "all" {
        eprintln!("[mlip] Running real UMA-S-1.1 (OMol) & Metatomic (PET-MAD v1.5.0) Baker NEB benchmarks...");
        run_mlip_benchmarks(&results_dir)?;
    }
    if stage == "ocineb" || stage == "all" {
        eprintln!("[ocineb] Running Cartesian OCI-NEB & Riemannian Descriptor->OCI-NEB hand-off benchmarks + landscape traces...");
        run_ocineb_benchmarks(&results_dir)?;
    }
    if stage == "rgmin" || stage == "modular_all" || stage == "all" {
        eprintln!("[rgmin] Running rgmin PreconSpec::Descriptor & DescriptorManifold (RLBFGS) local relaxation benchmarks...");
        run_rgmin_descriptor_benchmarks(&results_dir)?;
    }
    if stage == "tangent_ablation" || stage == "modular_all" || stage == "all" {
        eprintln!("[tangent_ablation] Running descriptor-space tangent/spring/DNEB modularity ablation...");
        run_tangent_spring_ablation(&results_dir)?;
    }
    if stage == "multisaddle" || stage == "modular_all" || stage == "all" {
        eprintln!("[multisaddle] Running Sylvester Morse-index verification & LJ7 multi-saddle aKMC/AMSEL discovery...");
        run_multisaddle_minmode_benchmarks(&results_dir)?;
    }
    if stage == "multisaddle_lj7_seeds" {
        eprintln!("[multisaddle_lj7_seeds] LJ7 multi-saddle ablation over 32 seeds with a Kabsch displacement deflation control...");
        run_multisaddle_lj7_seeds(&results_dir)?;
    }
    if stage == "multisaddle_lj7" {
        eprintln!("[multisaddle_lj7] Running LJ7 2x2 factorial multi-saddle aKMC/AMSEL discovery...");
        run_multisaddle_lj7_akmc(&results_dir)?;
    }
    if stage == "sota_audit" || stage == "all" {
        eprintln!("[sota_audit] Running 0..180 deg rotation-invariance sweep & Claisen IRC connectivity verification...");
        run_sota_audit_benchmarks(&results_dir)?;
    }
    eprintln!("DONE stage={stage} in {:.2}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
