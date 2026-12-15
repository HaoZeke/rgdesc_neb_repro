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
use rgmin::{FireKind, Method, RigidMode, RigidRequest, RigidWorkspace};
use rgsaddle::band::{BandConfig, BandSession, BandStatus, BandSurface, Cell};
use rgsaddle::descriptor_band::{
    DescriptorBandSession, DescriptorChart, DescriptorMetricConfig,
};
use rgsaddle::error::SaddleError;
use rgsaddle::geodesic::{GeodesicConfig, geodesic_path};
use rgsaddle::idpp::{IdppConfig, idpp_path};
use rgsaddle::io::{ConImage, ConSpecies, frames_from_con, write_band};
use rgsaddle::linear_path;
use rgsaddle::minmode::PointSurface;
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
}

struct RefSurface<'a>(&'a dyn BandSurface);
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
                        1e-3,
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
    eprintln!("DONE stage={stage} in {:.2}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
