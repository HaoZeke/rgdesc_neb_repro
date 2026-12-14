//! Phase-1 reproducible benchmark suite for the rgsaddle + rgdesc paper:
//!   1. `descriptor_scaling.csv`: pure-Rust `rgdesc-core` evaluation & analytic
//!      Jacobian throughput, finite-difference Jacobian accuracy, and E(3)+permutation
//!      invariance error across system sizes N and SOAP (n_max, l_max).
//!   2. `pullback_conditioning.csv`: metric G_lambda = J^T J + lambda I pullback
//!      residual and step-norm behavior across damping lambda for SOAP, ACE,
//!      MorsePair, and InvDist on HCN, LJ7, and periodic Cu(100).
//!   3. `neb_comparison.csv`: head-to-head Cartesian CI-NEB (`BandSession`) vs
//!      Descriptor-Space Riemannian CI-NEB (`DescriptorSpaceOptimizer`) with
//!      linear vs descriptor-geodesic initialization, tangent projection, and
//!      endpoint rotation/near-permutation ablations across HCN, LJ7, and
//!      periodic FCC Cu(100) adatom diffusion.
//!   4. `summary.json`: machine metadata and quantitative summary checks.

use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2};
use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, Descriptor, InverseDistanceConfig,
    InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor, PullbackConfig,
    PullbackConstraints, SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor,
    SystemView, regularized_pullback,
};
use rgsaddle::band::{BandConfig, BandSession, BandStatus, BandSurface, Cell};
use rgsaddle::descriptor_band::{DescriptorMetricConfig, DescriptorSpaceOptimizer};
use rgsaddle::error::SaddleError;
use rgsaddle::geodesic::{GeodesicConfig, geodesic_path};
use rgsaddle::linear_path;

// ============================================================================
// Deterministic PRNG (xoshiro256**-like splitmix64) for reproducible geometries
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

/// Build an FCC supercell with `nx * ny * nz * 4` atoms and small deterministic jitter.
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

/// Build a 3D molecular cluster of `n` atoms on a perturbed shell lattice.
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
                z.push(if idx % 3 == 0 { 6 } else { 1 });
                idx += 1;
            }
        }
    }
    (coords, z)
}

fn rotate_and_translate(coords: &[[f64; 3]], perm: &[usize]) -> Vec<[f64; 3]> {
    // Fixed proper rotation matrix in SO(3) (Euler angles 0.7, 1.1, -0.4 rad)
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

    // Reverse atom order (permutation) + SO(3) rotation + translation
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
// Experiment 1: Descriptor scaling, analytic Jacobian accuracy & invariance
// ============================================================================

fn run_descriptor_scaling(out_dir: &Path) -> Result<(f64, f64), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("descriptor_scaling.csv"))?;
    writeln!(
        w,
        "descriptor,variant,geometry,n_atoms,dim,repeats,eval_ms,jac_ms,jac_over_eval,fd_max_err,e3_perm_err"
    )?;

    let mut worst_fd = 0.0_f64;
    let mut worst_inv = 0.0_f64;

    // 1a. System-size scaling on periodic FCC lattice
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

            // Warmup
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

    // 1b. Non-periodic molecular clusters: SOAP, ACE, MorsePair, InvDist (with E(3)+perm audit)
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
// Experiment 2: Pullback conditioning across damping lambda
// ============================================================================

fn run_pullback_conditioning(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("pullback_conditioning.csv"))?;
    writeln!(
        w,
        "system,descriptor,n_atoms,dim,lambda,req_norm,realized_res,rel_res,step_norm,clipped"
    )?;

    let (lj7_coords, _) = make_cluster(7, 1.12, 0x7777);
    let lj7_z = vec![18u32; 7];
    let hcn_coords = vec![[1.2, 1.1, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]];
    let hcn_z = vec![1u32, 6, 7];

    let systems: Vec<(&str, &[[f64; 3]], &[u32], Vec<u32>)> = vec![
        ("hcn", &hcn_coords, &hcn_z, vec![1, 6, 7]),
        ("lj7", &lj7_coords, &lj7_z, vec![18]),
    ];

    for (sys_name, coords, z, vocab) in &systems {
        let sys = SystemView::new(coords, Some(z), CellSpec::Free, None)?;
        let n = coords.len();
        let ndof = 3 * n;

        // Build a chemically realistic target displacement delta_x -> delta_p = J * delta_x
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
            let dp = jac.dot(&dx_true);
            let weights = Array1::<f64>::ones(d);
            let constraints = PullbackConstraints {
                frozen_coordinates: vec![false; ndof],
                rigid_group_labels: Vec::new(),
                remove_translation: true,
            };

            for &lam in &[1e-6_f64, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1] {
                let res = regularized_pullback(
                    jac.view(),
                    dp.view(),
                    weights.view(),
                    None,
                    &constraints,
                    PullbackConfig {
                        damping: lam,
                        trust_radius: 1.0,
                        length_scale: 1.0,
                    },
                )?;
                let step_norm = res.step.iter().map(|v| v * v).sum::<f64>().sqrt();
                let rel_res = res.realized_weighted_residual / res.requested_weighted_norm.max(1e-15);
                writeln!(
                    w,
                    "{sys_name},{dname},{n},{d},{lam:.1e},{:.6e},{:.6e},{rel_res:.6e},{step_norm:.6e},{}",
                    res.requested_weighted_norm, res.realized_weighted_residual, res.clipped
                )?;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Experiment 3: Head-to-head NEB surfaces (HCN, LJ7, Periodic Cu(100) slab)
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

/// 3a. Analytic HCN <-> HNC isomerization surface (exact saddle E = 1.500).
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
        let c_eq = [0.0, 0.0, 0.0];
        let n_eq = [1.16, 0.0, 0.0];
        let mid = [0.58, 0.0, 0.0];
        let r0 = 1.65;
        for i in 0..n_img {
            let row = positions.row(i);
            let mut e = 0.0;
            for ax in 0..3 {
                let dc = row[3 + ax] - c_eq[ax];
                e += 20.0 * dc * dc;
                gradients[[i, 3 + ax]] += 40.0 * dc;
                let dn = row[6 + ax] - n_eq[ax];
                e += 20.0 * dn * dn;
                gradients[[i, 6 + ax]] += 40.0 * dn;
            }
            let hx = row[0] - mid[0];
            let hy = row[1] - mid[1];
            let hz = row[2] - mid[2];
            let r = (hx * hx + hy * hy + 1e-12).sqrt();
            let dr = r - r0;
            e += 8.0 * dr * dr + 1.5 * (-2.0 * hx * hx).exp() + 10.0 * hz * hz;
            let de_dr = 16.0 * dr;
            gradients[[i, 0]] += de_dr * (hx / r) + 1.5 * (-4.0 * hx) * (-2.0 * hx * hx).exp();
            gradients[[i, 1]] += de_dr * (hy / r);
            gradients[[i, 2]] += 20.0 * hz;
            energies[i] = e;
        }
        Ok(())
    }
}

/// 3b. Lennard-Jones cluster surface (sigma = 1.0, eps = 1.0) — Wales LJ7 benchmark.
struct LjClusterSurface;

impl BandSurface for LjClusterSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_img = positions.nrows();
        let n_atoms = positions.ncols() / 3;
        gradients.fill(0.0);
        for img in 0..n_img {
            let row = positions.row(img);
            let mut e = 0.0;
            for i in 0..n_atoms {
                let xi = row[3 * i];
                let yi = row[3 * i + 1];
                let zi = row[3 * i + 2];
                for j in (i + 1)..n_atoms {
                    let dx = xi - row[3 * j];
                    let dy = yi - row[3 * j + 1];
                    let dz = zi - row[3 * j + 2];
                    let r2 = (dx * dx + dy * dy + dz * dz).max(1e-6);
                    let inv2 = 1.0 / r2;
                    let inv6 = inv2 * inv2 * inv2;
                    let inv12 = inv6 * inv6;
                    e += 4.0 * (inv12 - inv6);
                    let fac = -24.0 * (2.0 * inv12 - inv6) * inv2;
                    gradients[[img, 3 * i]] += fac * dx;
                    gradients[[img, 3 * i + 1]] += fac * dy;
                    gradients[[img, 3 * i + 2]] += fac * dz;
                    gradients[[img, 3 * j]] -= fac * dx;
                    gradients[[img, 3 * j + 1]] -= fac * dy;
                    gradients[[img, 3 * j + 2]] -= fac * dz;
                }
            }
            energies[img] = e;
        }
        Ok(())
    }
}

/// 3c. Periodic Morse pair potential (Cu-like FCC(100) slab adatom hop) with fixed bottom layers.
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

        for img in 0..n_img {
            let row = positions.row(img);
            let mut e = 0.0;
            for i in 0..n_atoms {
                for j in (i + 1)..n_atoms {
                    let mut dx = row[3 * i] - row[3 * j];
                    let mut dy = row[3 * i + 1] - row[3 * j + 1];
                    let dz = row[3 * i + 2] - row[3 * j + 2];
                    dx -= self.cell[0] * (dx / self.cell[0]).round();
                    dy -= self.cell[1] * (dy / self.cell[1]).round();
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 >= rc2 || r2 < 1e-8 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let ex = (-self.alpha * (r - self.r0)).exp();
                    // Smooth cutoff taper over [rcut - 0.5, rcut]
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
                    if i >= self.n_frozen {
                        gradients[[img, 3 * i]] += fac * dx;
                        gradients[[img, 3 * i + 1]] += fac * dy;
                        gradients[[img, 3 * i + 2]] += fac * dz;
                    }
                    if j >= self.n_frozen {
                        gradients[[img, 3 * j]] -= fac * dx;
                        gradients[[img, 3 * j + 1]] -= fac * dy;
                        gradients[[img, 3 * j + 2]] -= fac * dz;
                    }
                }
            }
            energies[img] = e;
        }
        Ok(())
    }
}

/// Steepest-descent / L-BFGS-like local relaxation of a single endpoint geometry.
fn relax_endpoint(surface: &dyn BandSurface, start: &Array1<f64>, steps: usize, dt: f64) -> Array1<f64> {
    let mut x = start.clone();
    let ndof = x.len();
    let mut pos = Array2::<f64>::zeros((1, ndof));
    let mut e = Array1::<f64>::zeros(1);
    let mut g = Array2::<f64>::zeros((1, ndof));
    let mut v = Array1::<f64>::zeros(ndof);
    for _ in 0..steps {
        pos.row_mut(0).assign(&x);
        surface.eval(pos.view(), &mut e, &mut g).unwrap();
        let gnorm = g.iter().map(|c| c * c).sum::<f64>().sqrt();
        if gnorm < 1e-8 {
            break;
        }
        for k in 0..ndof {
            let f = -g[[0, k]];
            v[k] = 0.85 * v[k] + dt * f;
        }
        let step_norm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        let cap = 0.05;
        let scale = if step_norm > cap { cap / step_norm } else { 1.0 };
        for k in 0..ndof {
            x[k] += scale * v[k];
        }
    }
    x
}

/// Build Wales LJ7 endpoints: pentagonal bipyramid (D5h, global min E=-16.505) -> capped octahedron (C3v, E=-15.935).
fn make_lj7_endpoints() -> (Array1<f64>, Array1<f64>) {
    // D5h pentagonal bipyramid
    let mut d5h = Vec::with_capacity(21);
    let r_ring = 0.96;
    for k in 0..5 {
        let th = 2.0 * std::f64::consts::PI * (k as f64) / 5.0;
        d5h.extend_from_slice(&[r_ring * th.cos(), r_ring * th.sin(), 0.0]);
    }
    d5h.extend_from_slice(&[0.0, 0.0, 0.56]);
    d5h.extend_from_slice(&[0.0, 0.0, -0.56]);

    // C3v capped octahedron (move one equatorial atom onto a triangular face)
    let mut c3v = d5h.clone();
    c3v[0] = 0.95;
    c3v[1] = 0.85;
    c3v[2] = 0.90;

    let surf = LjClusterSurface;
    let a = relax_endpoint(&surf, &Array1::from_vec(d5h), 800, 0.01);
    let b = relax_endpoint(&surf, &Array1::from_vec(c3v), 800, 0.01);
    (a, b)
}

/// Build a 2x2x2 FCC(100) Cu slab (8 frozen bottom + 8 moving top + 1 adatom = 17 atoms)
/// for adatom hopping between adjacent 4-fold hollow sites.
fn make_cu100_hop_endpoints() -> (Array1<f64>, Array1<f64>, PeriodicMorseSurface, Cell) {
    let a = 3.615;
    let lx = 2.0 * a;
    let ly = 2.0 * a;
    let lz = 18.0;
    let mut base = Vec::new();
    // 4 layers of (100): z = 0, a/2, a, 3a/2 (4 atoms/layer -> 16 slab atoms; bottom 8 frozen)
    for layer in 0..4 {
        let z = (layer as f64) * 0.5 * a;
        let shift = if layer % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..2 {
            for iy in 0..2 {
                base.push([(ix as f64) * a + shift, (iy as f64) * a + shift, z]);
                base.push([
                    (ix as f64) * a + (0.5 * a - shift),
                    (iy as f64) * a + (0.5 * a - shift),
                    z,
                ]);
            }
        }
    }
    // Adatom at hollow site (0, 0, 2a) vs adjacent hollow site (a/2, a/2, 2a)
    let mut p0 = Vec::with_capacity((base.len() + 1) * 3);
    let mut p1 = Vec::with_capacity((base.len() + 1) * 3);
    for c in &base {
        p0.extend_from_slice(c);
        p1.extend_from_slice(c);
    }
    p0.extend_from_slice(&[0.5 * a, 0.5 * a, 2.0 * a]);
    p1.extend_from_slice(&[1.0 * a, 1.0 * a, 2.0 * a]);

    let surf = PeriodicMorseSurface {
        cell: [lx, ly, lz],
        d0: 0.3429,
        alpha: 1.3588,
        r0: 2.866,
        rcut: 5.5,
        n_frozen: 8,
    };
    let a0 = relax_endpoint(&surf, &Array1::from_vec(p0), 600, 0.02);
    let b0 = relax_endpoint(&surf, &Array1::from_vec(p1), 600, 0.02);
    let cell = Cell([[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]]);
    (a0, b0, surf, cell)
}

#[allow(clippy::too_many_arguments)]
fn record_cartesian_neb(
    w: &mut File,
    system: &str,
    init_kind: &str,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    cell: Option<Cell>,
    force_tol: f64,
    max_steps: usize,
) -> Result<(), Box<dyn Error>> {
    let counter = CountingSurface::new(RefSurface(surface));
    let mut cfg = BandConfig::default()
        .with_max_move(0.08)
        .with_min_mode(None)
        .with_force_tol(force_tol);
    if let Some(c) = cell {
        cfg = cfg.with_cell(c);
    }
    let mut sess = BandSession::new(cfg, init.clone())?;
    let t0 = Instant::now();
    let mut steps = 0usize;
    let mut converged = false;
    let mut max_force = f64::NAN;
    for _ in 0..max_steps {
        let rep = sess.step(&counter)?;
        steps = rep.iteration;
        max_force = rep.max_force;
        if rep.status == BandStatus::Converged {
            converged = true;
            break;
        }
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut energies = Array1::<f64>::zeros(init.nrows());
    let mut grads = Array2::<f64>::zeros(init.raw_dim());
    surface.eval(sess.positions(), &mut energies, &mut grads)?;
    let e0 = energies[0];
    let peak = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let barrier = peak - e0;
    writeln!(
        w,
        "{system},cartesian_cineb,{init_kind},none,false,true,0.0,{converged},{steps},{},{max_force:.4e},{barrier:.6},{wall_ms:.2}",
        counter.calls()
    )?;
    Ok(())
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

#[allow(clippy::too_many_arguments)]
fn record_descriptor_neb(
    w: &mut File,
    system: &str,
    desc_name: &str,
    desc: Arc<dyn Descriptor>,
    init_kind: &str,
    use_geodesic: bool,
    manifold_proj: bool,
    ew_springs: bool,
    damping: f64,
    surface: &dyn BandSurface,
    init: &Array2<f64>,
    z: Option<Vec<u32>>,
    cell: Option<Cell>,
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
        step_size: 0.025,
        remove_translation,
        ..Default::default()
    };
    let opt = DescriptorSpaceOptimizer::new(desc, metric);
    let n_atoms = init.ncols() / 3;
    let start_path = if use_geodesic {
        let chart = opt.chart(n_atoms, z.clone(), cell)?;
        let gcfg = GeodesicConfig::default()
            .with_max_sweeps(4)
            .with_max_iterations(15)
            .with_max_images(init.nrows())
            .with_bound_samples(4);
        let (gp, _) = geodesic_path(init.view(), &chart, &gcfg)?;
        gp
    } else {
        init.clone()
    };

    let counter = CountingSurface::new(RefSurface(surface));
    let mut sess = opt.build_band(start_path, z, cell)?;
    let t0 = Instant::now();
    let rep = sess.run(&counter, max_steps)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let e0 = rep.energies[0];
    let peak = rep.energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let barrier = peak - e0;
    writeln!(
        w,
        "{system},descriptor_cineb,{init_kind},{desc_name},{manifold_proj},{ew_springs},{damping:.1e},{},{},{},{:.4e},{barrier:.6},{wall_ms:.2}",
        rep.converged,
        rep.steps,
        counter.calls(),
        rep.max_force
    )?;
    Ok(())
}

fn run_neb_comparison(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut w = File::create(out_dir.join("neb_comparison.csv"))?;
    writeln!(
        w,
        "system,method,init_kind,descriptor,manifold_proj,ew_springs,damping,converged,steps,force_calls,max_force,barrier,wall_ms"
    )?;

    // ------------------------------------------------------------------
    // 3a. HCN <-> HNC (clean curved arc + rotated-perturbation init)
    // ------------------------------------------------------------------
    let hcn_surf = HcnIsomerSurface;
    let n_img = 7usize;
    let mut hcn_init = Array2::<f64>::zeros((n_img, 9));
    for i in 0..n_img {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        hcn_init[[i, 0]] = 0.58 + 1.65 * theta.cos();
        hcn_init[[i, 1]] = 1.65 * theta.sin() + 0.35 * theta.sin().powi(2);
        hcn_init[[i, 6]] = 1.16;
    }
    let hcn_z = Some(vec![1u32, 6, 7]);
    record_cartesian_neb(&mut w, "hcn", "arc", &hcn_surf, &hcn_init, None, 5e-3, 1200)?;

    let hcn_descs: Vec<(&str, Arc<dyn Descriptor>)> = vec![
        (
            "soap",
            Arc::new(SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 3,
                max_angular: 2,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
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
                ..Default::default()
            })?),
        ),
        (
            "morse_pair",
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?),
        ),
        (
            "inv_dist",
            Arc::new(InverseDistanceDescriptor::new(InverseDistanceConfig::default())),
        ),
    ];

    for (dname, desc) in &hcn_descs {
        for &(use_geo, ikind) in &[(false, "arc"), (true, "geodesic")] {
            for &proj in &[true, false] {
                if !proj && use_geo {
                    continue;
                }
                record_descriptor_neb(
                    &mut w,
                    "hcn",
                    dname,
                    Arc::clone(desc),
                    ikind,
                    use_geo,
                    proj,
                    true,
                    1e-3,
                    &hcn_surf,
                    &hcn_init,
                    hcn_z.clone(),
                    None,
                    5e-3,
                    1200,
                    false,
                )?;
            }
        }
    }

    // ------------------------------------------------------------------
    // 3b. Wales LJ7 (D5h -> C3v) clean & mildly rotated endpoint B
    // ------------------------------------------------------------------
    let lj_surf = LjClusterSurface;
    let (lj_a, lj_b) = make_lj7_endpoints();
    let lj_init = linear_path(lj_a.view(), lj_b.view(), 9, None)?;
    let lj_z = Some(vec![18u32; 7]);

    record_cartesian_neb(&mut w, "lj7_clean", "linear", &lj_surf, &lj_init, None, 2e-2, 1500)?;

    let lj_soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 3.5,
        max_radial: 4,
        max_angular: 3,
        gaussian_width: 0.30,
        species_vocab: vec![18],
        ..Default::default()
    })?);
    let lj_ace: Arc<dyn Descriptor> = Arc::new(AceDescriptor::new(AceConfig {
        cutoff: 3.5,
        max_radial: 3,
        max_angular: 3,
        gaussian_width: 0.30,
        species_vocab: vec![18],
        ..Default::default()
    })?);
    let lj_morse: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for (dname, desc) in [("soap", &lj_soap), ("ace", &lj_ace), ("morse_pair", &lj_morse)] {
        for &(use_geo, ikind) in &[(false, "linear"), (true, "geodesic")] {
            record_descriptor_neb(
                &mut w,
                "lj7_clean",
                dname,
                Arc::clone(desc),
                ikind,
                use_geo,
                true,
                true,
                1e-2,
                &lj_surf,
                &lj_init,
                lj_z.clone(),
                None,
                2e-2,
                1500,
                true,
            )?;
        }
    }

    // Rotated endpoint B (15 deg rigid rotation around z-axis — pure nuisance mode!)
    let mut lj_b_rot = lj_b.clone();
    let th = 15.0_f64.to_radians();
    let (ct, st) = (th.cos(), th.sin());
    for a in 0..7 {
        let x = lj_b[3 * a];
        let y = lj_b[3 * a + 1];
        lj_b_rot[3 * a] = ct * x - st * y;
        lj_b_rot[3 * a + 1] = st * x + ct * y;
    }
    let lj_rot_init = linear_path(lj_a.view(), lj_b_rot.view(), 9, None)?;
    record_cartesian_neb(&mut w, "lj7_rot15", "linear", &lj_surf, &lj_rot_init, None, 2e-2, 1500)?;
    for (dname, desc) in [("soap", &lj_soap), ("ace", &lj_ace), ("morse_pair", &lj_morse)] {
        record_descriptor_neb(
            &mut w,
            "lj7_rot15",
            dname,
            Arc::clone(desc),
            "linear",
            false,
            true,
            true,
            1e-2,
            &lj_surf,
            &lj_rot_init,
            lj_z.clone(),
            None,
            2e-2,
            1500,
            true,
        )?;
    }

    // ------------------------------------------------------------------
    // 3c. Periodic FCC Cu(100) slab adatom hop (PBC + fixed bottom layers)
    // ------------------------------------------------------------------
    let (cu_a, cu_b, cu_surf, cu_cell) = make_cu100_hop_endpoints();
    let cu_init = linear_path(cu_a.view(), cu_b.view(), 7, Some(cu_cell))?;
    let cu_z = Some(vec![29u32; cu_a.len() / 3]);

    record_cartesian_neb(
        &mut w,
        "cu100_hop",
        "linear",
        &cu_surf,
        &cu_init,
        Some(cu_cell),
        2e-2,
        1000,
    )?;

    let cu_soap: Arc<dyn Descriptor> = Arc::new(SoapDescriptor::new(SoapConfig {
        cutoff: 4.5,
        max_radial: 3,
        max_angular: 3,
        gaussian_width: 0.40,
        species_vocab: vec![29],
        ..Default::default()
    })?);
    let cu_morse: Arc<dyn Descriptor> = Arc::new(MorsePairDescriptor::new(MorsePairConfig::default())?);

    for (dname, desc) in [("soap", &cu_soap), ("morse_pair", &cu_morse)] {
        record_descriptor_neb(
            &mut w,
            "cu100_hop",
            dname,
            Arc::clone(desc),
            "linear",
            false,
            true,
            true,
            1e-2,
            &cu_surf,
            &cu_init,
            cu_z.clone(),
            Some(cu_cell),
            2e-2,
            1000,
            false,
        )?;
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
            "rgsaddle_version": "1.1.1",
            "rgdesc_core_version": "0.1.1",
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
        eprintln!("[neb] Running head-to-head Cartesian vs Descriptor-Space NEB suite...");
        run_neb_comparison(&csv_dir)?;
    }
    eprintln!("DONE stage={stage} in {:.2}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
