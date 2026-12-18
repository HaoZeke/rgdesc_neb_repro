// Exact IEEE-754 fp64 vs rgsafemath::dd64 (106-bit double-double) Cholesky
// conditioning & solve accuracy benchmark on real UMA-S-1.1 descriptor pullback
// [E; G] Gram matrices.
#include "rgsafemath_eigen.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Mat64 = Eigen::MatrixXd;
using Vec64 = Eigen::VectorXd;
using DD = rgsafemath::dd64;
using MatDD = Eigen::Matrix<DD, Eigen::Dynamic, Eigen::Dynamic>;
using VecDD = Eigen::Matrix<DD, Eigen::Dynamic, 1>;

double dd_to_double(const DD& v) { return static_cast<double>(v); }

double relative_residual_dd(const Mat64& A, const VecDD& x, const Vec64& b) {
    const Eigen::Index n = A.rows();
    DD num_sq(0.0);
    DD den_sq(0.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        DD acc(0.0);
        for (Eigen::Index j = 0; j < n; ++j) {
            acc += DD(A(i, j)) * x(j);
        }
        const DD r = acc - DD(b(i));
        num_sq += r * r;
        const DD bi(b(i));
        den_sq += bi * bi;
    }
    const double den = std::sqrt(dd_to_double(den_sq));
    return den > 0.0 ? std::sqrt(dd_to_double(num_sq)) / den : 0.0;
}

double relative_residual_f64_in_dd(const Mat64& A, const Vec64& x, const Vec64& b) {
    VecDD xdd(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i) xdd(i) = DD(x(i));
    return relative_residual_dd(A, xdd, b);
}

// Compute exact LOO MAE for a 7-image band (n_img energy rows followed by n_img*3N grad rows)
// using already-inverted precision matrix P = K_reg^{-1}:
//   mu_{-i} = y_i - (P_{II})^{-1} (P y)_I   (block LOO per image)
// For scalar comparison, compute scalar LOO residual on energy & force channels via diagonal P.
void eval_diag_loo(
    const MatDD& Kdd, const VecDD& ydd, int n_img, double& e_mae_mev, double& f_mae_ev_ang) {
    const Eigen::Index m = Kdd.rows();
    Eigen::LLT<MatDD> llt(Kdd);
    if (llt.info() != Eigen::Success) {
        e_mae_mev = std::numeric_limits<double>::quiet_NaN();
        f_mae_ev_ang = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const VecDD alpha = llt.solve(ydd);
    const MatDD Kinv = llt.solve(MatDD::Identity(m, m));
    double e_sum = 0.0;
    for (int i = 0; i < n_img; ++i) {
        const double err = std::abs(dd_to_double(alpha(i)) / dd_to_double(Kinv(i, i)));
        e_sum += err;
    }
    e_mae_mev = 1000.0 * e_sum / static_cast<double>(n_img);
    double f_sum = 0.0;
    const Eigen::Index n_g = m - n_img;
    for (Eigen::Index i = n_img; i < m; ++i) {
        const double err = std::abs(dd_to_double(alpha(i)) / dd_to_double(Kinv(i, i)));
        f_sum += err;
    }
    f_mae_ev_ang = f_sum / static_cast<double>(n_g);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: rgsafemath_dd64_cond <manifest.tsv> <out.csv>\n";
        return 2;
    }
    std::ifstream manifest(argv[1]);
    std::ofstream out(argv[2]);
    out << "reaction,kernel,n_channels,jitter,kappa_f64,f64_chol_ok,f64_rel_res,"
           "dd64_chol_ok,dd64_rel_res,alpha_rel_diff,dd64_loo_e_mev,dd64_loo_f_ev_ang\n";

    const std::vector<double> jitters = {
        1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 0.0};

    std::string reaction, kernel, bin_path;
    int n_img = 7;
    while (manifest >> reaction >> kernel >> n_img >> bin_path) {
        std::ifstream fin(bin_path, std::ios::binary);
        if (!fin) {
            std::cerr << "Failed to open " << bin_path << "\n";
            return 1;
        }
        std::int32_t m = 0;
        fin.read(reinterpret_cast<char*>(&m), sizeof(m));
        Mat64 K(m, m);
        Vec64 y(m);
        fin.read(reinterpret_cast<char*>(K.data()), static_cast<std::streamsize>(m * m * sizeof(double)));
        fin.read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(m * sizeof(double)));
        K = 0.5 * (K + K.transpose());

        Eigen::SelfAdjointEigenSolver<Mat64> es(K, Eigen::EigenvaluesOnly);
        const Vec64 evals = es.eigenvalues();
        const double lmax = evals.maxCoeff();
        const double lmin_raw = evals.minCoeff();

        for (double eta : jitters) {
            Mat64 Kreg = K;
            Kreg.diagonal().array() += eta;
            const double lmin_reg = lmin_raw + eta;
            const double kappa = (lmin_reg > 0.0) ? (lmax / lmin_reg) : std::numeric_limits<double>::infinity();

            // 1. IEEE-754 fp64 Cholesky
            Eigen::LLT<Mat64> llt64(Kreg);
            const bool ok64 = (llt64.info() == Eigen::Success);
            Vec64 a64 = Vec64::Zero(m);
            double res64 = std::numeric_limits<double>::quiet_NaN();
            if (ok64) {
                a64 = llt64.solve(y);
                res64 = relative_residual_f64_in_dd(Kreg, a64, y);
            }

            // 2. rgsafemath::dd64 (106-bit double-double) Cholesky
            MatDD Kdd(m, m);
            VecDD ydd(m);
            for (int j = 0; j < m; ++j) {
                ydd(j) = DD(y(j));
                for (int i = 0; i < m; ++i) {
                    Kdd(i, j) = DD(Kreg(i, j));
                }
            }
            Eigen::LLT<MatDD> lltdd(Kdd);
            const bool okdd = (lltdd.info() == Eigen::Success);
            VecDD add(m);
            double resdd = std::numeric_limits<double>::quiet_NaN();
            double rel_diff = std::numeric_limits<double>::quiet_NaN();
            double loo_e = std::numeric_limits<double>::quiet_NaN();
            double loo_f = std::numeric_limits<double>::quiet_NaN();
            if (okdd) {
                add = lltdd.solve(ydd);
                resdd = relative_residual_dd(Kreg, add, y);
                if (ok64) {
                    double d2 = 0.0, n2 = 0.0;
                    for (int i = 0; i < m; ++i) {
                        const double vdd = dd_to_double(add(i));
                        const double d = a64(i) - vdd;
                        d2 += d * d;
                        n2 += vdd * vdd;
                    }
                    rel_diff = n2 > 0.0 ? std::sqrt(d2 / n2) : 0.0;
                }
                if (eta == 1e-6 || eta == 1e-10) {
                    eval_diag_loo(Kdd, ydd, n_img, loo_e, loo_f);
                }
            }

            out << reaction << "," << kernel << "," << m << ","
                << std::scientific << std::setprecision(3) << eta << ","
                << std::setprecision(6) << kappa << ","
                << (ok64 ? 1 : 0) << "," << res64 << ","
                << (okdd ? 1 : 0) << "," << resdd << ","
                << rel_diff << "," << loo_e << "," << loo_f << "\n";
        }
        std::cout << "[rgsafemath::dd64] done " << reaction << " / " << kernel
                  << " (m=" << m << ", lmin_raw=" << lmin_raw << ", lmax=" << lmax << ")\n";
    }
    return 0;
}
