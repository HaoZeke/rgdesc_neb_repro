# fp64 versus dd64 Cholesky conditioning (Supplementary Table 8)

`scripts/bench_spectral_kernel.py` writes the joint [E; G] Gram matrices and
targets of each kernel variant as `<reaction>_<kernel>.bin` (int32 order `m`,
then `m*m` column-major float64 `K`, then `m` float64 `y`) and lists them in
`manifest.tsv`. `rgsafemath_dd64_cond` factorises every matrix in IEEE-754
binary64 and in `rgsafemath::dd64` across diagonal jitters
1e-4 ... 1e-16 and 0, and writes `results/csv/rgsafemath_conditioning.csv`.

The double-double type comes from `include/rgsafemath_eigen.hpp` of the
rgsafemath v0.6.0 release; Eigen is 3.4.0. Contraction stays off so the
error-free transformations hold:

    g++ -O3 -std=c++20 -ffp-contract=off \
      -I<rgsafemath-v0.6.0>/include -I<eigen-3.4.0> \
      bench/dd64/rgsafemath_dd64_cond.cpp -o rgsafemath_dd64_cond
    ./rgsafemath_dd64_cond <dir>/manifest.tsv results/csv/rgsafemath_conditioning.csv
