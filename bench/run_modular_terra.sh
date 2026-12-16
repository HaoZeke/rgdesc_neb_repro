#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$HOME/var/scratch/rgdesc_neb_repro_target"
export CARGO_BUILD_JOBS=2
export LD_LIBRARY_PATH="$HOME/var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot:$HOME/var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot:$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/lib:$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/lib/python3.14/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

echo "=== 1. Verify rgsaddle (lightweight integration test for modular descriptor_band) ==="
cd "$HOME/Git/Github/OmniPotentRPC/rgsaddle"
cargo test --test descriptor_modular --features descriptor

echo "=== 2. Build rgdesc-neb-bench (release) ==="
cd "$HOME/Git/Github/HaoZeke/rgdesc_neb_repro/bench"
cargo build --release

echo "=== 3. Run --stage modular_all (rgmin + tangent_ablation on UMA-S-1.1 & PET-MAD v1.5.0) ==="
"$CARGO_TARGET_DIR/release/rgdesc-neb-bench" --stage modular_all --out ../results
