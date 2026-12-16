#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/bin:$HOME/.cargo/bin:$PATH"
cd "$HOME/Git/Github/HaoZeke/rgdesc_neb_repro/bench"
export CARGO_TARGET_DIR="$HOME/var/scratch/rgdesc_neb_repro_target"
export LD_LIBRARY_PATH="$HOME/var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot:$HOME/var/scratch/rgpot_engines_build/CppCore/rgpot/MetatomicPot:$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/lib:$HOME/Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/lib/python3.14/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
"$CARGO_TARGET_DIR/release/rgdesc-neb-bench" --stage ocineb --out ../results
