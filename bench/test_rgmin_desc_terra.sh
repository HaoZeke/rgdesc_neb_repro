#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$HOME/Git/Github/OmniPotentRPC/rgmin"
export CARGO_TARGET_DIR="$HOME/var/scratch/rgmin_desc_target"
cargo test --lib --features descriptor descriptor
cargo clippy --lib --features descriptor -- -D warnings
cargo check --lib
