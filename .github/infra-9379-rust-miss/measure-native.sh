#!/usr/bin/env bash
set -euo pipefail
profile=${1:?Specify fat, thin or none}
cell=${2:?Specify cold, edited-clean or edited-reused}
case "$profile" in
  fat) lto=fat; units=1 ;;
  thin) lto=thin; units=16 ;;
  none) lto=false; units=16 ;;
  *) exit 2 ;;
esac
[[ "$(nproc)" == 2 ]]
[[ "$(rustc --version)" == 'rustc 1.98.0 '* ]]
rustc -vV
cargo -V
/usr/bin/python3.13 --version
printf 'profile=%s opt-level=3 lto=%s codegen-units=%s phase=%s cpus=%s\n' "$profile" "$lto" "$units" "$cell" "$(nproc)"
cd /app
record=/report
target=/app/litellm-rust/target
bridge=/app/litellm-rust/crates/python-bridge/src/lib.rs
seed=/app/c3-cold-target
lockhash=$(sha256sum litellm-rust/Cargo.lock)
case "$cell" in
  cold)
    [[ ! -e "$target" && ! -e "$seed" ]]
    sha256sum "$bridge" | tee "$record/original-bridge.sha256"
    printf '%s\n' "$lockhash" > "$record/Cargo.lock.sha256"
    ;;
  edited-clean)
    sha256sum --check "$record/original-bridge.sha256"
    [[ -s "$target/release/lib_native.so" && ! -e "$seed" ]]
    mv -T "$target" "$seed"
    if [[ "$profile" == thin ]]; then
      # Preserve the unedited seed for a separate end-to-end image trial. No upload is timed here.
      python3.13 -m tarfile -c /report/thin-target.tar "$seed"
      python3.13 -m tarfile -c /report/thin-cargo-home.tar /root/.cargo
      du -h /report/thin-target.tar /report/thin-cargo-home.tar
    fi
    # Distinguish this content change from a source timestamp coincidence at compile completion.
    sleep 2
    printf '\n#[unsafe(no_mangle)]\npub extern "C" fn infra_9379_measurement_control() -> u64 { 9379 }\n' >> "$bridge"
    sha256sum "$bridge" | tee "$record/edited-bridge.sha256"
    [[ ! -e "$target" ]]
    ;;
  edited-reused)
    sha256sum --check "$record/edited-bridge.sha256"
    [[ -s "$target/release/lib_native.so" && -s "$seed/release/lib_native.so" ]]
    mv -T "$target" /app/c3-clean-edit-target
    mv -T "$seed" "$target"
    [[ "$(sha256sum "$target/release/lib_native.so" | cut -d' ' -f1)" == "$(cut -d' ' -f1 < "$record/cold-raw.sha256")" ]]
    ;;
  *) exit 2 ;;
esac
sha256sum --check "$record/Cargo.lock.sha256"
stat -c 'bridge mtime=%y %n' "$bridge"
wheel_dir="/tmp/native-wheel/$cell"
mkdir "$wheel_dir"
exclude_newer=$(python3.13 -c 'import tomllib; print(tomllib.load(open("/app/native-uv.toml", "rb"))["exclude-newer"])')
maturin_constraint=$(python3.13 -c 'import tomllib; print(tomllib.load(open("/app/pyproject.toml", "rb"))["build-system"]["requires"][0])')
printf 'Maturin constraint=%s release archive cutoff=%s\n' "$maturin_constraint" "$exclude_newer"
TIMEFORMAT='wall_seconds=%3R user_seconds=%3U system_seconds=%3S'
{ time env CARGO_BUILD_JOBS=2 CARGO_TERM_VERBOSE=true CARGO_TERM_COLOR=never \
    CARGO_PROFILE_RELEASE_OPT_LEVEL=3 CARGO_PROFILE_RELEASE_LTO="$lto" CARGO_PROFILE_RELEASE_CODEGEN_UNITS="$units" \
    uvx --config-file /app/native-uv.toml --exclude-newer "$exclude_newer" --from "$maturin_constraint" \
      maturin pep517 build-wheel -v -i /usr/bin/python3.13 --out "$wheel_dir"; } 2>&1 | tee "$record/$cell.log"
sha256sum --check "$record/Cargo.lock.sha256"
sha256sum "$target/release/lib_native.so" | tee "$record/$cell-raw.sha256"
python3.13 /probe/check-native.py "$profile" "$cell" "$wheel_dir" "$target/release/lib_native.so"
