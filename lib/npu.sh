#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Runtime checks for the AMD XDNA NPU (Strix Halo / Krackan / Strix).
#
# The kernel driver is in-tree (drm/accel/amdxdna, Linux >= 6.15), so what can
# be missing is userspace: XRT plus its XDNA SHIM plugin under /opt/xilinx/xrt,
# and the IRON toolchain that compiles gufo's NPU designs. This library only
# inspects; scripts/npu.sh does the installing.
#
# User overrides via environment:
#   LLM_XRT_PREFIX    XRT install prefix (default /opt/xilinx/xrt)
#   LLM_IRON_PYTHON   Python with aie.iron (default $HOME/iron/bin/python)
#   LLM_XDNA_SRC      xdna-driver checkout used to build XRT
#   LLM_IRON_VENV     virtualenv scripts/npu.sh creates for IRON

[[ -n "${_LLM_NPU_LOADED:-}" ]] && return 0
_LLM_NPU_LOADED=1

_LLM_NPU_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/log.sh
source "$_LLM_NPU_DIR/log.sh"

LLM_XRT_PREFIX="${LLM_XRT_PREFIX:-/opt/xilinx/xrt}"
LLM_IRON_PYTHON="${LLM_IRON_PYTHON:-$HOME/iron/bin/python}"
LLM_XDNA_SRC="${LLM_XDNA_SRC:-$HOME/src/xdna-driver}"
LLM_IRON_VENV="${LLM_IRON_VENV:-$HOME/iron}"

# Pinned to gufo's .devops/nix/iron/default.nix. mlir-aie 1.4.5 ships wheels for
# CPython 3.13 only; llvm-aie publishes nightlies, so both move together when
# gufo's pin does.
LLM_MLIR_AIE_WHEEL="https://github.com/Xilinx/mlir-aie/releases/download/v1.4.5/mlir_aie-1.4.5-cp313-cp313-manylinux_2_35_x86_64.whl"
LLM_LLVM_AIE_WHEEL="https://github.com/Xilinx/llvm-aie/releases/download/nightly/llvm_aie-22.0.0.2026111101%2B81af12b7-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
LLM_IRON_PY_PACKAGES=("numpy==2.5.4" "ml_dtypes==0.6.0" "cloudpickle==3.1.2")

# The shim includes <drm/drm.h>, which Arch keeps in libdrm's directory rather
# than /usr/include/drm. The running kernel's own UAPI headers also guarantee
# the ioctl ABI matches the loaded driver.
LLM_XDNA_UAPI="${LLM_XDNA_UAPI:-$HOME/src/drm-uapi-include}"

#: True when a bound amdxdna device exists.
npu_present() {
    local uevent=/sys/class/accel/accel0/device/uevent
    [[ -r "$uevent" ]] && grep -qx 'DRIVER=amdxdna' "$uevent" 2>/dev/null
}

#: Driver-reported firmware version, empty when there is no device.
npu_firmware() {
    cat /sys/class/accel/accel0/device/fw_version 2>/dev/null || true
}

#: True when XRT and the XDNA SHIM plugin are both installed.
npu_xrt_ready() {
    [[ -e "$LLM_XRT_PREFIX/lib/libxrt_coreutil.so.2" ]] \
        && [[ -e "$LLM_XRT_PREFIX/lib/libxrt_driver_xdna.so.2" ]]
}

#: XRT's own version, empty when XRT is not installed.
npu_xrt_version() {
    sed -n 's/^ *"BUILD_VERSION" *: *"\([^"]*\)".*/\1/p' \
        "$LLM_XRT_PREFIX/version.json" 2>/dev/null | head -n1
}

#: True when the IRON Python has aie.iron.
npu_iron_ready() {
    [[ -x "$LLM_IRON_PYTHON" ]] \
        && "$LLM_IRON_PYTHON" -c 'import aie.iron' >/dev/null 2>&1
}

#: True when memlock is unlimited for this process.
npu_memlock_unlimited() {
    [[ "$(ulimit -l 2>/dev/null)" == "unlimited" ]]
}

#: True when the memlock limits file is installed.
npu_limits_configured() {
    [[ -f /etc/security/limits.d/99-amdxdna.conf ]]
}

#: Prints gufo configure arguments for the NPU, one per line.
npu_cmake_args() {
    npu_present || return 0
    npu_xrt_ready || return 0
    printf '%s\n' "-DGUFO_ENABLE_NPU=ON"
    if npu_iron_ready; then
        printf '%s\n' "-DGUFO_IRON_PYTHON=$LLM_IRON_PYTHON"
    fi
    # aiecc runs xclbinutil as its last step. It lives in XRT's bin directory,
    # which is never on PATH, so name it directly rather than relying on the
    # caller's environment.
    local xclbinutil="$LLM_XRT_PREFIX/bin/xclbinutil"
    if [[ -x "$xclbinutil" ]]; then
        printf '%s\n' "-DGUFO_XCLBINUTIL=$xclbinutil"
    fi
}

#: True when every -DNAME=VALUE argument is already in a CMakeCache.txt.
npu_cache_matches() {
    local cache="$1" arg name want got
    shift
    [[ -f "$cache" ]] || return 1
    for arg in "$@"; do
        name="${arg%%=*}"
        name="${name#-D}"
        want="${arg#*=}"
        got="$(sed -n "s/^${name}:[A-Z]*=//p" "$cache" | head -n1)"
        [[ "$got" == "$want" ]] || return 1
    done
    return 0
}

#: One-line NPU summary for doctor and status output.
npu_summary() {
    if ! npu_present; then
        echo "no XDNA device"
        return 0
    fi
    local fw ver out
    fw="$(npu_firmware)"
    out="accel0 firmware ${fw:-unknown}"
    if npu_xrt_ready; then
        ver="$(npu_xrt_version)"
        out+=", XRT ${ver:-unknown}"
        if npu_iron_ready; then
            out+=", IRON ready"
        else
            out+=", IRON missing"
        fi
        npu_memlock_unlimited || out+=", memlock limited"
    else
        out+=", XRT missing (llm npu --install)"
    fi
    echo "$out"
}

#: The designs an extension opens for one modality. gufo's --npu has no
#: fallback: an extension that cannot find its design fails at load, so a
#: build missing one cannot serve that modality.
npu_modality_designs() {
    case "$1" in
        asr)       printf 'bfpgemm q8gemm qwen3dec qwen3pre' ;;
        tts)       printf 'bfpgemm qwen3dec' ;;
        embedding) printf 'bfpgemm' ;;
        *) return 1 ;;
    esac
}

#: Designs of one modality that the build manifest does not list.
npu_modality_missing() {
    local manifest="$1" modality="$2" design
    for design in $(npu_modality_designs "$modality"); do
        grep -q "^${design}/" "$manifest" 2>/dev/null || printf '%s\n' "$design"
    done
}

#: One line saying why the NPU cannot serve a modality here, empty when it
#: can. The designs are compiled in at build time, so a build made without
#: XRT or IRON is the common blocker and is named rather than reported as a
#: generic unavailable.
npu_blocker() {
    local manifest="$1" modality="$2" missing
    npu_present || { printf 'no XDNA device'; return 0; }
    npu_xrt_ready || { printf 'XRT missing (llm npu --install)'; return 0; }
    npu_memlock_unlimited || { printf 'memlock limited (log in again after llm npu --install)'; return 0; }
    if [[ -z "$manifest" || ! -r "$manifest" ]]; then
        printf 'the build has no NPU designs (llm build --engine gufo)'
        return 0
    fi
    missing=$(npu_modality_missing "$manifest" "$modality" | tr '\n' ' ')
    if [[ -n "$missing" ]]; then
        printf 'designs missing from the build: %s(llm build --engine gufo)' "$missing"
        return 0
    fi
    printf ''
}
