#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Install and inspect the userspace half of the AMD XDNA NPU.
#
# The kernel driver is in-tree (drm/accel/amdxdna), so this builds the shim
# XRT talks to: XRT base plus NPU components from the xdna-driver checkout's
# xrt submodule, the XDNA SHIM plugin from xdna-driver itself, and the IRON
# toolchain gufo compiles its NPU designs with. Everything lands in
# /opt/xilinx/xrt, which a JELOS snapshot update discards - so this is also the
# command to rerun after an OS update.
#
# Written against kernel 6.18.65-3, NPU 1022:17f0 rev 11, firmware 1.0.0.166,
# which produced XRT 2.28.0 and RyzenAI-npu5 / aie2p / 6x8.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="${LLM_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export LLM_ROOT

# shellcheck source=lib/npu.sh
source "$LLM_ROOT/lib/npu.sh"

usage() {
    cat <<'USAGE'
Usage: npu.sh [--status] [--install] [--force]

Inspect or install the AMD XDNA NPU userspace (XRT, the XDNA SHIM plugin and
the IRON design toolchain).

OPTIONS:
    --status    Report hardware, driver, XRT, IRON and memlock state (default)
    --install   Build and install whatever is missing
    --force     With --install, rebuild XRT and the plugin even if present
    -h, --help  Show this help

Environment:
    LLM_XRT_PREFIX   XRT install prefix (default /opt/xilinx/xrt)
    LLM_XDNA_SRC     xdna-driver checkout (default $HOME/src/xdna-driver)
    LLM_IRON_VENV    IRON virtualenv (default $HOME/iron)
    LLM_IRON_PYTHON  IRON interpreter when it is not the default venv
USAGE
}

MODE=status
FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --status) MODE=status; shift ;;
        --install) MODE=install; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) log_error "Unknown option: $1"; usage >&2; exit 1 ;;
    esac
done

npu_report_status() {
    echo ""
    if npu_present; then
        log_ok "XDNA device present (accel0, driver amdxdna)"
        log_info "firmware:     $(npu_firmware)"
        log_info "pci:          $(sed -n 's/^PCI_ID=//p' /sys/class/accel/accel0/device/uevent)"
    else
        log_warn "no XDNA device at /sys/class/accel/accel0"
        return 0
    fi
    if npu_xrt_ready; then
        log_ok "XRT $(npu_xrt_version) with the XDNA SHIM plugin"
    else
        log_warn "XRT or the XDNA SHIM plugin is missing: llm npu --install"
    fi
    if npu_iron_ready; then
        log_ok "IRON ready: $LLM_IRON_PYTHON"
    else
        log_warn "IRON missing at $LLM_IRON_PYTHON: gufo builds without NPU designs"
    fi
    if npu_limits_configured; then
        if npu_memlock_unlimited; then
            log_ok "memlock unlimited in this shell"
        else
            log_warn "memlock limits installed but this shell predates them; log in again"
        fi
    else
        log_warn "memlock limits missing: NPU allocations fail with EAGAIN"
    fi
    if npu_xrt_ready && npu_memlock_unlimited; then
        local out
        if out=$("$LLM_XRT_PREFIX/bin/xrt-smi" examine 2>&1); then
            echo "$out" | sed -n '/^Device(s) Present/,$p' | sed '/^$/d'
        else
            log_warn "xrt-smi examine failed:"
            echo "$out" | tail -n5
        fi
    fi
    echo ""
}

npu_require_device() {
    if ! npu_present; then
        log_warn "no XDNA device; nothing to install"
        exit 0
    fi
}

npu_install_deps() {
    if ! command -v pacman >/dev/null 2>&1; then
        log_error "only pacman hosts are supported by this installer"
        return 1
    fi
    # boost, rapidjson, opencl-clhpp and pybind11 are the ones a stock JELOS
    # image lacks; the rest satisfy XRT's own dependency list.
    sudo pacman -S --needed --noconfirm \
        boost boost-libs rapidjson opencl-clhpp pybind11 protobuf gtest \
        json-glib libyaml lm_sensors gnutls libdrm libjpeg-turbo libtiff \
        elfutils unzip zlib lsb-release strace pciutils util-linux-libs
}

npu_install_sources() {
    if [[ ! -d "$LLM_XDNA_SRC/xrt" ]]; then
        log_info "cloning xdna-driver into $LLM_XDNA_SRC"
        git clone --recurse-submodules --shallow-submodules \
            https://github.com/amd/xdna-driver.git "$LLM_XDNA_SRC"
    fi
    # The shim includes <drm/drm.h>, which Arch keeps in libdrm's directory
    # rather than /usr/include/drm. The running kernel's own UAPI headers also
    # keep the ioctl ABI in step with the loaded driver.
    mkdir -p "$LLM_XDNA_UAPI"
    ln -sfn "/lib/modules/$(uname -r)/build/include/uapi/drm" "$LLM_XDNA_UAPI/drm"
}

npu_install_xrt() {
    log_info "building XRT (base + NPU) for kernel $(uname -r)"
    (
        cd "$LLM_XDNA_SRC/xrt/build"
        CFLAGS="-I$LLM_XDNA_UAPI ${CFLAGS:-}" \
        CXXFLAGS="-I$LLM_XDNA_UAPI ${CXXFLAGS:-}" \
            ./build.sh -npu -opt -j "$(nproc)"
        sudo tar xzf Release/xrt_*--base.tar.gz -C /
        sudo tar xzf Release/xrt_*--npu.tar.gz -C /
    )
    log_ok "XRT installed under $LLM_XRT_PREFIX"
}

npu_install_plugin() {
    # -nokmod: the kernel already ships amdxdna, and a DKMS copy would fight
    # it. -novxdna: the virtual-accelerator library needs a newer
    # virtgpu_drm.h than this kernel has, and gufo does not use it.
    log_info "building the XDNA SHIM plugin"
    (
        cd "$LLM_XDNA_SRC/build"
        CFLAGS="-I$LLM_XDNA_UAPI ${CFLAGS:-}" \
        CXXFLAGS="-I$LLM_XDNA_UAPI ${CXXFLAGS:-}" \
            ./build.sh -release -nokmod -novxdna -j "$(nproc)"
        sudo tar xzf Release/xrt_plugin.*.tar.gz -C /
    )
    log_ok "XDNA SHIM plugin installed"
}

npu_install_limits() {
    # NPU buffer objects are memory-locked; the 8 MiB default makes every
    # allocation fail with EAGAIN.
    sudo tee /etc/security/limits.d/99-amdxdna.conf >/dev/null <<'EOF'
# AMD XDNA NPU: buffer objects are memory-locked, so an 8 MiB default memlock
# makes every NPU allocation fail with EAGAIN.
* soft memlock unlimited
* hard memlock unlimited
EOF
    log_ok "memlock limits installed (effective at the next login)"
}

npu_install_iron() {
    local py="$LLM_IRON_VENV/bin/python"
    if [[ "$FORCE" != 1 ]] && npu_iron_ready; then
        return 0
    fi
    if [[ "$LLM_IRON_PYTHON" != "$py" ]]; then
        log_warn "LLM_IRON_PYTHON names $LLM_IRON_PYTHON; install IRON there yourself"
        return 0
    fi
    if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)'; then
        log_error "mlir-aie 1.4.5 ships for CPython 3.13 only; found $(python3 -V 2>&1)"
        return 1
    fi
    if [[ ! -x "$py" ]]; then
        log_info "creating the IRON virtualenv at $LLM_IRON_VENV"
        python3 -m venv "$LLM_IRON_VENV"
        "$py" -m pip -q install --upgrade pip
    fi
    log_info "installing IRON (mlir-aie 1.4.5 + Peano)"
    "$py" -m pip -q install "$LLM_MLIR_AIE_WHEEL" "$LLM_LLVM_AIE_WHEEL" \
        "${LLM_IRON_PY_PACKAGES[@]}"
    npu_iron_ready || { log_error "IRON install did not produce aie.iron"; return 1; }
    log_ok "IRON ready: $py"
}

npu_install_all() {
    npu_require_device
    # sudo -v prompts even where NOPASSWD covers every command, so probe with a
    # no-op first and only fall back to a single password prompt.
    if ! sudo -n true 2>/dev/null; then
        sudo -v
    fi
    npu_install_deps
    npu_install_sources
    if [[ "$FORCE" == 1 ]] || ! [[ -e "$LLM_XRT_PREFIX/lib/libxrt_coreutil.so.2" ]]; then
        npu_install_xrt
    fi
    if [[ "$FORCE" == 1 ]] || ! [[ -e "$LLM_XRT_PREFIX/lib/libxrt_driver_xdna.so.2" ]]; then
        npu_install_plugin
    fi
    npu_install_limits
    npu_install_iron
    echo ""
    npu_report_status
    log_info "gufo picks this up on the next configure: ./llm build --engine gufo"
}

case "$MODE" in
    status) npu_report_status ;;
    install) npu_install_all ;;
esac
