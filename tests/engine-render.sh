#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Engine contract tests: generic options must map to the right engine flags
# and environment variables. No binaries and no models are required.

set -uo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd "$TESTS_DIR/.." && pwd)"
export LLM_ROOT

# The sandbox comes before the sources: lib/gguf.sh resolves GGUF_META from
# LLM_GGUF_META when it loads, so exporting the stub afterwards left every
# case reading the real tool. The stubs themselves are written below, which is
# fine because they are only executed later.
SANDBOX="$(mktemp -d)"
trap 'rm -rf "$SANDBOX"' EXIT
mkdir -p "$SANDBOX/models"
export LLM_MODEL_DIR="$SANDBOX/models"
export LLM_KV_CACHE_DIR="$SANDBOX/kv"
export LLM_GGUF_META="$SANDBOX/gguf_meta.py"
export LLM_GGUF_PLE="$SANDBOX/gguf_ple.py"
export LLM_DRY_RUN=1
export LLM_SKIP_GPU_PERF=1

# shellcheck source=lib/log.sh
source "$LLM_ROOT/lib/log.sh"
# shellcheck source=lib/common.sh
source "$LLM_ROOT/lib/common.sh"
# shellcheck source=lib/profile.sh
source "$LLM_ROOT/lib/profile.sh"
# shellcheck source=lib/engines/llama.sh
source "$LLM_ROOT/lib/engines/llama.sh"
# shellcheck source=lib/engines/gufo.sh
source "$LLM_ROOT/lib/engines/gufo.sh"

cat > "$LLM_GGUF_META" <<'PY'
import json, os, sys
json.dump(json.loads(os.environ.get("FIXTURE_JSON", "{}")), sys.stdout)
PY
cat > "$LLM_GGUF_PLE" <<'PY'
import os, sys
sys.stdout.write(os.environ.get("FIXTURE_PLE", "0"))
PY

pass=0 fail=0
check() {
    local desc="$1" ok="$2"
    if [[ "$ok" == "0" ]]; then
        log_ok "$desc"; pass=$((pass+1))
    else
        log_error "$desc"; fail=$((fail+1))
    fi
}

argv_has() {
    local want="$1" i
    for i in "${PROFILE_ARGS[@]}"; do
        [[ "$i" == "$want" ]] && return 0
    done
    return 1
}

argv_pair() {
    local key="$1" val="$2" i
    for ((i=0; i<${#PROFILE_ARGS[@]}-1; i++)); do
        [[ "${PROFILE_ARGS[$i]}" == "$key" && "${PROFILE_ARGS[$((i+1))]}" == "$val" ]] && return 0
    done
    return 1
}

# ---------------------------------------------------------------- gufo ------
LAGUNA="$SANDBOX/models/Laguna-S-2.1-UD-Q4_K_XL-00001-of-00003.gguf"
DRAFTER="$SANDBOX/models/Laguna-S-2.1-DFlash-BF16-gufo.gguf"
: > "$LAGUNA"; : > "$DRAFTER"
export FIXTURE_JSON='{"general.architecture":"laguna","laguna.block_count":61,"laguna.attention.head_count":40}'
LLM_ENGINE=gufo
LLM_CTX=0 LLM_SESSIONS=1 LLM_KV_CACHE=q8_0 LLM_SPARSE_ATTN=auto LLM_BIAS=mtp
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true

[[ "$PROFILE_SPEC" == "dflash2" ]]; check "gufo: finds the DFlash drafter" $?
[[ -z "$PROFILE_DRAFT_TOKENS" ]]; check "gufo: publishes no draft count of its own" $?
argv_has "--dflash-model"; check "gufo: renders --dflash-model" $?
! argv_has "-d"; check "gufo: does not pass the draft count gufo ignores" $?
engine_env_gufo
[[ "${LAGUNA_KV_CACHE_TYPE:-}" == "q8_0" ]]; check "gufo: --kv-cache q8_0 sets LAGUNA_KV_CACHE_TYPE" $?
[[ "${LAGUNA_SPARSE_ATTN:-}" == "1" ]]; check "gufo: sparse attention is on by default for Laguna" $?

# Disk checkpoints are off unless asked for. On a host whose model fills the
# pool the tier is written but never read back - promoting a checkpoint needs
# free RAM at or above the cache floor, which a resident model does not leave -
# so serving measured 335 GB written across 540 evictions with zero restores.
! argv_has "--cache-disk"; check "gufo: renders no --cache-disk by default" $?

LLM_CACHE_DISK=on
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true
argv_pair "--cache-disk" "$SANDBOX/kv/Laguna-S-2.1-UD-Q4_K_XL"
check "gufo: --cache-disk on names the per-model directory" $?
[[ ! -d "$SANDBOX/kv/Laguna-S-2.1-UD-Q4_K_XL" ]]
check "gufo: a dry run does not create the cache directory" $?

LLM_CACHE_DISK=/tmp/explicit-kv
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true
argv_pair "--cache-disk" "/tmp/explicit-kv"
check "gufo: --cache-disk uses the named directory" $?

LLM_CACHE_DISK=off
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true
! argv_has "--cache-disk"; check "gufo: --cache-disk off renders no disk cache" $?
unset LLM_CACHE_DISK

# `auto` is the documented default and the value config/llm.conf.example
# suggests. It means "use what discovery found"; reading it as a mode of its
# own rendered no --speculative at all and left the engine autoregressive.
LLM_SPEC=auto
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "dflash2" ]]; check "gufo: --spec auto keeps the discovered drafter" $?
engine_render_gufo || true
argv_pair "--speculative" "dflash2"; check "gufo: --spec auto renders the discovered mode" $?

# A forced mode carries the drafter of its own kind. Laguna ships a DFlash
# drafter and no MTP head, so forcing MTP must not hand --mtp-model the DFlash
# file, and must not quietly decode autoregressively either.
LLM_SPEC=mtp
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ -z "$PROFILE_DRAFT_MODEL" ]]
check "gufo: --spec mtp does not borrow the DFlash drafter" $?
! engine_render_gufo 2>/dev/null; check "gufo: --spec mtp without an MTP head is refused" $?
unset LLM_SPEC

# The bias a run gets when nobody names one. Laguna's DFlash2 drafter predicts
# from the target's hidden states and q8_0 perturbs those (57% -> 41%
# acceptance), so its default stays the context profile: q8_0 rows buy the
# native 262,144-token window. The drafter is still kept, because the runner
# measures acceptance per request and suspends drafting when it stops paying.
unset LLM_BIAS LLM_KV_CACHE
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_BIAS" == "context" ]]
check "gufo: Laguna's default bias is context" $?
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: Laguna's default keeps q8_0 KV" $?
[[ "$PROFILE_SPEC" == "dflash2" ]]
check "gufo: Laguna's default keeps the drafter for the acceptance gate" $?

# Block-sparse attention is the long-context prefill lever and is approximate
# above about 18.5k tokens. It is on by default because decode never reaches it
# (a call needs 256 tokens to take the sparse path), and an explicit request
# either way still wins.
LLM_SPARSE_ATTN=off
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true
engine_env_gufo
[[ -z "${LAGUNA_SPARSE_ATTN:-}" ]]; check "gufo: --sparse-attn off reaches the engine" $?

LLM_SPARSE_ATTN=on
profile_reset
engine_solve_gufo "$LAGUNA" || true
engine_render_gufo || true
engine_env_gufo
[[ "${LAGUNA_SPARSE_ATTN:-}" == "1" ]]; check "gufo: --sparse-attn on reaches the engine" $?

# The speed bias is where speculation is paid for: 64K of f16 K/V leaves the
# room a drafter needs, so it keeps the draft the other biases give up.
LLM_SPARSE_ATTN=auto LLM_BIAS=speed
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "dflash2" ]]; check "gufo: --bias speed keeps the draft" $?
engine_render_gufo || true
engine_env_gufo
[[ "$PROFILE_SPARSE_ATTN" == "off" && -z "${LAGUNA_SPARSE_ATTN:-}" ]]
check "gufo: --bias speed trades sparse for exact 64K decode" $?

LLM_BIAS=context
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "dflash2" ]]
check "gufo: --bias context keeps Laguna's draft for the acceptance gate" $?

# Prose is the same profile with the drafter given up. On narrative it never
# clears the runner's acceptance gate (8.6% over 1008 proposals at 80-92k), so
# it is resident memory that drafts nothing; the native window and the sparse
# prefill lever are what a long document actually needs.
LLM_BIAS=prose
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "off" ]]; check "gufo: --bias prose gives up the draft" $?
[[ -z "$PROFILE_DRAFT_MODEL" ]]; check "gufo: --bias prose renders no drafter path" $?
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: --bias prose keeps q8_0 KV" $?
[[ "$PROFILE_SPARSE_ATTN" == "on" ]]
check "gufo: --bias prose keeps the sparse prefill lever" $?
engine_render_gufo || true
! argv_has "--dflash-model"; check "gufo: --bias prose passes no --dflash-model" $?
[[ "$PROFILE_BIAS" == "prose" ]]; check "gufo: the profile names the prose bias" $?

# An explicit --spec outranks the bias the way --kv-cache does. A bias supplies
# a default; it does not overrule a request. This is how the F16 case is asked
# for, and it is the pairing the documented 24.5 tok/s describes.
LLM_BIAS=prose LLM_SPEC=dflash2
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "dflash2" ]]
check "gufo: --spec dflash2 outranks the prose bias" $?
engine_render_gufo || true
argv_has "--dflash-model"; check "gufo: an explicit --spec still renders the drafter" $?

# `auto` is not a request: it is the documented default meaning "use what
# discovery found", which the bias is then free to steer.
LLM_BIAS=prose LLM_SPEC=auto
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_SPEC" == "off" ]]
check "gufo: --spec auto leaves the prose bias free to drop the draft" $?
unset LLM_SPEC

# The context bias buys room, and q8_0 KV is how: a row keeps 53% of its f16
# bytes. An explicit --kv-cache is the narrower request and outranks it.
LLM_BIAS=context
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: --bias context selects q8_0 KV" $?

LLM_BIAS=context LLM_KV_CACHE=f16
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]; check "gufo: --kv-cache outranks the bias" $?

LLM_BIAS=quality
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]; check "gufo: --bias quality pins f16 KV" $?

# Families with no cache switch must fall back to f16 instead of rendering a
# q8_0 request the extension cannot honor.
LLM_BIAS=context
export FIXTURE_JSON='{"general.architecture":"deepseek2","deepseek2.block_count":61}'
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]
check "gufo: q8_0 KV falls back to f16 where the family has no switch" $?

# Sparse attention is a Laguna switch. A family without one must report n/a
# rather than a value the adapter never exports.
FLASHNEXT="$SANDBOX/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
: > "$FLASHNEXT"
export FIXTURE_JSON='{"general.architecture":"qwen4exp","qwen4exp.block_count":48,"qwen4exp.nextn_predict_layers":0}'
LLM_BIAS=mtp LLM_SPARSE_ATTN=auto LLM_KV_CACHE=f16
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
engine_render_gufo || true
engine_env_gufo
[[ "$PROFILE_SPARSE_ATTN" == "n/a" ]]
check "gufo: sparse attention is n/a where the family has no switch" $?
[[ -z "${LAGUNA_SPARSE_ATTN:-}" ]]
check "gufo: no sparse env where the family has no switch" $?

# A checkpoint that carries its own MTP block drafts from its own file. gufo
# opens --mtp-model as a GGUF, so the model path is the draft model.
export FIXTURE_JSON='{"general.architecture":"qwen4exp","qwen4exp.block_count":49,"qwen4exp.nextn_predict_layers":1}'
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_SPEC" == "mtp" ]]; check "gufo: an embedded MTP head enables speculation" $?
engine_render_gufo || true
argv_pair "--mtp-model" "$FLASHNEXT"; check "gufo: an embedded MTP head drafts from the model file" $?

# Laguna is the one family that keeps the draft under the context bias, because
# its runner measures acceptance per request and suspends drafting when it
# stops paying. Every other family still gives it up there: the verify rows
# cost real time and those families have no gate to weigh them.
LLM_BIAS=context
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_SPEC" == "off" ]]
check "gufo: --bias context drops the draft for a non-Laguna family" $?
unset LLM_BIAS

# The same head survives `--spec auto`, so a config that sets LLM_SPEC=auto
# keeps the draft instead of falling back to plain decode.
LLM_SPEC=auto
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_SPEC" == "mtp" ]]; check "gufo: --spec auto keeps an embedded MTP head" $?
unset LLM_SPEC

# Flash-Next's default profile: the drafter, q8_0 rows, native context. Its MTP
# head keeps 74% acceptance under q8_0, measured at 85k depth, so the balanced
# bias is also the fast one here.
unset LLM_BIAS LLM_KV_CACHE LLM_CTX
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_BIAS" == "mtp" ]]; check "gufo: flash-next defaults to the mtp bias" $?
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: the mtp bias selects q8_0 KV" $?
engine_render_gufo || true
argv_pair "--speculative" "mtp"; check "gufo: the default profile renders the drafter" $?
engine_env_gufo
[[ "${QWEN_KV_CACHE_TYPE:-}" == "q8_0" ]]
check "gufo: the default profile exports QWEN_KV_CACHE_TYPE" $?

# An explicit --kv-cache still outranks the bias.
LLM_BIAS=mtp LLM_KV_CACHE=f16
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]
check "gufo: --kv-cache outranks the mtp bias" $?
unset LLM_KV_CACHE

# A client that was configured with the file name, or with the model's own
# name, has to reach the same model. The engine's name stays first: it is the
# primary ID /v1/models reports.
export FIXTURE_JSON='{"general.architecture":"qwen4exp","general.name":"Fixture Flash Next","qwen4exp.block_count":49,"qwen4exp.nextn_predict_layers":1}'
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
engine_render_gufo || true
argv_pair "--served-model-name" "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004"
check "gufo: serves the model under its file name" $?
argv_pair "--served-model-name" "Qwen3.8-Flash-Next"
check "gufo: serves the model under its base name" $?
argv_pair "--served-model-name" "Fixture Flash Next"
check "gufo: serves the model under its own GGUF name" $?
[[ "${PROFILE_MODEL_IDS[0]}" == "Fixture Flash Next" ]]
check "gufo: the GGUF name stays the primary served ID" $?
export FIXTURE_JSON='{"general.architecture":"qwen4exp","qwen4exp.block_count":49,"qwen4exp.nextn_predict_layers":1}'

# A projector named for the model is discovered and reaches the engine. gufo
# needs the explicit path because the upstream generic name is ambiguous in a
# directory holding more than one vision model.
PROJECTOR="$SANDBOX/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
: > "$PROJECTOR"
unset LLM_MMPROJ
LLM_VISION=auto
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
engine_render_gufo || true
[[ "$PROFILE_MMPROJ" == "$PROJECTOR" ]]; check "gufo: profile records the discovered projector" $?
argv_pair "--mmproj" "$PROJECTOR"; check "gufo: renders --mmproj" $?

# --no-vision renders no projector.
LLM_VISION=off
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
engine_render_gufo || true
! argv_has "--mmproj"; check "gufo: --no-vision renders no --mmproj" $?

# Flash-Next is a second Qwen extension and reads the same QWEN_KV_CACHE_TYPE,
# so the context bias buys the packed rows here the way it does for qwen.
export FIXTURE_JSON='{"general.architecture":"qwen4exp","qwen4exp.block_count":48,"qwen4exp.nextn_predict_layers":0}'
LLM_VISION=auto LLM_BIAS=context
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_FAMILY" == "qwen-flash-next" ]]; check "gufo: flash-next is its own family" $?
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]
check "gufo: flash-next --bias context selects q8_0 KV" $?
unset QWEN_KV_CACHE_TYPE
PROFILE_ENV=()
engine_env_gufo
[[ "${QWEN_KV_CACHE_TYPE:-}" == "q8_0" ]]
check "gufo: flash-next exports QWEN_KV_CACHE_TYPE" $?

# An explicit --kv-cache still reaches the engine, and the quality bias still
# pins f16.
LLM_BIAS=mtp LLM_KV_CACHE=q8_0
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]
check "gufo: an explicit q8_0 reaches the engine for flash-next" $?
LLM_BIAS=quality
unset LLM_KV_CACHE
profile_reset
engine_solve_gufo "$FLASHNEXT" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]
check "gufo: flash-next --bias quality pins f16 KV" $?

# The same explicit request on a family that has no switch is reported and
# dropped, even under a bias that leaves the cache alone.
export FIXTURE_JSON='{"general.architecture":"deepseek2","deepseek2.block_count":61}'
LLM_BIAS=mtp LLM_KV_CACHE=q8_0
profile_reset
engine_solve_gufo "$LAGUNA" || true
[[ "$PROFILE_KV_CACHE" == "f16" ]]
check "gufo: an explicit q8_0 falls back to f16 where the family has no switch" $?

# Inkling 2. The family is read from metadata, not from the file name, and the
# extension reads INKLING_KV_CACHE_TYPE the way Qwen reads its own.
INKLING="$SANDBOX/models/Inkling-2-Mini-UD-Q4_K_XL.gguf"
INKLING_DRAFTER="$SANDBOX/models/dspark-Inkling-2-Mini-Q8_0.gguf"
: > "$INKLING"; : > "$INKLING_DRAFTER"
export FIXTURE_JSON='{"general.architecture":"inkling2_loop","inkling2_loop.block_count":27}'
LLM_SPARSE_ATTN=auto LLM_BIAS=context LLM_VISION=auto
unset LLM_KV_CACHE LLM_MMPROJ
profile_reset
engine_solve_gufo "$INKLING" || true
[[ "$PROFILE_FAMILY" == "inkling2" ]]; check "gufo: Inkling 2 is detected from its metadata" $?
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: --bias context selects q8_0 KV for Inkling 2" $?
engine_env_gufo
[[ "${INKLING_KV_CACHE_TYPE:-}" == "q8_0" ]]
check "gufo: --kv-cache q8_0 sets INKLING_KV_CACHE_TYPE" $?
[[ "$PROFILE_SPARSE_ATTN" == "n/a" && -z "${LAGUNA_SPARSE_ATTN:-}" ]]
check "gufo: Inkling 2 reports no sparse-attention switch" $?

# Detection does not depend on the file name: the metadata is authoritative.
UNNAMED="$SANDBOX/models/Mystery-27B-UD-Q4_K_XL.gguf"
: > "$UNNAMED"
profile_reset
engine_solve_gufo "$UNNAMED" || true
[[ "$PROFILE_FAMILY" == "inkling2" ]]
check "gufo: inkling2_loop metadata is enough to name the family" $?

# An explicit --kv-cache outranks the bias, and the env follows the profile.
LLM_BIAS=quality LLM_KV_CACHE=q8_0
profile_reset
engine_solve_gufo "$INKLING" || true
[[ "$PROFILE_KV_CACHE" == "q8_0" ]]; check "gufo: --kv-cache outranks the quality bias for Inkling 2" $?
engine_env_gufo
[[ "${INKLING_KV_CACHE_TYPE:-}" == "q8_0" ]]
check "gufo: the explicit q8_0 reaches the engine for Inkling 2" $?

unset LLM_KV_CACHE
LLM_BIAS=mtp
profile_reset
engine_solve_gufo "$INKLING" || true
[[ "$PROFILE_SPEC" == "dspark" ]]; check "gufo: finds the DSpark drafter for Inkling 2" $?
engine_render_gufo || true
argv_pair "--dspark-model" "$INKLING_DRAFTER"
check "gufo: renders --dspark-model for Inkling 2" $?
argv_pair "--speculative" "dspark"; check "gufo: renders --speculative dspark" $?
! argv_has "-d"; check "gufo: leaves the draft count to the model" $?

# Inkling 2 has an image path, so a discovered projector reaches the engine
# instead of being rejected.
INKLING_PROJECTOR="$SANDBOX/models/mmproj-Inkling-2-Mini-BF16.gguf"
: > "$INKLING_PROJECTOR"
LLM_VISION=auto
profile_reset
engine_solve_gufo "$INKLING" || true
engine_render_gufo || true
argv_pair "--mmproj" "$INKLING_PROJECTOR"
check "gufo: renders --mmproj for an Inkling 2 projector" $?

# NemoChonk is a safetensors checkpoint directory, not a GGUF. The MTP layer is
# part of the checkpoint, so gufo drafts from --speculative mtp alone and no
# drafter path is rendered. The extension has no image path and no cache
# switch.
CHONK="$SANDBOX/models/NemoChonk-Nano-95B-A7B-Preview"
mkdir -p "$CHONK"
printf '{"hybrid_layer_pattern":"M-EM-","dim":3072,"vocab_size":262144}\n' > "$CHONK/params.json"
echo '{}' > "$CHONK/tekken.json"
head -c 4096 /dev/zero > "$CHONK/consolidated-00001-of-00001.safetensors"
LLM_VISION=auto LLM_SPARSE_ATTN=auto LLM_SESSIONS=1
unset LLM_BIAS LLM_KV_CACHE LLM_CTX LLM_SPEC
profile_reset
engine_solve_gufo "$CHONK" || true
[[ "$PROFILE_FAMILY" == "nemochonk" ]]; check "gufo: a safetensors checkpoint is the NemoChonk family" $?
[[ "$PROFILE_SPEC" == "mtp" ]]; check "gufo: NemoChonk drafts with its own MTP layer" $?
[[ -z "$PROFILE_DRAFT_MODEL" ]]; check "gufo: NemoChonk has no separate draft file" $?
[[ -z "$PROFILE_MMPROJ" && "$PROFILE_ARCH" == "safetensors" ]]
check "gufo: NemoChonk is a text-only safetensors checkpoint" $?
[[ "$PROFILE_KV_CACHE" == "f16" ]]; check "gufo: NemoChonk has no KV switch, so f16" $?
engine_render_gufo || true
argv_pair "--speculative" "mtp"; check "gufo: renders --speculative mtp for NemoChonk" $?
! argv_has "--mtp-model"; check "gufo: renders no --mtp-model for NemoChonk" $?

# Its runner plans one session at a time, so a higher count is worth saying.
LLM_SESSIONS=2
profile_reset
engine_solve_gufo "$CHONK" || true
[[ "${PROFILE_REASONS[*]}" == *"time-sliced"* ]]
check "gufo: NemoChonk warns that extra sessions are time-sliced" $?
LLM_SESSIONS=1

# The same model as a llama.cpp GGUF: the family is read from its metadata,
# and the MTP head is a sidecar file (mtp-<name>.gguf) unless the conversion
# kept it as the checkpoint's last block (nextn_predict_layers).
CHONK_GGUF="$SANDBOX/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
: > "$CHONK_GGUF"
export FIXTURE_JSON='{"general.architecture":"nemochonk","nemochonk.block_count":40,"nemochonk.context_length":1048576}'
LLM_VISION=auto LLM_SPARSE_ATTN=auto LLM_SESSIONS=1
unset LLM_BIAS LLM_KV_CACHE LLM_CTX LLM_SPEC
profile_reset
engine_solve_gufo "$CHONK_GGUF" || true
[[ "$PROFILE_FAMILY" == "nemochonk" ]]; check "gufo: a NemoChonk GGUF is the NemoChonk family" $?
[[ "$PROFILE_SPEC" == "off" ]]; check "gufo: a GGUF without an MTP head decodes plainly" $?
[[ "$PROFILE_ARCH" == "nemochonk" ]]; check "gufo: the GGUF architecture reaches the profile" $?

CHONK_MTP="$SANDBOX/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
: > "$CHONK_MTP"
profile_reset
engine_solve_gufo "$CHONK_GGUF" || true
[[ "$PROFILE_SPEC" == "mtp" && "$PROFILE_DRAFT_MODEL" == "$CHONK_MTP" ]]
check "gufo: a GGUF finds its MTP sidecar" $?
engine_render_gufo || true
argv_pair "--mtp-model" "$CHONK_MTP"; check "gufo: renders --mtp-model for a GGUF MTP sidecar" $?

rm -f "$CHONK_MTP"
export FIXTURE_JSON='{"general.architecture":"nemochonk","nemochonk.block_count":41,"nemochonk.nextn_predict_layers":1,"nemochonk.context_length":1048576}'
profile_reset
engine_solve_gufo "$CHONK_GGUF" || true
[[ "$PROFILE_SPEC" == "mtp" && -z "$PROFILE_DRAFT_MODEL" ]]
check "gufo: a GGUF with an embedded MTP head drafts from itself" $?
engine_render_gufo || true
argv_pair "--speculative" "mtp"; check "gufo: renders --speculative mtp for an embedded MTP head" $?
! argv_has "--mtp-model"; check "gufo: renders no --mtp-model for an embedded MTP head" $?

# A projector beside a family that has no image path is ignored unless
# --vision asked for it: several releases ship one the extension never reads.
CHONK_MMPROJ="$SANDBOX/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
: > "$CHONK_MMPROJ"
LLM_VISION=auto
profile_reset
engine_solve_gufo "$CHONK_GGUF" || true
engine_render_gufo || true
[[ -z "$PROFILE_MMPROJ" ]]; check "gufo: a projector beside NemoChonk is not loaded" $?
! argv_has "--mmproj"; check "gufo: renders no --mmproj for NemoChonk" $?
LLM_VISION=on
profile_reset
! engine_solve_gufo "$CHONK_GGUF" 2>/dev/null
check "gufo: --vision on a family with no image path is refused" $?
rm -f "$CHONK_MMPROJ"
LLM_VISION=auto

# Modality models. A checkpoint whose config.json names a speech or embedding
# architecture is an extension's model: gufo serves it on its own subcommand,
# and those subcommands share none of the text server's flags. Dispatch is by
# the checkpoint, because gufo has no flag that selects the extension.
EMBEDDING_MODEL="$SANDBOX/models/embeddinggemma-2-300m"
mkdir -p "$EMBEDDING_MODEL"
printf '{"architectures":["EmbeddingGemma2Model"],"model_type":"embedding_gemma2"}\n' > "$EMBEDDING_MODEL/config.json"
head -c 4096 /dev/zero > "$EMBEDDING_MODEL/model-00001-of-00001.safetensors"
ASR_MODEL="$SANDBOX/models/Qwen3-ASR-1.7B"
mkdir -p "$ASR_MODEL"
printf '{"architectures":["Qwen3ASRModel"],"model_type":"qwen3_asr"}\n' > "$ASR_MODEL/config.json"
head -c 4096 /dev/zero > "$ASR_MODEL/model-00001-of-00001.safetensors"
TTS_MODEL="$SANDBOX/models/Qwen3-TTS-1.7B"
mkdir -p "$TTS_MODEL"
printf '{"architectures":["Qwen3TTSModel"],"model_type":"qwen3_tts"}\n' > "$TTS_MODEL/config.json"
head -c 4096 /dev/zero > "$TTS_MODEL/model-00001-of-00001.safetensors"

# The NPU host probes are the only state this section reads. Stub the three of
# them so the decision is tested and not this machine's driver state; the
# blocker's own manifest check stays real.
STUB_NPU_BLOCKER=""
# shellcheck disable=SC2317
npu_present()           { [[ "${STUB_NPU_BLOCKER:-}" != *XDNA* ]]; }
# shellcheck disable=SC2317
npu_xrt_ready()         { [[ "${STUB_NPU_BLOCKER:-}" != *XRT* ]]; }
# shellcheck disable=SC2317
npu_memlock_unlimited() { [[ "${STUB_NPU_BLOCKER:-}" != *memlock* ]]; }

LLM_BUILD_DIR="$SANDBOX/build"
mkdir -p "$LLM_BUILD_DIR/gufo"
printf 'bfpgemm/a.xclbin\nq8gemm/a.xclbin\nqwen3dec/a.xclbin\nqwen3pre/a.xclbin\n' \
    > "$LLM_BUILD_DIR/gufo/npu-artifacts.txt"

unset LLM_NPU LLM_CTX LLM_SESSIONS LLM_KV_CACHE LLM_SPEC LLM_BIAS LLM_MMPROJ
LLM_VISION=auto LLM_SPARSE_ATTN=auto
profile_reset
engine_solve_gufo "$EMBEDDING_MODEL" || true
[[ "$PROFILE_MODALITY" == "embedding" ]]
check "gufo: model_type embedding_gemma2 is the embedding modality" $?
[[ "$PROFILE_FAMILY" == "embeddinggemma-2" ]]
check "gufo: the embedding model names its family" $?
engine_render_gufo || true
[[ "${PROFILE_ARGS[0]}" == "serve" && "${PROFILE_ARGS[1]}" == "embedding" ]]
check "gufo: an embedding model renders serve embedding" $?
! argv_has "--sessions"; check "gufo: an embedding run renders no --sessions" $?
! argv_has "--context"; check "gufo: an embedding run renders no --context" $?
! argv_has "--speculative"; check "gufo: an embedding run renders no --speculative" $?
[[ "$PROFILE_NPU" == "on" ]]; check "gufo: an embedding model turns the NPU on" $?
argv_has "--npu"; check "gufo: the embedding run renders --npu" $?

# The speech subcommands do take a context, and it is dropped at 0 so the
# engine's own default stands.
profile_reset
engine_solve_gufo "$ASR_MODEL" || true
[[ "$PROFILE_MODALITY" == "asr" ]]; check "gufo: model_type qwen3_asr is the asr modality" $?
engine_render_gufo || true
[[ "${PROFILE_ARGS[1]}" == "asr" ]]; check "gufo: an asr model renders serve asr" $?
! argv_has "--context"; check "gufo: asr renders no --context at native context" $?
LLM_CTX=2048
profile_reset
engine_solve_gufo "$ASR_MODEL" || true
engine_render_gufo || true
argv_pair "--context" "2048"; check "gufo: asr renders --context when asked" $?
unset LLM_CTX

profile_reset
engine_solve_gufo "$TTS_MODEL" || true
engine_render_gufo || true
[[ "${PROFILE_ARGS[1]}" == "tts" ]]; check "gufo: model_type qwen3_tts renders serve tts" $?

# The NPU is a modality feature. A text model has no NPU path, so --npu on is
# refused instead of silently ignored.
LLM_NPU=on
profile_reset
! engine_solve_gufo "$LAGUNA" 2>/dev/null
check "gufo: --npu on a text model is refused" $?
profile_reset
engine_solve_gufo "$EMBEDDING_MODEL" || true
engine_render_gufo || true
argv_has "--npu"; check "gufo: --npu on an embedding model renders --npu" $?
LLM_NPU=off
profile_reset
engine_solve_gufo "$EMBEDDING_MODEL" || true
[[ "$PROFILE_NPU" == "off" ]]; check "gufo: --npu off reaches the profile" $?
engine_render_gufo || true
! argv_has "--npu"; check "gufo: --npu off renders no --npu" $?
unset LLM_NPU

# auto falls back with a reason rather than failing: a machine without the
# device, XRT, or a build carrying the designs still serves on the CPU.
STUB_NPU_BLOCKER="XRT missing (llm npu --install)"
profile_reset
engine_solve_gufo "$EMBEDDING_MODEL" || true
[[ "$PROFILE_NPU" == "off" ]]
check "gufo: a blocked NPU falls back to off in auto mode" $?
[[ "${PROFILE_REASONS[*]}" == *"XRT missing"* ]]
check "gufo: the profile says why the NPU is off" $?
engine_render_gufo || true
! argv_has "--npu"; check "gufo: a blocked NPU renders no --npu" $?

# An explicit --npu on is a request: a blocker has to fail the run.
LLM_NPU=on
profile_reset
! engine_solve_gufo "$EMBEDDING_MODEL" 2>/dev/null
check "gufo: --npu on fails when the NPU cannot be used" $?
unset LLM_NPU
STUB_NPU_BLOCKER=""

# The designs are compiled in: a build past a provider change without the NPU
# reports them rather than rendering a subcommand that fails at load.
LLM_BUILD_DIR="$SANDBOX/build-empty"
profile_reset
engine_solve_gufo "$ASR_MODEL" || true
engine_render_gufo || true
[[ "$PROFILE_NPU" == "off" ]] && ! argv_has "--npu"
check "gufo: an empty build manifest disables the NPU" $?
LLM_BUILD_DIR="$SANDBOX/build"

# --------------------------------------------------------------- llama ------
QWEN="$SANDBOX/models/Qwen3.6-Test-UD-Q4_K_XL.gguf"
: > "$QWEN"
export FIXTURE_JSON='{"general.architecture":"qwen3moe","qwen3moe.block_count":40,"qwen3moe.embedding_length":4096,"qwen3moe.attention.head_count":32,"qwen3moe.attention.head_count_kv":4,"qwen3moe.attention.key_length":128,"qwen3moe.attention.value_length":128,"qwen3moe.context_length":32768,"qwen3moe.expert_count":128,"qwen3moe.expert_used_count":8}'
LLM_ENGINE=llama.cpp
LLM_CTX=32768 LLM_SESSIONS=2 LLM_KV_CACHE=q8_0 LLM_BIAS=mtp LLM_SPEC=off
LLM_VISION=auto
unset LLM_MMPROJ
LLM_GPU_BUDGET_BYTES=$(( 60 * 1073741824 ))
profile_reset
engine_solve_llama "$QWEN" || true
engine_render_llama || true

[[ "$PROFILE_CTX" == "32768" ]]; check "llama: --ctx reaches the profile" $?
argv_pair "--cache-type-k" "q8_0"; check "llama: --kv-cache q8_0 maps to --cache-type-k" $?
argv_pair "--cache-type-v" "q8_0"; check "llama: --kv-cache q8_0 maps to --cache-type-v" $?
argv_pair "-np" "2"; check "llama: --sessions maps to -np" $?
argv_has "--no-mmproj"; check "llama: default run disables mmproj" $?
[[ "$PROFILE_SPEC" == "off" ]]; check "llama: --spec off disables drafting" $?

# The same discovery enables llama.cpp vision.
PROJECTOR_L="$SANDBOX/models/mmproj-Qwen3.6-Test-BF16.gguf"
: > "$PROJECTOR_L"
unset LLM_MMPROJ
LLM_VISION=auto
profile_reset
engine_solve_llama "$QWEN" || true
engine_render_llama || true
argv_pair "--mmproj" "$PROJECTOR_L"; check "llama: renders --mmproj for a discovered projector" $?
! argv_has "--no-mmproj"; check "llama: --mmproj replaces --no-mmproj" $?

# JSON contract
json=$(profile_emit_json)
python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["engine"]=="llama.cpp"; assert d["context"]==32768; assert isinstance(d["args"], list); assert d["mmproj"].endswith("mmproj-Qwen3.6-Test-BF16.gguf"); assert d["modality"]=="llm"; assert d["npu"]=="n/a"' <<< "$json"
check "profile: JSON is valid and carries the resolved values" $?

echo ""
printf 'Summary passed=%d failed=%d\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
