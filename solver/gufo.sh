#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# gufo profile solver.
#
# gufo owns its memory plan, so this solver decides policy, not budget:
# family, speculative mode, draft count, context, sessions, KV precision
# and the sparse-attention switch. Engine knobs (family environment
# variables) are applied by lib/engines/gufo.sh, not here.

[[ -n "${_LLM_SOLVER_GUFO_LOADED:-}" ]] && return 0
_LLM_SOLVER_GUFO_LOADED=1

_GUFO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/gguf.sh
source "$_GUFO_DIR/../lib/gguf.sh"
# shellcheck source=lib/models.sh
source "$_GUFO_DIR/../lib/models.sh"
# shellcheck source=lib/npu.sh
source "$_GUFO_DIR/../lib/npu.sh"

_gufo_detect_family() {
    local model="$1" key name
    SOLVER_GUFO_FAMILY="unknown"
    if [[ -d "$model" ]]; then
        # A safetensors checkpoint carries no GGUF header. params.json is its
        # metadata, and the hybrid layer pattern is what the extension probes
        # to recognise the model.
        if [[ -f "$model/params.json" ]] && grep -q '"hybrid_layer_pattern"' "$model/params.json"; then
            SOLVER_GUFO_FAMILY="nemochonk"
        fi
        return 0
    fi
    gguf_read_meta "$model" || SOLVER_GGUF=()
    for key in "${!SOLVER_GGUF[@]}"; do
        case "$key" in
            laguna.*)                  SOLVER_GUFO_FAMILY="laguna"; return 0 ;;
            deepseek2.*)               SOLVER_GUFO_FAMILY="deepseek"; return 0 ;;
            inkling2.*|inkling2_loop.*) SOLVER_GUFO_FAMILY="inkling2"; return 0 ;;
            nemochonk.*)               SOLVER_GUFO_FAMILY="nemochonk"; return 0 ;;
        esac
    done
    name="${model,,}"
    case "$name" in
        *laguna*)     SOLVER_GUFO_FAMILY="laguna" ;;
        *deepseek*)   SOLVER_GUFO_FAMILY="deepseek" ;;
        *inkling*)    SOLVER_GUFO_FAMILY="inkling2" ;;
        *flash-next*) SOLVER_GUFO_FAMILY="qwen-flash-next" ;;
        *nemochonk*)  SOLVER_GUFO_FAMILY="nemochonk" ;;
        *qwen*)       SOLVER_GUFO_FAMILY="qwen" ;;
        *glm*)        SOLVER_GUFO_FAMILY="glm" ;;
        *flint*)      SOLVER_GUFO_FAMILY="flint" ;;
        *)            SOLVER_GUFO_FAMILY="unknown" ;;
    esac
}

_gufo_drafter_usable() {
    local family="$1" file="$2" reason
    if reason=$(gguf_validate_drafter "$family" "$file"); then
        return 0
    fi
    SOLVER_GUFO_DRAFTER_REJECT="$reason"
    return 1
}

# The NPU is a modality feature. The designs gufo compiles are the embedding,
# speech-recognition and speech-synthesis towers; no text extension has an
# NPU path, so a text model asking for one is a mistake and not a no-op.
#
# The decision is made here rather than in the adapter because readiness is
# not a property of the model: no device, no XRT, a limited memlock or a
# build past a provider change without the designs all mean the switch cannot
# reach the engine. Each of those names itself in the reason.
_gufo_solve_npu() {
    local modality="$1" request="${LLM_NPU:-auto}" manifest blocker
    SOLVER_GUFO_NPU="off"
    if [[ "$modality" == "llm" ]]; then
        SOLVER_GUFO_NPU="n/a"
        if [[ "$request" == "on" ]]; then
            SOLVER_GUFO_NPU_ERROR="no NPU design serves a text model; the designs are the embedding, speech-recognition and speech-synthesis towers"
            return 1
        fi
        return 0
    fi
    if [[ "$request" == "off" ]]; then
        SOLVER_GUFO_REASONS+=("NPU off (--npu off)")
        return 0
    fi
    manifest="${LLM_BUILD_DIR:-${LLM_ROOT:-}/build}/gufo/npu-artifacts.txt"
    blocker=$(npu_blocker "$manifest" "$modality")
    if [[ -n "$blocker" ]]; then
        if [[ "$request" == "on" ]]; then
            SOLVER_GUFO_NPU_ERROR="NPU cannot serve $modality: $blocker"
            return 1
        fi
        SOLVER_GUFO_REASONS+=("NPU off: $blocker")
        return 0
    fi
    SOLVER_GUFO_NPU="on"
    SOLVER_GUFO_REASONS+=("NPU on (--npu $request)")
    return 0
}

# What the profile says about a modality that is not a text model. The
# subcommands share none of the text policy: no speculation, no KV choice, no
# sparse attention, no cache tiers, one session, no bias.
_gufo_solve_modality() {
    local modality="$1"
    SOLVER_GUFO_MODALITY="$modality"
    SOLVER_GUFO_NPU="off"
    SOLVER_GUFO_NPU_ERROR=""
    SOLVER_GUFO_SESSIONS=1
    SOLVER_GUFO_KV_CACHE=""
    SOLVER_GUFO_SPEC="off"
    SOLVER_GUFO_DRAFT_MODEL=""
    SOLVER_GUFO_DRAFT_KIND=""
    SOLVER_GUFO_SPARSE="n/a"
    SOLVER_GUFO_CACHE_DISK=""
    SOLVER_GUFO_BIAS="n/a"
    case "$modality" in
        asr)       SOLVER_GUFO_FAMILY="qwen3-asr" ;;
        tts)       SOLVER_GUFO_FAMILY="qwen3-tts" ;;
        embedding) SOLVER_GUFO_FAMILY="embeddinggemma-2" ;;
    esac
    SOLVER_GUFO_REASONS+=("modality: $modality (gufo serve $modality)")
    _gufo_solve_npu "$modality"
    [[ -n "$SOLVER_GUFO_NPU_ERROR" ]] && return 1
    return 0
}

# Select the drafter of one speculative kind, whatever the family would have
# preferred. A forced mode has to carry its own file: gufo reads --mtp-model,
# --dflash-model and --dspark-model with different loaders, so a sidecar found
# for another backend is not interchangeable.
_gufo_select_drafter() {
    local model="$1" kind="$2" draft nextn
    SOLVER_GUFO_SPEC="off"
    SOLVER_GUFO_DRAFT_MODEL=""
    SOLVER_GUFO_DRAFT_KIND=""
    case "$kind" in
        dflash2)
            draft=$(llm_find_sidecar "$model" dflash) || return 1
            _gufo_drafter_usable dflash "$draft" || return 1
            SOLVER_GUFO_SPEC="dflash2"
            SOLVER_GUFO_DRAFT_MODEL="$draft"
            SOLVER_GUFO_DRAFT_KIND="dflash"
            ;;
        dspark)
            draft=$(llm_find_sidecar "$model" dspark) || return 1
            SOLVER_GUFO_SPEC="dspark"
            SOLVER_GUFO_DRAFT_MODEL="$draft"
            SOLVER_GUFO_DRAFT_KIND="dspark"
            ;;
        mtp)
            if draft=$(llm_find_sidecar "$model" mtp); then
                _gufo_drafter_usable flash-next-mtp "$draft" || return 1
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="mtp"
            else
                # The block lives in the model's own file, so that file is
                # the draft model. gufo has no "embedded" path.
                nextn=$(gguf_get nextn_predict_layers 0)
                (( nextn > 0 )) || return 1
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_DRAFT_MODEL="$model"
                SOLVER_GUFO_DRAFT_KIND="mtp"
            fi
            ;;
        *)
            return 1
            ;;
    esac
    return 0
}

# Only these families' extensions read a cache-type variable. DeepSeek keeps
# its K/V rows in fp16 with no switch, so a q8_0 request there would describe
# a format the engine never applies. The two Qwen extensions share
# QWEN_KV_CACHE_TYPE: the qwen plugin reads it for its own families and the
# Flash-Next plugin reads it for gguf:qwen4exp.
_gufo_has_kv_switch() {
    case "$SOLVER_GUFO_FAMILY" in
        # qwen-flash-next is a second Qwen extension and reads the same
        # QWEN_KV_CACHE_TYPE the qwen one does.
        laguna|qwen|qwen-flash-next|inkling2) return 0 ;;
    esac
    return 1
}

# KV precision a bias selects, unless the user already chose one.
_gufo_bias_kv() {
    local want="$1" bias="$2" explicit="${3:-0}"
    (( explicit )) && return 0
    if [[ "$want" == "q8_0" ]]; then
        if ! _gufo_has_kv_switch; then
            SOLVER_GUFO_REASONS+=("q8_0 KV unavailable for family $SOLVER_GUFO_FAMILY; f16 (bias=$bias)")
            return 0
        fi
    fi
    SOLVER_GUFO_KV_CACHE="$want"
    [[ "$want" == "q8_0" ]] && SOLVER_GUFO_REASONS+=("KV cache q8_0 (bias=$bias)")
    return 0
}

_gufo_drop_spec() {
    local bias="$1" explicit="${2:-0}"
    # An explicit --spec outranks the bias, the same way --kv-cache does. A
    # bias supplies a default; it does not overrule a request.
    (( explicit )) && return 0
    if [[ "$SOLVER_GUFO_SPEC" != "off" ]]; then
        SOLVER_GUFO_SPEC="off"
        SOLVER_GUFO_DRAFT_MODEL=""
        SOLVER_GUFO_DRAFT_KIND=""
        SOLVER_GUFO_REASONS+=("speculative dropped (bias=$bias)")
    fi
}

# The bias a run gets when the user names none. `mtp` is the balanced profile:
# the drafter and q8_0 rows at native context. Laguna is the exception, and the
# measurement is the reason: its DFlash2 drafter predicts from the target's
# tapped hidden states, and a q8_0 cache perturbs exactly those, so acceptance
# falls from 57% to 41% (gufo/docs/internal/models/laguna/KV-Q8.md).
# Flash-Next's MTP head keeps 74% acceptance under q8_0, measured on this host
# at 85k depth. So Laguna's default buys the context with q8_0 rows and keeps
# the native 262,144-token window, the drafter still in hand for the runner's
# gate to measure per request. --bias speed is the profile that trades that
# window for f16 rows and the acceptance it restores.
_gufo_default_bias() {
    case "$SOLVER_GUFO_FAMILY" in
        laguna) printf 'context' ;;
        *) printf 'mtp' ;;
    esac
}

_gufo_solve_spec() {
    local model="$1"
    SOLVER_GUFO_SPEC="off"
    SOLVER_GUFO_DRAFT_MODEL=""
    SOLVER_GUFO_DRAFT_KIND=""

    if [[ "${LLM_SPEC:-}" == "off" ]]; then
        SOLVER_GUFO_REASONS+=("speculative disabled by request")
        return 0
    fi

    local draft
    case "$SOLVER_GUFO_FAMILY" in
        inkling2)
            if draft=$(llm_find_sidecar "$model" dspark); then
                SOLVER_GUFO_SPEC="dspark"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="dspark"
                SOLVER_GUFO_REASONS+=("DSpark drafter: $(basename "$draft")")
            else
                SOLVER_GUFO_REASONS+=("no DSpark drafter found; plain decode")
            fi
            ;;
        deepseek)
            if draft=$(llm_find_sidecar "$model" dspark); then
                SOLVER_GUFO_SPEC="dspark"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="dspark"
                SOLVER_GUFO_REASONS+=("DSpark drafter: $(basename "$draft")")
            else
                SOLVER_GUFO_REASONS+=("no DSpark drafter found; plain decode")
            fi
            ;;
        nemochonk)
            # A safetensors checkpoint carries its MTP layer inside. A GGUF
            # either has it as its last block or ships it as a separate file
            # beside the model (mtp-<name>.gguf).
            if [[ -d "$model" ]]; then
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_REASONS+=("MTP layer in the checkpoint")
            elif (( $(gguf_get nextn_predict_layers 0) > 0 )); then
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_REASONS+=("embedded MTP layer")
            elif draft=$(llm_find_sidecar "$model" mtp); then
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="mtp"
                SOLVER_GUFO_REASONS+=("MTP head: $(basename "$draft")")
            else
                SOLVER_GUFO_REASONS+=("no MTP head found; plain decode")
            fi
            ;;
        qwen)
            if draft=$(llm_find_sidecar "$model" dflash); then
                if _gufo_drafter_usable dflash "$draft"; then
                    SOLVER_GUFO_SPEC="dflash2"
                    SOLVER_GUFO_DRAFT_MODEL="$draft"
                    SOLVER_GUFO_DRAFT_KIND="dflash"
                    SOLVER_GUFO_REASONS+=("DFlash2 drafter: $(basename "$draft")")
                else
                    SOLVER_GUFO_REASONS+=("DFlash2 drafter rejected: $SOLVER_GUFO_DRAFTER_REJECT; plain decode")
                fi
            else
                SOLVER_GUFO_REASONS+=("no DFlash2 drafter found; plain decode")
            fi
            ;;
        qwen-flash-next)
            if draft=$(llm_find_sidecar "$model" dflash) && _gufo_drafter_usable dflash "$draft"; then
                SOLVER_GUFO_SPEC="dflash2"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="dflash"
                SOLVER_GUFO_REASONS+=("DFlash2 drafter: $(basename "$draft")")
            elif draft=$(llm_find_sidecar "$model" mtp) && _gufo_drafter_usable flash-next-mtp "$draft"; then
                SOLVER_GUFO_SPEC="mtp"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="mtp"
                SOLVER_GUFO_REASONS+=("MTP sidecar: $(basename "$draft")")
            else
                local nextn
                nextn=$(gguf_get nextn_predict_layers 0)
                if (( nextn > 0 )); then
                    SOLVER_GUFO_SPEC="mtp"
                    # The block lives in the model's own file, so that file is
                    # the draft model. gufo has no "embedded" path.
                    SOLVER_GUFO_DRAFT_MODEL="$model"
                    SOLVER_GUFO_DRAFT_KIND="mtp"
                    SOLVER_GUFO_REASONS+=("embedded MTP head (nextn_predict_layers=$nextn)")
                else
                    SOLVER_GUFO_REASONS+=("no DFlash2/MTP drafter found; plain decode")
                fi
            fi
            ;;
        laguna)
            if draft=$(llm_find_sidecar "$model" dflash); then
                SOLVER_GUFO_SPEC="dflash2"
                SOLVER_GUFO_DRAFT_MODEL="$draft"
                SOLVER_GUFO_DRAFT_KIND="dflash"
                SOLVER_GUFO_REASONS+=("DFlash2 drafter: $(basename "$draft")")
            else
                SOLVER_GUFO_REASONS+=("no DFlash drafter found; plain decode")
            fi
            ;;
        *)
            SOLVER_GUFO_REASONS+=("unknown family; speculative disabled")
            ;;
    esac

    # `auto` is the documented default and the value config/llm.conf.example
    # suggests: it means "use what discovery just found". Only a named mode
    # forces one, and it must carry the drafter of its own kind.
    case "${LLM_SPEC:-auto}" in
        auto) ;;
        off) ;;
        *)
            if [[ "$LLM_SPEC" == "$SOLVER_GUFO_SPEC" ]]; then
                SOLVER_GUFO_REASONS+=("speculative mode forced: $LLM_SPEC")
            elif _gufo_select_drafter "$model" "$LLM_SPEC"; then
                SOLVER_GUFO_REASONS+=("speculative mode forced: $LLM_SPEC")
            else
                # The renderer refuses a mode with no drafter behind it, which
                # is the honest answer to asking for one this model has not
                # got; silently decoding autoregressively is not.
                SOLVER_GUFO_SPEC="$LLM_SPEC"
                SOLVER_GUFO_DRAFT_MODEL=""
                SOLVER_GUFO_DRAFT_KIND=""
                SOLVER_GUFO_REASONS+=("speculative mode forced: $LLM_SPEC (no drafter of that kind)")
            fi
            ;;
    esac
}

# Where gufo keeps checkpoints it can restore from without RAM. A host that
# cannot spare gufo's reserve after the model loads gets no RAM checkpoints at
# all, and without a disk tier that leaves the snapshot set empty: every turn
# then re-prefills the whole conversation, because a chat client's next prompt
# diverges from the previous one at the tail it just appended. The disk tier
# needs a fixed backing instead of a per-conversation budget and survives a
# restart, so it is on by default; the directory is per model, which are the
# directories gufo locks one at a time.
_gufo_solve_cache_disk() {
    local model="$1" key
    SOLVER_GUFO_CACHE_DISK=""
    # Off unless asked for. On a host whose model fills the pool the disk tier
    # can be written but never read back: promoting a checkpoint needs free
    # RAM at or above the cache floor (about 12.7 GiB with Laguna resident),
    # and the model leaves 1-3 GiB. Serving logs measured 335 GB written over
    # four hours across 540 evictions with zero restores and twelve skipped
    # warms. It is useful on a host with RAM to spare and on a restart, so it
    # stays available - but as a request, not a default.
    case "${LLM_CACHE_DISK:-off}" in
        off|no|0)
            SOLVER_GUFO_REASONS+=("disk checkpoints off (opt in with --cache-disk on or DIR)")
            return 0
            ;;
        on|auto|yes|1) key="" ;;
        *)             key="$LLM_CACHE_DISK" ;;
    esac
    if [[ -z "$key" ]]; then
        key=$(basename "$model" .gguf)
        if [[ "$key" =~ ^(.*)-[0-9]{5}-of-[0-9]{5}$ ]]; then
            key="${BASH_REMATCH[1]}"
        fi
        key="${LLM_KV_CACHE_DIR}/$key"
    fi
    SOLVER_GUFO_CACHE_DISK="$key"
    SOLVER_GUFO_REASONS+=("disk checkpoints: $SOLVER_GUFO_CACHE_DISK")
}

solve_gufo_config() {
    local model="$1"
    SOLVER_GUFO_REASONS=()
    SOLVER_GUFO_MODALITY="$(llm_model_modality "$model")"
    SOLVER_GUFO_NPU_ERROR=""
    SOLVER_GUFO_NPU="n/a"

    SOLVER_GUFO_CTX="${LLM_CTX:-0}"
    SOLVER_GUFO_SESSIONS="${LLM_SESSIONS:-1}"
    SOLVER_GUFO_KV_CACHE="${LLM_KV_CACHE:-f16}"
    SOLVER_GUFO_SPARSE="${LLM_SPARSE_ATTN:-auto}"

    if [[ "$SOLVER_GUFO_MODALITY" != "llm" ]]; then
        _gufo_solve_modality "$SOLVER_GUFO_MODALITY"
        return $?
    fi
    _gufo_detect_family "$model"
    _gufo_solve_npu "llm"
    [[ -n "$SOLVER_GUFO_NPU_ERROR" ]] && return 1

    _gufo_solve_spec "$model"
    _gufo_solve_cache_disk "$model"

    # A bias supplies the default for the dimensions it steers. An explicit
    # --kv-cache, --ctx or --spec outranks it: the narrower request wins.
    # `auto` is not a request; it is the documented default meaning "use what
    # discovery found", which the bias is then free to steer.
    local bias="${LLM_BIAS:-$(_gufo_default_bias)}"
    local kv_explicit=0 spec_explicit=0
    [[ -n "${LLM_KV_CACHE:-}" ]] && kv_explicit=1
    [[ -n "${LLM_SPEC:-}" && "${LLM_SPEC}" != "auto" ]] && spec_explicit=1
    SOLVER_GUFO_BIAS="$bias"
    [[ -z "${LLM_BIAS:-}" ]] && SOLVER_GUFO_REASONS+=("bias: $bias (default for $SOLVER_GUFO_FAMILY)")
    case "$bias" in
        context)
            # The context bias trades fidelity for room, and q8_0 KV is how a
            # row keeps 53% of its f16 bytes for about -3.7% decode.
            _gufo_bias_kv q8_0 "$bias" "$kv_explicit"
            # Laguna keeps the drafter. Its dflash2 acceptance under q8_0
            # averages 41%, and the runner suspends drafting on its own once
            # acceptance stops covering the verify rows, so the drafter is
            # worth more per request than a static drop - which denies it on
            # exactly the text predictable enough to clear that gate. The
            # acceptance history resets on each fresh request, so one poor
            # request cannot keep it off.
            if [[ "$SOLVER_GUFO_FAMILY" != "laguna" ]]; then
                _gufo_drop_spec "$bias" "$spec_explicit"
            fi
            ;;
        prose)
            # Prose at depth, where the drafter does not pay by default.
            # Ordinary narrative at 80-92k measured 8.6% acceptance over 1008
            # proposals while holding 2.08 GiB. That sample predates the gate
            # judging a 210-proposal window and probing a suspension, so it
            # reads the opening of each turn rather than a steady rate - but a
            # median agentic turn here generates 93 tokens, which does not
            # fund a window either. prose is the profile that neither pays the
            # measurement on short turns nor holds the drafter.
            #
            # K/V precision is what clears the threshold: F16 measures 57.4%
            # against q8_0's 41.2%, and the pool holds one F16 session at the
            # native window for about what two q8_0 sessions cost. An explicit
            # --spec dflash2 outranks this drop, which is how the F16 case is
            # asked for; that pairing is what the documented 24.5 tok/s
            # describes. Code and structured output clear the gate even on
            # q8_0 (54% acceptance, 28.31 against 24.94 tok/s) - that is
            # context.
            _gufo_bias_kv q8_0 "$bias" "$kv_explicit"
            _gufo_drop_spec "$bias" "$spec_explicit"
            ;;
        quality)
            _gufo_bias_kv f16 "$bias" "$kv_explicit"
            (( kv_explicit )) || SOLVER_GUFO_REASONS+=("KV cache pinned to f16 (bias=$bias)")
            _gufo_drop_spec "$bias" "$spec_explicit"
            ;;
        speed)
            (( SOLVER_GUFO_CTX == 0 )) && SOLVER_GUFO_CTX=65536
            _gufo_bias_kv f16 "$bias" "$kv_explicit"
            SOLVER_GUFO_SPARSE="off"
            # 64K of f16 K/V leaves room for the drafter; this is the bias
            # where speculation is paid for, and the runner gates it off
            # itself when acceptance stops covering the verify rows.
            [[ "$SOLVER_GUFO_FAMILY" == "laguna" ]] && {
                SOLVER_GUFO_REASONS+=("sparse attention off, speculative kept (bias=speed)")
            }
            ;;
        mtp)
            # Balanced: keep the drafter, and buy the room it needs with q8_0
            # rows rather than by shortening the context. The prediction is
            # the same one the context bias makes; only the drafter differs,
            # because this bias keeps it.
            _gufo_bias_kv q8_0 "$bias" "$kv_explicit"
            if [[ "$SOLVER_GUFO_FAMILY" == "laguna" ]]; then
                SOLVER_GUFO_REASONS+=("q8_0 halves Laguna's DFlash2 acceptance (57% -> 41%); --bias speed keeps the drafter at f16")
            fi
            ;;
    esac

    # An explicit --kv-cache reaches the profile even where the bias does not
    # touch it (the mtp bias), so the family's capability is checked once more
    # against whatever the request ended up being. The profile must describe
    # the format the engine will run, not the one that was asked for.
    if [[ "$SOLVER_GUFO_KV_CACHE" != "f16" ]] && ! _gufo_has_kv_switch; then
        SOLVER_GUFO_REASONS+=("KV cache $SOLVER_GUFO_KV_CACHE unavailable for family $SOLVER_GUFO_FAMILY; f16")
        SOLVER_GUFO_KV_CACHE="f16"
    fi

    # Block-sparse attention is the prefill lever for a long context: with the
    # whole document as the prompt it measured 958.0 tok/s against 694.6 dense
    # at 100,616 tokens, and 965.5 against 633.4 at 141,211
    # (docs/internal/models/laguna/EXPERIMENTS.md). It is the default because
    # decode cannot feel it: the pooled keys are only passed to attention when
    # a call carries at least 256 tokens (kSparseMinTokens), so a decode step
    # at n=1 takes the dense path either way. Measured with speculation off in
    # both runs, decode is 25.23/19.54/15.91 tok/s off against 25.12/19.47/15.82
    # on at 0/32k/72k, and prefill is where it pays: 719 -> 936 tok/s at 72k.
    # Below about 18.5k tokens every candidate block fits the budget and the
    # selection is exact, so the switch costs nothing at short context and is
    # only approximate above it. --sparse-attn off is exact attention for a
    # run that would rather pay that prefill back.
    if [[ "$SOLVER_GUFO_FAMILY" == "laguna" ]]; then
        case "$SOLVER_GUFO_SPARSE" in
            auto)
                SOLVER_GUFO_SPARSE="on"
                SOLVER_GUFO_REASONS+=("sparse attention on (default; exact below ~18.5k tokens, approximate above)")
                ;;
            on)
                SOLVER_GUFO_REASONS+=("sparse attention on (approx above ~18.5k tokens; --sparse-attn off is exact)")
                ;;
        esac
    fi
    # LAGUNA_SPARSE_ATTN is the only sparse-attention switch gufo exports, and
    # the adapter applies it for the Laguna family alone. Reporting a value for
    # another family would describe a setting that never reaches the engine.
    [[ "$SOLVER_GUFO_FAMILY" != "laguna" ]] && SOLVER_GUFO_SPARSE="n/a"
    # NemoChonk's runner offers a serial plan of width one, so sessions are
    # time-sliced: more of them add memory without adding throughput.
    if [[ "$SOLVER_GUFO_FAMILY" == "nemochonk" && "${SOLVER_GUFO_SESSIONS:-1}" -gt 1 ]]; then
        SOLVER_GUFO_REASONS+=("NemoChonk plans one session at a time; --sessions $SOLVER_GUFO_SESSIONS is untested and time-sliced")
    fi
    SOLVER_GUFO_REASONS+=("context: $( ((SOLVER_GUFO_CTX>0)) && echo "$SOLVER_GUFO_CTX" || echo native )")
    return 0
}
