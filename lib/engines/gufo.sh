#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# gufo engine adapter.
#
# gufo exposes some performance knobs through family environment variables
# (LAGUNA_KV_CACHE_TYPE, QWEN_KV_CACHE_TYPE, INKLING_KV_CACHE_TYPE,
# LAGUNA_SPARSE_ATTN) and the rest through serve flags. This adapter is the
# only place that knows either.

[[ -n "${_LLM_ENGINE_GUFO_LOADED:-}" ]] && return 0
_LLM_ENGINE_GUFO_LOADED=1

_GUFO_ENG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/common.sh
source "$_GUFO_ENG_DIR/common.sh"
# shellcheck source=lib/profile.sh
source "$_GUFO_ENG_DIR/profile.sh"
# shellcheck source=lib/models.sh
source "$_GUFO_ENG_DIR/models.sh"
# shellcheck source=lib/gguf.sh
source "$_GUFO_ENG_DIR/gguf.sh"
# shellcheck source=lib/env.sh
source "$_GUFO_ENG_DIR/env.sh"
# shellcheck source=solver/gufo.sh
source "$_GUFO_ENG_DIR/../solver/gufo.sh"

LLM_BUILD_DIR="${LLM_BUILD_DIR:-$LLM_ROOT/build}"

engine_name_gufo() { printf 'gufo'; }

gufo_binary() { printf '%s/gufo/gufo' "$LLM_BUILD_DIR"; }

engine_env_gufo() {
    case "$SOLVER_GUFO_FAMILY" in
        laguna)
            if [[ "$PROFILE_KV_CACHE" == "q8_0" ]]; then
                export LAGUNA_KV_CACHE_TYPE=q8_0
                PROFILE_ENV+=("LAGUNA_KV_CACHE_TYPE=q8_0")
            else
                unset LAGUNA_KV_CACHE_TYPE
            fi
            if [[ "$PROFILE_SPARSE_ATTN" == "on" ]]; then
                export LAGUNA_SPARSE_ATTN=1
                PROFILE_ENV+=("LAGUNA_SPARSE_ATTN=1")
            else
                unset LAGUNA_SPARSE_ATTN
            fi
            if [[ -n "${LLM_PREFILL_TILE:-}" ]]; then
                export LAGUNA_PREFILL_TILE="$LLM_PREFILL_TILE"
                PROFILE_ENV+=("LAGUNA_PREFILL_TILE=$LLM_PREFILL_TILE")
            fi
            ;;
        qwen|qwen-flash-next)
            if [[ "$PROFILE_KV_CACHE" == "q8_0" ]]; then
                export QWEN_KV_CACHE_TYPE=q8_0
                PROFILE_ENV+=("QWEN_KV_CACHE_TYPE=q8_0")
            else
                unset QWEN_KV_CACHE_TYPE
            fi
            ;;
        inkling2)
            if [[ "$PROFILE_KV_CACHE" == "q8_0" ]]; then
                export INKLING_KV_CACHE_TYPE=q8_0
                PROFILE_ENV+=("INKLING_KV_CACHE_TYPE=q8_0")
            else
                unset INKLING_KV_CACHE_TYPE
            fi
            ;;
        *)
            if [[ -n "$PROFILE_KV_CACHE" && "$PROFILE_KV_CACHE" != "f16" ]]; then
                log_warn "gufo has no KV-cache switch for family '$SOLVER_GUFO_FAMILY'; using its default"
            fi
            ;;
    esac
    # gufo links the HIP runtime from the bundled SDK on every backend.
    llm_env_activate rocm
}



engine_ready_regex_gufo() { printf 'event=listening'; }

engine_solve_gufo() {
    local model="$1"
    PROFILE_ENGINE="gufo"
    PROFILE_MODEL="$model"
    PROFILE_MODEL_NAME="$(basename "$model" .gguf)"
    PROFILE_MODEL_BYTES=$(llm_model_bytes "$model")
    PROFILE_BACKEND="rocm"
    PROFILE_HOST="${LLM_HOST:-127.0.0.1}"
    PROFILE_PORT="${LLM_PORT:-9090}"
    PROFILE_SESSIONS="${LLM_SESSIONS:-1}"

    solve_gufo_config "$model"
    PROFILE_MODALITY="$SOLVER_GUFO_MODALITY"
    PROFILE_NPU="$SOLVER_GUFO_NPU"
    if [[ -n "$SOLVER_GUFO_NPU_ERROR" ]]; then
        log_error "$SOLVER_GUFO_NPU_ERROR"
        return 1
    fi

    # The solver owns the bias: it is the one that knows the family, and the
    # default is family-specific.
    PROFILE_BIAS="${SOLVER_GUFO_BIAS:-${LLM_BIAS:-context}}"
    PROFILE_FAMILY="$SOLVER_GUFO_FAMILY"
    if [[ -d "$model" ]]; then
        PROFILE_ARCH="safetensors"
    else
        PROFILE_ARCH=$(gguf_arch "$model")
    fi
    PROFILE_CTX="$SOLVER_GUFO_CTX"
    PROFILE_SESSIONS="$SOLVER_GUFO_SESSIONS"
    PROFILE_KV_CACHE="$SOLVER_GUFO_KV_CACHE"
    PROFILE_SPEC="$SOLVER_GUFO_SPEC"
    PROFILE_DRAFT_MODEL="$SOLVER_GUFO_DRAFT_MODEL"
    # gufo takes the draft count from the model's speculative defaults and
    # ignores --draft-tokens, so the profile states nothing it does not set.
    PROFILE_DRAFT_TOKENS=""
    [[ "$PROFILE_SPEC" != "off" ]] && SOLVER_GUFO_REASONS+=("draft count: model-declared")
    PROFILE_SPARSE_ATTN="$SOLVER_GUFO_SPARSE"
    PROFILE_CACHE_RAM="${LLM_CACHE_RAM:-}"
    PROFILE_CACHE_DISK="$SOLVER_GUFO_CACHE_DISK"

    # gufo loads a vision projector and rejects an image request without one.
    # The Qwen and Inkling 2 extensions have an image path; the rest do not.
    PROFILE_MMPROJ=""
    local mmproj vision_rc=0
    if [[ "$PROFILE_MODALITY" == "asr" || "$PROFILE_MODALITY" == "tts" ]]; then
        # The audio subcommands take a projector the same way the text server
        # does. gufo finds one it ships with; a sidecar beside the checkpoint
        # is the only way to use any other.
        mmproj=$(llm_resolve_projector "$model" 2>/dev/null) && PROFILE_MMPROJ="$mmproj"
    elif [[ "$PROFILE_MODALITY" != "llm" ]]; then
        : # embedding has no projector
    elif mmproj=$(llm_resolve_projector "$model"); then
        case "$PROFILE_FAMILY" in
            qwen|qwen-flash-next|inkling2) PROFILE_MMPROJ="$mmproj" ;;
            *)
                # A projector beside the model is only a request when --vision
                # asked for it. Several releases ship one (NemoChonk's is not
                # read by the extension) and discovery must not refuse a run
                # over a file it will not use.
                case "${LLM_VISION:-auto}" in
                    on|true|1)
                        log_error "gufo vision is available for the Qwen and Inkling families only; $PROFILE_FAMILY has no image path"
                        return 1
                        ;;
                    *)
                        log_warn "gufo has no image path for family $PROFILE_FAMILY; ignoring $(basename "$mmproj")"
                        ;;
                esac
                ;;
        esac
    else
        vision_rc=$?
        (( vision_rc == 2 )) && return 1
    fi
    if [[ -n "$PROFILE_MMPROJ" ]]; then
        SOLVER_GUFO_REASONS+=("vision: $(basename "$PROFILE_MMPROJ")")
    elif [[ "${LLM_VISION:-auto}" == "off" && -f "$(dirname "$model")/mmproj-BF16.gguf" ]]; then
        log_warn "gufo auto-loads $(dirname "$model")/mmproj-BF16.gguf; --no-vision cannot override it"
    fi

    if [[ "$PROFILE_MODALITY" == "llm" && "$PROFILE_FAMILY" != "laguna" && "${LLM_SPARSE_ATTN:-auto}" != "auto" ]]; then
        log_warn "sparse attention is a Laguna feature; ignoring --sparse-attn for family $PROFILE_FAMILY"
    fi

    local r
    for r in "${SOLVER_GUFO_REASONS[@]}"; do profile_reason "$r"; done
    return 0
}

engine_render_gufo() {
    PROFILE_ARGS=()
    local bin
    bin=$(gufo_binary)
    if [[ ! -x "$bin" ]]; then
        [[ "${LLM_DRY_RUN:-0}" == "1" ]] || { log_error "gufo not built at $bin"; log_info "Build it with: ./llm build --engine gufo"; return 1; }
    fi
    if [[ "$PROFILE_MODALITY" != "llm" ]]; then
        _gufo_render_modality
        return $?
    fi

    PROFILE_ARGS+=(serve llm --model "$PROFILE_MODEL")
    (( PROFILE_CTX > 0 )) && PROFILE_ARGS+=(--context "$PROFILE_CTX")
    PROFILE_ARGS+=(--sessions "$PROFILE_SESSIONS")
    [[ -n "$PROFILE_MMPROJ" ]] && PROFILE_ARGS+=(--mmproj "$PROFILE_MMPROJ")

    case "$PROFILE_SPEC" in
        dflash2)
            if [[ -z "$PROFILE_DRAFT_MODEL" ]]; then
                log_error "no DFlash drafter for $(basename "$PROFILE_MODEL"); use --spec off"
                return 1
            fi
            PROFILE_ARGS+=(--speculative dflash2 --dflash-model "$PROFILE_DRAFT_MODEL")
            ;;
        dspark)
            if [[ -z "$PROFILE_DRAFT_MODEL" ]]; then
                log_error "no DSpark drafter for $(basename "$PROFILE_MODEL"); use --spec off"
                return 1
            fi
            PROFILE_ARGS+=(--speculative dspark --dspark-model "$PROFILE_DRAFT_MODEL")
            ;;
        mtp)
            if [[ -n "$PROFILE_DRAFT_MODEL" ]]; then
                PROFILE_ARGS+=(--speculative mtp --mtp-model "$PROFILE_DRAFT_MODEL")
            elif [[ "$PROFILE_FAMILY" == "nemochonk" ]]; then
                # The MTP layer is part of the checkpoint; there is no draft
                # file to name, and gufo drafts from the model itself.
                PROFILE_ARGS+=(--speculative mtp)
            else
                log_error "no MTP head for $(basename "$PROFILE_MODEL"); install one or use --spec off"
                return 1
            fi
            ;;
        off) ;;
        *)
            # A mode with no branch here would render nothing and leave gufo
            # on its autoregressive default, which reads as a slow engine
            # rather than a wrong request.
            log_error "unsupported speculative mode '$PROFILE_SPEC'; use --spec off, auto, dflash2, mtp or dspark"
            return 1
            ;;
    esac

    if [[ -n "$PROFILE_CACHE_RAM" ]]; then
        if [[ "$PROFILE_CACHE_RAM" == "0" || "$PROFILE_CACHE_RAM" == "off" ]]; then
            PROFILE_ARGS+=(--cache-ram-bytes off)
        elif [[ "$PROFILE_CACHE_RAM" =~ ^[0-9]+$ ]]; then
            PROFILE_ARGS+=(--cache-ram-bytes "$(( PROFILE_CACHE_RAM * 1048576 ))")
        else
            PROFILE_ARGS+=(--cache-ram-bytes "$PROFILE_CACHE_RAM")
        fi
    fi
    if [[ -n "$PROFILE_CACHE_DISK" ]]; then
        # gufo takes an exclusive lock on the directory and fails at startup
        # when it is missing, so it exists before the engine is exec'd.
        if [[ "${LLM_DRY_RUN:-0}" != "1" ]]; then
            mkdir -p "$PROFILE_CACHE_DISK" 2>/dev/null ||
                { log_error "cannot create the disk cache directory $PROFILE_CACHE_DISK"; return 1; }
        fi
        PROFILE_ARGS+=(--cache-disk "$PROFILE_CACHE_DISK")
    fi

    _gufo_render_model_ids

    PROFILE_ARGS+=(--host "$PROFILE_HOST" --port "$PROFILE_PORT")
    [[ "${LLM_LOG_PROGRESS:-0}" == "1" ]] && PROFILE_ARGS+=(--log-progress)

    if [[ -n "${LLM_EXTRA_ARGS:-}" ]]; then
        local extra=()
        read -r -a extra <<< "$LLM_EXTRA_ARGS"
        PROFILE_ARGS+=("${extra[@]}")
    fi
    return 0
}

# The IDs a client may select this model by. The engine serves the GGUF's
# own name unless told otherwise, and a client configured with the file
# name (which is what `llm profile` prints) got model_not_found: 208
# rejections in one session, including every image request. The engine's
# name stays first so /v1/models and any client that already works keep
# the same primary ID.
_gufo_render_model_ids() {
    local -a model_ids=()
    local model_id seen=" "
    model_id=$(gguf_string general.name)
    [[ -n "$model_id" ]] && model_ids+=("$model_id")
    [[ -n "$PROFILE_MODEL_NAME" ]] && model_ids+=("$PROFILE_MODEL_NAME")
    model_id=$(llm_model_base_name "$PROFILE_MODEL")
    [[ -n "$model_id" ]] && model_ids+=("$model_id")
    PROFILE_MODEL_IDS=()
    for model_id in "${model_ids[@]}"; do
        [[ "$seen" == *" $model_id "* ]] && continue
        seen+="$model_id "
        PROFILE_MODEL_IDS+=("$model_id")
        PROFILE_ARGS+=(--served-model-name "$model_id")
    done
}

# The modality subcommands each take their own, narrower flag set. None of
# them has --sessions, --speculative or the cache tiers, and embedding has no
# --context at all, so rendering the text argv for one is rejected at parse
# time - which is why the modality is dispatched here and not in the solver.
_gufo_render_modality() {
    PROFILE_ARGS+=(serve "$PROFILE_MODALITY" --model "$PROFILE_MODEL")
    case "$PROFILE_MODALITY" in
        asr|tts)
            (( PROFILE_CTX > 0 )) && PROFILE_ARGS+=(--context "$PROFILE_CTX")
            [[ -n "$PROFILE_MMPROJ" ]] && PROFILE_ARGS+=(--mmproj "$PROFILE_MMPROJ")
            ;;
    esac
    [[ "$PROFILE_NPU" == "on" ]] && PROFILE_ARGS+=(--npu)
    _gufo_render_model_ids
    PROFILE_ARGS+=(--host "$PROFILE_HOST" --port "$PROFILE_PORT")
    if [[ -n "${LLM_EXTRA_ARGS:-}" ]]; then
        local extra=()
        read -r -a extra <<< "$LLM_EXTRA_ARGS"
        PROFILE_ARGS+=("${extra[@]}")
    fi
    return 0
}

engine_argv_gufo() { printf '%s\n' "$(gufo_binary)" "${PROFILE_ARGS[@]}"; }
