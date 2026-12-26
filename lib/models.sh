#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Model discovery and naming.
#
# One rule set for every engine: a model is a first shard or a single file;
# drafters, projectors and later shards are sidecars, not models.

[[ -n "${_LLM_MODELS_LOADED:-}" ]] && return 0
_LLM_MODELS_LOADED=1

_LLM_MODELS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$_LLM_MODELS_DIR/common.sh"

llm_is_shard() { [[ "$(basename "$1")" =~ ^.*-[0-9]{5}-of-[0-9]{5}\.gguf$ ]]; }
llm_is_first_shard() { [[ "$(basename "$1")" =~ ^.*-00001-of-[0-9]{5}\.gguf$ ]]; }
llm_is_later_shard() { llm_is_shard "$1" && ! llm_is_first_shard "$1"; }

# A checkpoint can also be a directory of safetensors shards. Gufo's
# NemoChonk extension reads Mistral's released checkpoint this way: params.json
# and tekken.json describe the model and the shards hold its weights. The
# modality extensions read HuggingFace's layout instead, where config.json
# describes the model. Either way the directory is the model.
llm_is_model_dir() {
    local dir="$1"
    [[ -d "$dir" && ( -f "$dir/params.json" || -f "$dir/config.json" ) ]] || return 1
    [[ -n "$(find -L "$dir" -maxdepth 1 -name '*.safetensors' -type f -print -quit 2>/dev/null)" ]]
}

# The modality a model serves, which is also the gufo subcommand that runs
# it. gufo has one server per modality and picks none of them from the
# checkpoint, so the runner reads the checkpoint's own config.json instead of
# asking for a flag. Each modality extension keys on the same model_type:
# qwen3_asr/config.cpp and embedding_gemma2/config.cpp reject a checkpoint
# whose value does not match, so this cannot disagree with the engine. A
# GGUF is always a text model; every modality extension reads safetensors.
llm_model_modality() {
    local model="$1" cfg="$1/config.json" type
    [[ -d "$model" && -f "$cfg" ]] || { printf 'llm'; return 0; }
    type=$(python3 - "$cfg" <<'PY' 2>/dev/null
import json, sys
try:
    with open(sys.argv[1]) as f:
        print(json.load(f).get("model_type") or "")
except Exception:
    print("")
PY
    )
    case "$type" in
        qwen3_asr)        printf 'asr' ;;
        qwen3_tts)        printf 'tts' ;;
        embedding_gemma2) printf 'embedding' ;;
        *)                printf 'llm' ;;
    esac
}

# Drafters, projectors and adapter sidecars are not standalone models.
llm_is_sidecar() {
    local base
    base=$(basename "$1" | tr '[:upper:]' '[:lower:]')
    case "$base" in
        *dflash*|*dspark*|mtp-*|*-mtp*|mmproj*|*mmproj*) return 0 ;;
    esac
    return 1
}

llm_model_files() {
    local first="$1" base dir f
    if [[ -d "$first" ]]; then
        find -L "$first" -maxdepth 1 -name '*.safetensors' -type f 2>/dev/null | sort
        return 0
    fi
    if ! llm_is_shard "$first"; then
        printf '%s\n' "$first"
        return 0
    fi
    dir=$(dirname "$first")
    base=$(basename "$first")
    base="${base%-[0-9][0-9][0-9][0-9][0-9]-of-*.gguf}"
    for f in "$dir/$base"-[0-9][0-9][0-9][0-9][0-9]-of-*.gguf; do
        [[ -f "$f" ]] && printf '%s\n' "$f"
    done | sort
}

llm_model_bytes() {
    local total=0 f size
    while IFS= read -r f; do
        # -L for the same reason enumeration uses it: a symlinked model's
        # bytes are its target's bytes, and without it the listing reports the
        # length of the link path instead of the weights.
        size=$(stat -L -c %s "$f" 2>/dev/null || stat -L -f %z "$f" 2>/dev/null || echo 0)
        total=$(( total + size ))
    done < <(llm_model_files "$1")
    printf '%s' "$total"
}

# Strip the shard, quant and -UD segments from a filename.
llm_model_base_name() {
    local base
    if [[ -d "$1" ]]; then
        basename "$1"
        return 0
    fi
    base=$(basename "$1")
    base="${base%.gguf}"
    if [[ "$base" =~ ^(.*)-[0-9]{5}-of-[0-9]{5}$ ]]; then
        base="${BASH_REMATCH[1]}"
    fi
    base="${base%-*}"
    [[ "$base" == *-UD ]] && base="${base%-UD}"
    printf '%s' "$base"
}

# First shard or single file for every model in the model directory.
llm_model_entries() {
    local dir="${1:-$LLM_MODEL_DIR}" f
    [[ -d "$dir" ]] || return 0
    # -L so a model reached through a symlink is still a model. Weights are
    # large and routinely live on another mount, and a link is the only way to
    # keep them discoverable without moving them; `-type f` alone matches the
    # link's own type, so those models were silently invisible.
    while IFS= read -r f; do
        if [[ -d "$f" ]]; then
            llm_is_model_dir "$f" && printf '%s\n' "$f"
            continue
        fi
        llm_is_later_shard "$f" && continue
        llm_is_sidecar "$f" && continue
        printf '%s\n' "$f"
    done < <( { find -L "$dir" -maxdepth 1 -name '*.gguf' -type f 2>/dev/null
                find -L "$dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null
              } | sort)
}

# A name that is in the model directory but is not a model: a later shard, a
# drafter, a projector. Saying which model it belongs to is more use than "no
# model matching", which reads as a discovery failure for a file the user can
# see. Returns 0 when it explained the query.
llm_sidecar_hint() {
    local query="$1" dir="$2"
    local q file="" base lc what="" entry blc owner owners=() f
    q="$(basename "$query")"
    for f in "$dir/$q" "$dir/MTP/$q" "$dir/$q.gguf" "$dir/MTP/$q.gguf"; do
        [[ -f "$f" ]] || continue
        file="$f"
        break
    done
    [[ -n "$file" ]] || return 1

    base="$(basename "$file")"
    if llm_is_later_shard "$file"; then
        log_error "'$base' is a later shard, not a model"
        owner=$(printf '%s' "$base" | sed -E 's/-[0-9]{5}-of-([0-9]{5})\.gguf$/-00001-of-\1.gguf/')
        log_info "The first shard is: $owner"
        return 0
    fi

    lc="${base,,}"
    case "$lc" in
        mtp-*|*-mtp*)     what="an MTP drafter" ;;
        *dflash*)         what="a DFlash drafter" ;;
        *dspark*)         what="a DSpark drafter" ;;
        mmproj*|*mmproj*) what="an image projector" ;;
    esac
    if [[ -z "$what" ]]; then
        return 1
    fi
    log_error "'$base' is $what, not a model"

    while IFS= read -r entry; do
        blc="$(llm_model_base_name "$entry")"
        blc="${blc,,}"
        [[ -n "$blc" && "$lc" == *"$blc"* ]] && owners+=("$(basename "$entry")")
    done < <(llm_model_entries "$dir")
    case ${#owners[@]} in
        0) ;;
        1) log_info "Serve the model it belongs to: ${owners[0]}" ;;
        *)
            log_info "Serve the model it belongs to:"
            for owner in "${owners[@]}"; do log_info "  $owner"; done
            ;;
    esac
    return 0
}

# Resolve a path, an exact basename, or a unique substring to a model path.
llm_resolve_model() {
    local query="$1" dir="${2:-$LLM_MODEL_DIR}"
    [[ "$query" == */ && ${#query} -gt 1 ]] && query="${query%/}"
    if [[ -f "$query" ]] || llm_is_model_dir "$query"; then
        realpath "$query"
        return 0
    fi
    local f base matches=() entries=()
    mapfile -t entries < <(llm_model_entries "$dir")
    for f in "${entries[@]}"; do
        base=$(basename "$f")
        if [[ "$base" == "$query" || "$base" == "$query.gguf" || "$base" == "${query}-00001-of-"* ]]; then
            realpath "$f"; return 0
        fi
    done
    for f in "${entries[@]}"; do
        base=$(basename "$f")
        [[ "${base,,}" == *"${query,,}"* ]] && matches+=("$f")
    done
    case ${#matches[@]} in
        0)
            llm_sidecar_hint "$query" "$dir" && return 1
            log_error "No model matching '$query' in $dir"
            return 1
            ;;
        1) realpath "${matches[0]}" ;;
        *)
            log_warn "Multiple models match '$query':"
            local m
            for m in "${matches[@]}"; do log_warn "  $(basename "$m")"; done
            log_info "Using: $(basename "${matches[0]}")"
            realpath "${matches[0]}"
            ;;
    esac
}

# Find a drafter beside the model. Suffix (Base-DFlash-Quant) and prefix
# (mtp-Base-Quant) layouts are accepted, and the MTP/ subfolder the upstream
# Flash-Next release uses is searched like the model directory. A
# metadata-patched -gufo.gguf copy wins when present.
llm_find_sidecar() {
    local model="$1" pattern="$2"
    shift 2
    local dirs=("$@")
    [[ ${#dirs[@]} -eq 0 ]] && dirs=("$LLM_MODEL_DIR" "$LLM_MODEL_DIR/MTP" "$LLM_MODEL_DIR/disable")
    local base="${model##*/}"
    local base_lc
    base=$(llm_model_base_name "$model")
    base_lc="${base,,}"
    [[ -z "$base_lc" ]] && return 1

    local dir f fb files=()
    for dir in "${dirs[@]}"; do
        [[ -d "$dir" ]] || continue
        mapfile -t files < <(find "$dir" -maxdepth 1 -iname "*${pattern}*.gguf" 2>/dev/null | sort)
        for f in "${files[@]}"; do
            fb=$(basename "$f")
            {
                [[ "${fb,,}" =~ ${base_lc}.*${pattern}.*\.gguf$ ]] ||
                [[ "${fb,,}" =~ ^${pattern}-${base_lc}.*\.gguf$ ]]
            } || continue
            [[ "${fb,,}" == *-gufo.gguf ]] && { printf '%s\n' "$f"; return 0; }
        done
    done
    for dir in "${dirs[@]}"; do
        [[ -d "$dir" ]] || continue
        mapfile -t files < <(find "$dir" -maxdepth 1 -iname "*${pattern}*.gguf" 2>/dev/null | sort)
        for f in "${files[@]}"; do
            fb=$(basename "$f")
            {
                [[ "${fb,,}" =~ ${base_lc}.*${pattern}.*\.gguf$ ]] ||
                [[ "${fb,,}" =~ ^${pattern}-${base_lc}.*\.gguf$ ]]
            } || continue
            printf '%s\n' "$f"
            return 0
        done
    done
    return 1
}

# The image projector (mmproj) that belongs to a model. Upstream names files
# mmproj-<quant>.gguf, which is ambiguous in a directory holding several
# vision models: the wrong projector loads without complaint and produces
# meaningless embeddings. A per-model name (mmproj-<base>-<quant>.gguf) wins,
# and the generic name is accepted last because that is what gufo discovers
# on its own.
llm_find_projector() {
    local model="$1" dir base base_lc f fb files=()
    [[ -f "$model" ]] || return 1
    dir=$(dirname "$model")
    base=$(llm_model_base_name "$model")
    [[ -z "$base" ]] && return 1
    base_lc="${base,,}"
    mapfile -t files < <(find "$dir" -maxdepth 1 -iname 'mmproj*.gguf' -type f 2>/dev/null | sort)
    (( ${#files[@]} )) || return 1

    # Per-model names, BF16 first: gufo's vision encoder is BF16.
    for f in "${files[@]}"; do
        fb=$(basename "$f" | tr '[:upper:]' '[:lower:]')
        case "$fb" in
            "mmproj-${base_lc}-"*.gguf|"mmproj-${base_lc}.gguf") ;;
            *) continue ;;
        esac
        [[ "$fb" == *bf16* ]] && { printf '%s\n' "$f"; return 0; }
    done
    for f in "${files[@]}"; do
        fb=$(basename "$f" | tr '[:upper:]' '[:lower:]')
        case "$fb" in
            "mmproj-${base_lc}-"*.gguf|"mmproj-${base_lc}.gguf") printf '%s\n' "$f"; return 0 ;;
        esac
    done

    # Generic names last, BF16 first.
    for f in "${files[@]}"; do
        fb=$(basename "$f" | tr '[:upper:]' '[:lower:]')
        [[ "$fb" == "mmproj-bf16.gguf" ]] && { printf '%s\n' "$f"; return 0; }
    done
    for f in "${files[@]}"; do
        fb=$(basename "$f" | tr '[:upper:]' '[:lower:]')
        [[ "$fb" == "mmproj-f16.gguf" || "$fb" == "mmproj.gguf" ]] && { printf '%s\n' "$f"; return 0; }
    done
    return 1
}

# The projector a run should use.
#   0 - path on stdout
#   1 - vision is off, or on in auto mode with nothing beside the model
#   2 - the request is unusable (explicit file missing, or --vision with no file)
llm_resolve_projector() {
    local model="$1" path
    if [[ -n "${LLM_MMPROJ:-}" ]]; then
        if [[ ! -f "$LLM_MMPROJ" ]]; then
            log_error "Projector not found: $LLM_MMPROJ"
            return 2
        fi
        if [[ "$LLM_MMPROJ" != *.gguf ]]; then
            log_error "Projector must be a .gguf file: $LLM_MMPROJ"
            return 2
        fi
        realpath "$LLM_MMPROJ"
        return 0
    fi
    case "${LLM_VISION:-auto}" in
        off|false|0) return 1 ;;
        on|true|1)
            if path=$(llm_find_projector "$model"); then
                printf '%s\n' "$path"
                return 0
            fi
            log_error "Vision requested but no projector found for $(basename "$model")"
            log_info "Place mmproj-<model>-BF16.gguf beside the model, or pass --mmproj PATH"
            return 2
            ;;
        *)
            path=$(llm_find_projector "$model") || return 1
            printf '%s\n' "$path"
            return 0
            ;;
    esac
}

llm_list_models() {
    local f size_gib entries modality
    printf '\n%s\n\n' "${CYAN}Models in $LLM_MODEL_DIR${NC}"
    if [[ ! -d "$LLM_MODEL_DIR" ]]; then
        log_warn "Model directory does not exist: $LLM_MODEL_DIR"
        log_warn "Set LLM_MODEL_DIR, or create it and add a GGUF file."
        printf '\n'
        return 1
    fi
    if [[ ! -r "$LLM_MODEL_DIR" ]]; then
        log_error "Model directory is not readable: $LLM_MODEL_DIR"
        return 1
    fi
    entries=$(llm_model_entries)
    if [[ -z "$entries" ]]; then
        printf '  (none)\n\n'
        return 0
    fi
    while IFS= read -r f; do
        size_gib=$(llm_model_bytes "$f")
        modality=$(llm_model_modality "$f")
        [[ "$modality" == "llm" ]] && modality=""
        printf '  %-60s %6.1f GiB  %s\n' "$(basename "$f")" \
            "$(awk -v b="$size_gib" 'BEGIN{print b/1073741824}')" "$modality"
    done < <(llm_model_entries)
    printf '\n'
}
