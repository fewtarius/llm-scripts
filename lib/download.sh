#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# HuggingFace model download with shard assembly and integrity checks.

[[ -n "${_LLM_DOWNLOAD_LOADED:-}" ]] && return 0
_LLM_DOWNLOAD_LOADED=1

_LLM_DL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$_LLM_DL_DIR/common.sh"

hf_api_get() { curl -s -L --fail "https://huggingface.co/api/$1" 2>/dev/null; }
hf_search_models() { hf_api_get "models?search=${1// /+}&sort=downloads&direction=-1&limit=${2:-10}" | jq -r '.[].id // empty' 2>/dev/null; }
hf_list_files() { hf_api_get "models/$1" | jq -r '.siblings[].rfilename // empty' 2>/dev/null; }
hf_file_info() { jq -c --arg filename "$1" 'first(.siblings[]? | select(.rfilename == $filename)) // empty' 2>/dev/null; }

# Where a repo-relative file name lands on disk.
#
# Repos that keep each quant in its own directory ("UD-IQ4_XS/model-....gguf")
# are common, but the model directory is flat by contract: the listing, model
# resolution, projector discovery and sidecar filtering all read one level
# deep. The file name already carries the model, so the directory is dropped
# and the basename is the local name.
llm_dl_local() {
    printf '%s/%s' "$1" "${2##*/}"
}

hf_find_gguf() {
    local repo="$1"
    local quant_pattern="${2:-Q4_K_M}"
    local files
    files=$(hf_list_files "$repo") || return 1
    local quant_base="${quant_pattern#*-}"
    local quant_family="${quant_base%%_*}"
    local quant_lc quant_base_lc quant_family_lc
    quant_lc=$(printf '%s' "$quant_pattern" | tr 'A-Z' 'a-z')
    quant_base_lc=$(printf '%s' "$quant_base" | tr 'A-Z' 'a-z')
    quant_family_lc=$(printf '%s' "$quant_family" | tr 'A-Z' 'a-z')
    local matches=()
    while IFS= read -r f; do
        [[ "$f" == *.gguf ]] || continue
        local f_lc
        f_lc=$(printf '%s' "$f" | tr 'A-Z' 'a-z')
        if [[ "$f_lc" =~ [-_]${quant_lc}[-_.] ]] || \
           [[ "$f_lc" =~ [-_]${quant_lc}$ ]] || \
           [[ "$f_lc" =~ [-_]${quant_base_lc}[-_.] ]] || \
           [[ "$f_lc" =~ [-_]${quant_base_lc}$ ]] || \
           [[ "$f_lc" =~ [-_]${quant_family_lc}[-_] ]]; then
            matches+=("$f")
        fi
    done <<< "$files"
    if [[ ${#matches[@]} -eq 0 ]]; then
        while IFS= read -r f; do
            [[ "$f" == *.gguf ]] && matches+=("$f")
        done <<< "$files"
    fi
    printf '%s\n' "${matches[@]}" | sort -t'_' -k2 -V | tac
}

hf_list_quants() {
    local repo="$1"
    local files
    files=$(hf_list_files "$repo") 2>/dev/null || return 1
    echo "$files" | grep -oE '[Qq][0-9]+[_-]?K?_?[SMXL]?' | sort -u | head -20
}

# Download one file from a HuggingFace repo with curl.
#
# This is the transfer path that has no dependency beyond curl, which every
# code path here already needs for the API calls. A machine with no Python and
# no hf CLI can still pull a model. LLM_HF_TOKEN is sent as a bearer token so
# gated repositories work; it is optional for public ones. The bytes land in a
# .part file so an interrupted pull resumes instead of restarting, and only a
# complete transfer is renamed onto the final name.
hf_curl_download() {
    local repo="$1" file="$2" target="$3"
    local part="$target.part"
    local -a auth=()

    if [[ -n "${LLM_HF_TOKEN:-}" ]]; then
        auth=(-H "Authorization: Bearer $LLM_HF_TOKEN")
    fi

    # A repo that keeps its quants in a subdirectory names the file
    # "UD-IQ4_XS/model-00001-of-00002.gguf". curl will not create the parent of
    # the .part file, so a pull of any such repo fails with errno 23.
    mkdir -p -- "$(dirname -- "$target")" || return 1

    # --retry without --retry-all-errors retries only transient responses
    # (408/429/5xx) and timeouts. A missing or gated file fails immediately
    # instead of burning the retry budget on a 404.
    if ! curl -L --fail --retry 8 --retry-delay 5 \
        "${auth[@]}" -C - --progress-bar -o "$part" \
        "https://huggingface.co/$repo/resolve/main/$file"; then
        log_error "Download failed: $file"
        log_error "The partial file is kept as $part; re-run to resume."
        return 1
    fi

    mv -- "$part" "$target"
    return 0
}

# Download one projector (mmproj) from a HuggingFace repo.
#
# The upstream name is mmproj-<quant>.gguf, which does not say which model it
# belongs to. A directory can hold several vision models and the engines load
# a mismatched projector without complaint, so the stored name carries the
# model: mmproj-<base>-<quant>.gguf. That is the name llm_find_projector
# looks for first.
download_projector() {
    local input="$1" file="${2:-mmproj-BF16.gguf}"
    local repo="${input%%:*}"
    local target_dir="${LLM_MODEL_DIR}"
    local base quant info size sha target part have got

    if ! command -v jq >/dev/null 2>&1; then
        log_error "jq is required for --projector but is not installed"
        return 1
    fi
    if ! command -v curl >/dev/null 2>&1; then
        log_error "curl is required for --projector but is not installed"
        return 1
    fi

    info=$(hf_api_get "models/$repo?blobs=true" 2>/dev/null | hf_file_info "$file" || true)
    if [[ -z "$info" ]]; then
        log_error "$repo has no $file"
        echo "  Files: curl -s https://huggingface.co/api/models/$repo" >&2
        return 1
    fi
    size=$(printf '%s' "$info" | jq -r '.size // .lfs.size // empty' 2>/dev/null || true)
    sha=$(printf '%s' "$info" | jq -r '.lfs.sha256 // empty' 2>/dev/null || true)
    [[ ! "$size" =~ ^[0-9]+$ ]] && size=""
    [[ ! "$sha" =~ ^[0-9a-fA-F]{64}$ ]] && sha=""

    base="${repo##*/}"
    case "$base" in
        *-GGUF|*-gguf) base="${base%-*}" ;;
    esac
    quant="BF16"
    if [[ "$file" =~ -([A-Za-z0-9_]+)\.gguf$ ]]; then
        quant="${BASH_REMATCH[1]}"
    fi
    target="$target_dir/mmproj-$base-$quant.gguf"
    part="$target.part"
    mkdir -p "$target_dir"

    if [[ -f "$target" ]]; then
        have=$(stat -c %s "$target" 2>/dev/null || stat -f %z "$target" 2>/dev/null || echo 0)
        if [[ -n "$size" && "$have" != "$size" ]]; then
            echo -e "${YELLOW}Cached projector has wrong size: $target${NC}"
            rm -f -- "$target"
        else
            echo -e "${GREEN}Already exists: $target${NC}"
            if [[ -z "$sha" ]]; then
                return 0
            fi
            got=$(sha256sum "$target" | awk '{ print $1 }')
            if [[ "$got" == "$sha" ]]; then
                echo -e "${GREEN}Checksum OK${NC}"
                return 0
            fi
            echo -e "${RED}Checksum mismatch, downloading again${NC}"
            rm -f -- "$target"
        fi
    fi

    echo -e "${BLUE}Downloading $file from $repo${NC}"
    echo -e "  Target: $target"
    rm -f -- "$part"
    if ! curl -L --fail --progress-bar -C - -o "$part" \
        "https://huggingface.co/$repo/resolve/main/$file"; then
        rm -f -- "$part"
        log_error "Download failed: $file"
        return 1
    fi

    have=$(stat -c %s "$part" 2>/dev/null || stat -f %z "$part" 2>/dev/null || echo 0)
    if [[ -n "$size" && "$have" != "$size" ]]; then
        log_error "Size mismatch: got $have bytes, expected $size"
        rm -f -- "$part"
        return 1
    fi
    if [[ -n "$sha" ]]; then
        got=$(sha256sum "$part" | awk '{ print $1 }')
        if [[ "$got" != "$sha" ]]; then
            log_error "Checksum mismatch: got $got, expected $sha"
            rm -f -- "$part"
            return 1
        fi
    else
        log_warn "No checksum published for $file; size checked only"
    fi
    mv -- "$part" "$target"
    log_ok "Projector: $target"
    return 0
}

download_model() {
    local input="$1"
    local quant="${2:-Q4_K_M}"
    local target_dir="${LLM_MODEL_DIR}"
    local repo=""

    # The HuggingFace helpers pipe through jq and swallow stderr, so a missing
    # jq otherwise presents as "no models found" rather than a missing tool.
    if ! command -v jq >/dev/null 2>&1; then
        log_error "jq is required for --download but is not installed"
        log_error "Install it with: sudo pacman -S jq   (or: ./scripts/install-deps.sh)"
        return 1
    fi

    if [[ "$input" == *"/"* ]]; then
        repo="${input%%:*}"
        if [[ "$input" == *":"* ]]; then
            quant="${input##*:}"
        fi
    else
        echo -e "${BLUE}Searching HuggingFace for: $input${NC}"
        local search_results
        search_results=$(hf_search_models "$input" 10)
        if [[ -z "$search_results" ]]; then
            echo -e "${RED}No models found matching: $input${NC}"
            return 1
        fi
        local found=false
        while IFS= read -r candidate; do
            local gguf_files
            gguf_files=$(hf_find_gguf "$candidate" 2>/dev/null)
            if [[ -n "$gguf_files" ]]; then
                repo="$candidate"
                echo -e "${GREEN}Found repo: $repo${NC}"
                found=true
                break
            fi
        done <<< "$search_results"
        if [[ "$found" != "true" ]]; then
            echo -e "${RED}No GGUF files found for any matching model${NC}"
            return 1
        fi
    fi

    # Validate the repository before printing anything: an empty listing
    # means the name is wrong or the request failed, not that it has no quants.
    local repo_files
    repo_files=$(hf_list_files "$repo" 2>/dev/null || true)
    if [[ -z "$repo_files" ]]; then
        log_error "No files found for repository: $repo"
        log_error "Expected a HuggingFace repo id that contains GGUF files,"
        log_error "for example unsloth/Qwen3-14B-GGUF:Q4_K_M"
        return 1
    fi

    echo -e "\n${BLUE}Available quantizations in $repo:${NC}"
    local quants
    quants=$(hf_list_quants "$repo")
    if [[ -n "$quants" ]]; then
        echo "$quants" | head -15 | while read -r q; do
            [[ "$q" == "$quant" ]] && echo -e "  $q (selected)" || echo "  $q"
        done
    fi

    echo -e "\n${BLUE}Finding best GGUF file for quant: $quant${NC}"
    local candidates
    candidates=$(hf_find_gguf "$repo" "$quant")
    if [[ -z "$candidates" ]]; then
        echo -e "${RED}No GGUF files found in $repo${NC}"
        return 1
    fi

    local selected=""
    local selected_base=""
    local part_count=1
    local total_parts=1
    local quant_lc quant_family_lc quant_base_lc
    local f f_lc
    quant_lc=$(printf '%s' "$quant" | tr 'A-Z' 'a-z')
    quant_family_lc=$(printf '%s' "${quant%%_*}" | tr 'A-Z' 'a-z')
    quant_base_lc=$(printf '%s' "${quant#*-}" | tr 'A-Z' 'a-z')

    local matches=()
    while IFS= read -r f; do
        f_lc=$(printf '%s' "$f" | tr 'A-Z' 'a-z')
        if [[ "$f_lc" =~ [-_]${quant_lc}[-_.] ]] || [[ "$f_lc" =~ [-_]${quant_lc}$ ]] || [[ "$f_lc" == *"${quant_lc}"*.gguf ]]; then
            matches+=("$f")
        fi
    done <<< "$candidates"

    if [[ ${#matches[@]} -eq 0 ]]; then
        while IFS= read -r f; do
            f_lc=$(printf '%s' "$f" | tr 'A-Z' 'a-z')
            if [[ "$f_lc" =~ [-_]${quant_family_lc}[-_] ]]; then
                matches+=("$f")
            fi
        done <<< "$candidates"
    fi

    if [[ ${#matches[@]} -eq 0 ]]; then
        f=$(head -1 <<< "$candidates")
        [[ -n "$f" ]] && matches=("$f")
    fi

    # A shard set matches the quant equally, so the candidate order cannot pick
    # the model: it would just as happily start from -00008-of-00009 and pull
    # a tail shard as the model's first file. The lowest part number is the
    # entry point.
    local best_part=""
    for f in "${matches[@]}"; do
        local part=1
        if [[ "$f" =~ -([0-9]+)-of-[0-9]+\.gguf$ ]]; then
            part=$((10#${BASH_REMATCH[1]}))
        fi
        if [[ -z "$best_part" ]] || (( part < best_part )); then
            best_part="$part"
            selected="$f"
        fi
    done

    if [[ -z "$selected" ]]; then
        echo -e "${RED}Could not determine filename${NC}"
        return 1
    fi

    if [[ "$selected" =~ ^(.*?)-([0-9]+)-of-([0-9]+)\.gguf$ ]]; then
        selected_base="${BASH_REMATCH[1]}"
        part_count="${BASH_REMATCH[2]}"
        total_parts="${BASH_REMATCH[3]}"
        echo -e "${BLUE}Detected multi-part file ($part_count of $total_parts)${NC}"
    fi

    local all_files=()
    all_files+=("$selected")
    if [[ -n "$selected_base" ]]; then
        while IFS= read -r f; do
            [[ " ${all_files[*]} " == *" $f "* ]] && continue
            # Compare the base as a string. Interpolating a path that carries a
            # "/" into a regex needs escaping, and tr '/' '\\/' produces a
            # backslash rather than an escape, so no sibling ever matched and
            # a multi-shard pull fetched the selected shard alone.
            if [[ "$f" =~ ^(.+)-[0-9]+-of-[0-9]+\.gguf$ ]] &&
                [[ "${BASH_REMATCH[1]}" == "$selected_base" ]]; then
                all_files+=("$f")
            fi
        done <<< "$candidates"
    fi

    IFS=$'\n' sorted_files=($(sort -t'_' -k2 -V <<< "${all_files[*]}")); unset IFS
    mkdir -p "$target_dir"

    echo -e "\n${BLUE}Model Download Information${NC}"
    echo ""
    echo -e "  ${GREEN}Repo:${NC}     $repo"
    echo -e "  ${GREEN}Parts:${NC}    ${#sorted_files[@]} file(s) to download"
    for f in "${sorted_files[@]}"; do
        echo -e "    - $f"
    done
    echo -e "  ${GREEN}Quant:${NC}    $quant (requested)"
    echo -e "  ${GREEN}Target:${NC}   $target_dir"
    echo ""

    local files_to_download=()
    local expected_sizes=()
    local expected_shas=()
    local repo_metadata=""
    repo_metadata=$(hf_api_get "models/$repo?blobs=true" 2>/dev/null || true)

    for ((i = 0; i < ${#sorted_files[@]}; i++)); do
        local f="${sorted_files[$i]}"
        local file_info=""
        local expected_size=""
        local expected_sha=""
        if [[ -n "$repo_metadata" ]]; then
            file_info=$(printf '%s' "$repo_metadata" | hf_file_info "$f" || true)
        fi
        if [[ -n "$file_info" ]]; then
            expected_size=$(printf '%s' "$file_info" | jq -r '.size // .lfs.size // empty' 2>/dev/null || true)
            # HuggingFace stores the LFS object digest; it is the SHA-256 of the
            # file bytes, so it is a real integrity check rather than a hint.
            expected_sha=$(printf '%s' "$file_info" | jq -r '.lfs.sha256 // empty' 2>/dev/null || true)
        fi
        [[ ! "$expected_size" =~ ^[0-9]+$ ]] && expected_size=""
        [[ ! "$expected_sha" =~ ^[0-9a-fA-F]{64}$ ]] && expected_sha=""
        expected_sizes[$i]="$expected_size"
        expected_shas[$i]="$expected_sha"

        local local_path
        local_path=$(llm_dl_local "$target_dir" "$f")
        if [[ -f "$local_path" ]]; then
            local local_size
            local_size=$(stat -c %s "$local_path" 2>/dev/null || stat -f %z "$local_path")
            if [[ -n "$expected_size" ]] && [[ "$local_size" != "$expected_size" ]]; then
                echo -e "${YELLOW}Cached file has wrong size: $f${NC}"
                rm -f -- "$local_path"
                files_to_download+=("$f")
            else
                echo -e "${GREEN}Already exists: $f${NC}"
            fi
        else
            files_to_download+=("$f")
        fi
    done

    if [[ ${#files_to_download[@]} -eq 0 ]]; then
        echo -e "${GREEN}All files already cached.${NC}"
        return 0
    fi

    echo -e "${BLUE}Downloading ${#files_to_download[@]} file(s)...${NC}"
    echo ""

    local use_python=false
    local download_tool=""
    local use_curl=false
    local idx=0
    if command -v hf &>/dev/null; then
        download_tool="hf"
    elif command -v huggingface-cli &>/dev/null; then
        download_tool="huggingface-cli"
    else
        use_python=true
    fi

    if [[ "$download_tool" == "hf" ]]; then
        for f in "${files_to_download[@]}"; do
            idx=$((idx + 1))
            echo -e "${BLUE}[$idx/${#files_to_download[@]}] $f${NC}"
            if hf download "$repo" "$f" --local-dir "$target_dir" 2>&1; then
                echo -e "${GREEN}  Downloaded: $f${NC}"
            else
                use_python=true
                break
            fi
        done
    elif [[ "$download_tool" == "huggingface-cli" ]]; then
        echo -e "${YELLOW}Note: huggingface-cli is deprecated. Install the 'hf' CLI instead.${NC}"
        for f in "${files_to_download[@]}"; do
            idx=$((idx + 1))
            echo -e "${BLUE}[$idx/${#files_to_download[@]}] $f${NC}"
            if huggingface-cli download "$repo" "$f" --local-dir "$target_dir" --local-dir-use-symlinks False 2>&1; then
                echo -e "${GREEN}  Downloaded: $f${NC}"
            else
                use_python=true
                break
            fi
        done
    fi

    if [[ "$use_python" == "true" ]]; then
        if python3 -c "import huggingface_hub" 2>/dev/null; then
            for f in "${files_to_download[@]}"; do
                idx=$((idx + 1))
                echo -e "${BLUE}[$idx/${#files_to_download[@]}] $f${NC}"
                if python3 << PYEOF
from huggingface_hub import hf_hub_download
try:
    path = hf_hub_download(
        repo_id='$repo',
        filename='$f',
        local_dir='$target_dir',
        local_dir_use_symlinks=False
    )
    print(f'  Downloaded to: {path}')
except Exception as e:
    print(f'  Error: {e}')
    exit(1)
PYEOF
                then
                    echo -e "${GREEN}  Downloaded: $f${NC}"
                else
                    echo -e "${RED}  Failed: $f${NC}"
                    use_curl=true
                    break
                fi
            done
        else
            # No hf CLI and no huggingface_hub: fall back to curl rather than
            # refusing to download on a machine that has neither.
            log_info "No hf CLI or huggingface_hub, downloading with curl"
            use_curl=true
        fi
    fi

    if [[ "$use_curl" == "true" ]]; then
        local idx=0
        for f in "${files_to_download[@]}"; do
            idx=$((idx + 1))
            echo -e "${BLUE}[$idx/${#files_to_download[@]}] $f${NC}"
            # The repo path names the URL; the local name is flat.
            if hf_curl_download "$repo" "$f" "$(llm_dl_local "$target_dir" "$f")"; then
                echo -e "${GREEN}  Downloaded: $f${NC}"
            else
                echo -e "${RED}  Failed: $f${NC}"
                return 1
            fi
        done
    fi

    # The hf CLI and huggingface_hub both reproduce the repo directory under
    # --local-dir, so anything they fetched for a subdirectory repo is moved
    # up to the flat name here. curl wrote the flat name directly and is
    # skipped by the existence check.
    for f in "${files_to_download[@]}"; do
        if [[ "$f" == */* && -f "$target_dir/$f" ]]; then
            mv -f -- "$target_dir/$f" "$(llm_dl_local "$target_dir" "$f")"
            rmdir -- "$target_dir/${f%%/*}" 2>/dev/null || true
        fi
    done

    # Track which files came off the network this run. Cached files that passed
    # the size check are not re-hashed: a 40 GB shard costs real time and the
    # bytes we just pulled over the wire are the ones worth verifying.
    local -A just_downloaded=()
    local _dl
    for _dl in "${files_to_download[@]}"; do
        just_downloaded["$_dl"]=1
    done

    local invalid=0
    for ((i = 0; i < ${#sorted_files[@]}; i++)); do
        local f="${sorted_files[$i]}"
        local expected_size="${expected_sizes[$i]}"
        local expected_sha="${expected_shas[$i]:-}"
        local vpath
        vpath=$(llm_dl_local "$target_dir" "$f")
        if [[ ! -f "$vpath" ]]; then
            echo -e "${RED}Missing: $f${NC}"
            invalid=1
            continue
        fi
        if [[ -n "$expected_size" ]]; then
            local local_size
            local_size=$(stat -c %s "$vpath" 2>/dev/null || stat -f %z "$vpath")
            if [[ "$local_size" != "$expected_size" ]]; then
                echo -e "${RED}Invalid size: $f ($local_size bytes; expected $expected_size)${NC}"
                invalid=1
                continue
            fi
        fi
        if [[ -n "$expected_sha" && -n "${just_downloaded[$f]:-}" ]]; then
            local local_sha
            printf '%s' "  Verifying checksum: $f"
            local_sha=$(sha256sum "$vpath" 2>/dev/null | awk '{ print $1 }')
            if [[ "$local_sha" == "$expected_sha" ]]; then
                printf ' %bOK%b\n' "$GREEN" "$NC"
            else
                printf ' %bMISMATCH%b\n' "$RED" "$NC"
                echo -e "${RED}  Expected sha256: $expected_sha${NC}"
                echo -e "${RED}  Actual sha256:   ${local_sha:-<unreadable>}${NC}"
                echo -e "${RED}  Removing corrupt download: $f${NC}"
                rm -f -- "$vpath"
                invalid=1
            fi
        fi
    done

    if [[ $invalid -eq 0 ]]; then
        echo ""
        echo -e "${GREEN}All files downloaded successfully!${NC}"
        return 0
    else
        return 1
    fi
}
