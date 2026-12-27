#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Server lifecycle: port ownership, GPU exclusivity, device settle, retry.

[[ -n "${_LLM_PROCESS_LOADED:-}" ]] && return 0
_LLM_PROCESS_LOADED=1

# shellcheck source=lib/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# PIDs listening on a TCP port. Empty when the port is free.
llm_pids_on_port() {
    local port="$1"
    [[ -n "$port" ]] || return 0
    if llm_have lsof; then
        lsof -ti "tcp:$port" 2>/dev/null || true
    elif llm_have ss; then
        ss -ltnpH "sport = :$port" 2>/dev/null | sed -nE 's/.*pid=([0-9]+).*/\1/p' | sort -u
    fi
}

# Stop only processes whose command name matches $2 and that hold $1.
llm_stop_on_port() {
    local port="$1" comm="$2" marker="${3:-}" pid pname
    local pids
    pids=$(llm_pids_on_port "$port")
    [[ -n "$pids" ]] || return 0
    local stopped=0
    for pid in $pids; do
        pname=$(ps -p "$pid" -o comm= 2>/dev/null || true)
        [[ "$pname" == "$comm" ]] || continue
        log_warn "Stopping stale $comm on port $port (pid $pid)"
        kill -TERM "$pid" 2>/dev/null || true
        stopped=1
    done
    (( stopped )) || return 0
    # A server with GiB of state mapped has real shutdown work to do: free the
    # context and tear the HIP context down. Killing it after one second makes
    # the exit a signal death (137), which the supervisor that started it reads
    # as a crash and answers by reloading the model beside this start. Wait
    # for the exit the signal asked for before reaching for SIGKILL.
    local timeout="${LLM_STOP_TIMEOUT_SECONDS:-30}" waited=0 alive
    while (( waited < timeout )); do
        alive=0
        for pid in $pids; do
            pname=$(ps -p "$pid" -o comm= 2>/dev/null || true)
            [[ "$pname" == "$comm" ]] && alive=1
        done
        (( alive )) || break
        sleep 1
        waited=$(( waited + 1 ))
    done
    for pid in $pids; do
        pname=$(ps -p "$pid" -o comm= 2>/dev/null || true)
        [[ "$pname" == "$comm" ]] || continue
        kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    done
    # The exit marker is what makes the next start wait for the device. A
    # server stopped here never wrote one, and a large mapping that is still
    # being released is how a cold load ends up reading memory it should not.
    [[ -n "$marker" ]] && date +%s > "$marker" 2>/dev/null || true
    return 0
}

# Wait for every process of this executable name to go away. A killed server
# stays visible for a moment, and the exclusivity check would then refuse the
# very start that just replaced it.
#   llm_wait_process_gone <process-name> [seconds]
llm_wait_process_gone() {
    local comm="$1" limit="${2:-10}" waited=0
    [[ -n "$comm" ]] || return 0
    while (( waited < limit )); do
        pgrep -x "$comm" >/dev/null 2>&1 || return 0
        sleep 1
        waited=$(( waited + 1 ))
    done
    return 0
}

# Refuse to start a second engine process that would share the GPU.
#   llm_assert_gpu_exclusive <process-name>
# Matching is on the executable name, not the command line: a shell, an
# editor, or a grep that merely mentions the engine must not block a start.
llm_assert_gpu_exclusive() {
    local comm="$1"
    [[ -n "$comm" ]] || return 0
    local pids pid
    pids=$(pgrep -x "$comm" 2>/dev/null || true)
    local offenders=()
    for pid in $pids; do
        [[ "$pid" == "$$" || "$pid" == "$PPID" ]] && continue
        offenders+=("$pid")
    done
    (( ${#offenders[@]} == 0 )) && return 0

    log_error "Another $comm is already running (pid ${offenders[*]}):"
    for pid in "${offenders[@]}"; do
        local args sessions port
        args=$(ps -p "$pid" -o args= 2>/dev/null || echo "$pid")
        log_error "  $args"
        # Why the log still shows the previous plan: this process is the one
        # writing it. Naming its own session count and port is the difference
        # between "my option was ignored" and "my launch never happened".
        sessions=$(printf '%s' "$args" | sed -n 's/.*--sessions \([0-9][0-9]*\).*/\1/p')
        port=$(printf '%s' "$args" | sed -n 's/.*--port \([0-9][0-9]*\).*/\1/p')
        [[ -n "$sessions" || -n "$port" ]] &&
            log_error "  that server is running with sessions=${sessions:-?} on port ${port:-?}, and it owns the log you are reading"
    done
    log_error "Only one server can hold the GPU at a time."
    log_error "It holds a different port than the one you asked for, so this run will not stop it."
    log_error "Stop it first (Ctrl-C in its terminal), then start again."
    return 1
}

# UMA devices need a moment after a large mapping is released. The marker
# records when the previous server exited; a cold start is not delayed.
llm_wait_device_settle() {
    local marker="$1"
    local settle="${LLM_DEVICE_SETTLE_SECONDS:-120}"
    [[ "$settle" =~ ^[0-9]+$ ]] || settle=0
    (( settle <= 0 )) && return 0
    [[ -f "$marker" ]] || return 0
    local now last age wait
    now=$(date +%s)
    last=$(cat "$marker" 2>/dev/null || echo 0)
    [[ "$last" =~ ^[0-9]+$ ]] || return 0
    age=$(( now - last )); (( age < 0 )) && age=0
    if (( age < settle )); then
        wait=$(( settle - age ))
        log_info "Waiting ${wait}s for the device to settle"
        sleep "$wait"
    fi
}

_llm_write_exit_marker() {
    date +%s > "$_LLM_EXIT_MARKER" 2>/dev/null || true
}

# Keep the last few runs' logs.
#
# The supervisor opens the log with `tee`, which truncates it, so a restart
# destroyed the only record of what the previous run did. Diagnosing a fault
# then costs a reproduction: a corruption report was lost that way, and the
# restart that made the symptom stop is the same command that erased the
# evidence. Rotated aside, the previous run stays readable until the ring
# wraps.
#   llm_rotate_log <log-file> [keep]
llm_rotate_log() {
    local log_file="$1" keep="${2:-${LLM_LOG_KEEP:-5}}"
    [[ "$keep" =~ ^[0-9]+$ ]] || keep=5
    (( keep <= 0 )) && return 0
    [[ -f "$log_file" ]] || return 0
    local i target
    # The oldest copy is dropped; every other one moves down a slot.
    rm -f "$log_file.$keep" 2>/dev/null || true
    for (( i = keep - 1; i >= 1; i-- )); do
        target="$log_file.$(( i + 1 ))"
        [[ -f "$log_file.$i" ]] && mv -f "$log_file.$i" "$target" 2>/dev/null
    done
    cp -f "$log_file" "$log_file.1" 2>/dev/null ||
        mv -f "$log_file" "$log_file.1" 2>/dev/null || true
}

# Is a load failure the heap's to recover from?
#
# The retry exists for the case that a previous instance left the device
# fragmented, which surfaces as an allocation failure and can clear once the
# device settles. A load that named a problem with the plan instead (a context
# the device cannot back, a model the engine cannot open) fails identically on
# every attempt, and each attempt costs a full device settle.
_llm_load_failure_is_transient() {
    local log_file="$1"
    grep -Eqi 'out of memory|outofmemory|bad_alloc|failed to allocate|cannot allocate|unable to allocate' "$log_file" 2>/dev/null
}

# Whether the supervisor restarts a server that was ready and then died.
# Off by default: a server the user stopped by hand must stay stopped.
_llm_restart_enabled() {
    llm_truthy "${LLM_RESTART:-}"
}

# A stop the user asked for, not a fault. gufo exits 0 on its graceful
# SIGINT/SIGTERM path; these codes only appear when the signal outran the
# handler, and restarting through them would fight a Ctrl-C or systemctl stop.
_llm_status_is_user_stop() {
    case "$1" in
        130|143) return 0 ;;
        *) return 1 ;;
    esac
}

# Run a server in the foreground.
#   llm_supervise <ready-regex> <log-file> <marker-file> <argv...>
# A process that logged readiness and later died is not restarted behind the
# user's back. With LLM_RESTART on (llm serve --restart) it is, up to
# LLM_RESTART_ATTEMPTS consecutive crashes: a GPU queue abort poisons the
# context, so a fresh process is the only recovery. A run that stayed up for
# LLM_RESTART_RESET_SECONDS counts as healthy and refills that budget.
llm_supervise() {
    local ready="$1" log_file="$2" marker="$3"
    shift 3
    local load_attempts="${LLM_LOAD_ATTEMPTS:-3}"
    local restart_attempts="${LLM_RESTART_ATTEMPTS:-3}"
    local restart_reset="${LLM_RESTART_RESET_SECONDS:-300}"
    local load_attempt=1 restarts=0 status started now ran
    # Run the server with errexit suspended so a non-zero status can be
    # inspected, then restore the caller's setting. Leaving errexit on would
    # silently change how the caller behaves after this returns.
    local caller_errexit=0
    [[ $- == *e* ]] && caller_errexit=1
    [[ "$load_attempts" =~ ^[0-9]+$ ]] || load_attempts=3
    (( load_attempts < 1 )) && load_attempts=1
    [[ "$restart_attempts" =~ ^[0-9]+$ ]] || restart_attempts=3
    [[ "$restart_reset" =~ ^[0-9]+$ ]] || restart_reset=300

    mkdir -p "$(dirname "$log_file")" 2>/dev/null || true
    llm_rotate_log "$log_file"

    # Record when the server exits so the next start can wait for the device.
    # The marker lives in a global: a single-quoted trap would expand $marker
    # at exit time, when the function's locals are gone, and fail under set -u.
    _LLM_EXIT_MARKER="$marker"
    trap '_llm_write_exit_marker' EXIT

    while true; do
        started=$(date +%s)
        set +e
        "$@" 2>&1 | tee "$log_file"
        status=${PIPESTATUS[0]}
        (( caller_errexit )) && set -e
        (( status == 0 )) && return 0
        if [[ -n "$ready" ]] && grep -Eq "$ready" "$log_file" 2>/dev/null; then
            if _llm_restart_enabled && ! _llm_status_is_user_stop "$status"; then
                now=$(date +%s)
                ran=$(( now - started ))
                (( ran < 0 )) && ran=0
                (( restart_reset > 0 && ran >= restart_reset )) && restarts=0
                if (( restarts < restart_attempts )); then
                    restarts=$(( restarts + 1 ))
                    log_warn "Server exited after serving (exit ${status}); restarting (attempt ${restarts}/${restart_attempts})"
                    _llm_write_exit_marker
                    # Keep the crashed run's log; the next tee truncates it.
                    llm_rotate_log "$log_file"
                    sleep "${LLM_DEVICE_SETTLE_SECONDS:-120}"
                    continue
                fi
                log_error "Server exited after serving (exit ${status}); ${restart_attempts} crashes in a row, not restarting again"
            fi
            return "$status"
        fi
        if ! _llm_load_failure_is_transient "$log_file"; then
            log_error "Server failed during load (exit ${status}); the log reports no allocation failure, so a retry would report the same"
            return "$status"
        fi
        (( load_attempt >= load_attempts )) && return "$status"
        load_attempt=$(( load_attempt + 1 ))
        log_warn "Server failed during load (exit ${status}) after an allocation failure; retrying (attempt ${load_attempt}/${load_attempts})"
        sleep "${LLM_DEVICE_SETTLE_SECONDS:-120}"
    done
}
