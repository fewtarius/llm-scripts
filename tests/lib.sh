#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 fewtarius
# Library-level tests: model discovery, process guards, environment setup,
# profile emission and pinning. Each library is loaded on its own, which also
# proves it does not depend on the caller having sourced something first.

set -uo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd "$TESTS_DIR/.." && pwd)"
export LLM_ROOT

S="$(mktemp -d)"
cleanup() { rm -rf "$S"; }
trap cleanup EXIT

export LLM_MODEL_DIR="$S/models"
export LLM_CONFIG="$S/absent.conf"
export LLM_STATE_DIR="$S/state"
export LLM_PROFILE_DIR="$S/profiles"
export HOME="$S/home"
mkdir -p "$LLM_MODEL_DIR" "$HOME" "$S/disable"

pass=0 fail=0
ok()   { log_ok "$1"; pass=$((pass+1)); }
bad()  { log_error "$1"; fail=$((fail+1)); }
eq()   { if [[ "$2" == "$3" ]]; then ok "$1"; else bad "$1 (expected '$3', got '$2')"; fi; }

# shellcheck source=lib/log.sh
source "$LLM_ROOT/lib/log.sh"

# --------------------------------------------------------------- models ----
# shellcheck source=lib/models.sh
source "$LLM_ROOT/lib/models.sh"

M="$LLM_MODEL_DIR"
: > "$M/Model-UD-Q4_K_XL.gguf"
: > "$M/Model-UD-Q4_K_XL-00001-of-00002.gguf"
: > "$M/Model-UD-Q4_K_XL-00002-of-00002.gguf"
: > "$M/Model-DFlash-Q8_0-gufo.gguf"
: > "$M/mtp-Model-Q8_0.gguf"
: > "$M/mmproj-Model.gguf"
: > "$M/mmproj-Model-Q8_0.gguf"
: > "$M/mmproj-Model-BF16.gguf"
: > "$M/mmproj-BF16.gguf"
: > "$M/With Space.gguf"
: > "$M/Unique-Alpha-UD-Q4_K_XL.gguf"
mkdir -p "$M/MTP"
: > "$M/MTP/mtp-Unique-Alpha-Q8_0.gguf"

llm_is_later_shard "$M/Model-UD-Q4_K_XL-00002-of-00002.gguf" && ok "later shard recognised" || bad "later shard not recognised"
llm_is_later_shard "$M/Model-UD-Q4_K_XL-00001-of-00002.gguf" && bad "first shard treated as later" || ok "first shard not treated as later"
llm_is_sidecar "$M/Model-DFlash-Q8_0-gufo.gguf" && ok "dflash is a sidecar" || bad "dflash not a sidecar"
llm_is_sidecar "$M/mtp-Model-Q8_0.gguf" && ok "mtp is a sidecar" || bad "mtp not a sidecar"
llm_is_sidecar "$M/mmproj-Model.gguf" && ok "mmproj is a sidecar" || bad "mmproj not a sidecar"
llm_is_sidecar "$M/Model-UD-Q4_K_XL.gguf" && bad "plain model treated as sidecar" || ok "plain model is not a sidecar"

eq "base name strips shard and quant" "$(llm_model_base_name "$M/Model-UD-Q4_K_XL-00001-of-00002.gguf")" "Model"
eq "drafter discovery prefers -gufo" "$(basename "$(llm_find_sidecar "$M/Model-UD-Q4_K_XL.gguf" dflash)")" "Model-DFlash-Q8_0-gufo.gguf"
eq "prefix drafter discovery" "$(basename "$(llm_find_sidecar "$M/Model-UD-Q4_K_XL.gguf" mtp)")" "mtp-Model-Q8_0.gguf"
# The upstream Flash-Next release ships its MTP head in an MTP/ subfolder.
eq "drafter discovery searches the MTP subfolder" "$(basename "$(llm_find_sidecar "$M/Unique-Alpha-UD-Q4_K_XL.gguf" mtp)")" "mtp-Unique-Alpha-Q8_0.gguf"
llm_find_sidecar "$M/Model-UD-Q4_K_XL.gguf" nosuch >/dev/null 2>&1 && bad "missing drafter reported as found" || ok "missing drafter returns failure"
eq "projector discovery prefers a BF16 per-model file" \
    "$(basename "$(llm_find_projector "$M/Model-UD-Q4_K_XL.gguf")")" "mmproj-Model-BF16.gguf"
eq "projector discovery falls back to the generic name" \
    "$(basename "$(llm_find_projector "$M/Unique-Alpha-UD-Q4_K_XL.gguf")")" "mmproj-BF16.gguf"
eq "explicit projector outranks discovery" \
    "$(basename "$(LLM_VISION= LLM_MMPROJ="$M/mmproj-Model-Q8_0.gguf" llm_resolve_projector "$M/Model-UD-Q4_K_XL.gguf")")" \
    "mmproj-Model-Q8_0.gguf"
LLM_VISION=off LLM_MMPROJ= llm_resolve_projector "$M/Model-UD-Q4_K_XL.gguf" >/dev/null 2>&1 \
    && bad "vision off still resolved a projector" || ok "vision off resolves nothing"
mkdir -p "$M/empty"
: > "$M/empty/Lonely-UD-Q4_K_XL.gguf"
LLM_VISION=on LLM_MMPROJ= llm_resolve_projector "$M/empty/Lonely-UD-Q4_K_XL.gguf" >/dev/null 2>&1
[[ $? -eq 2 ]] && ok "vision on without a projector is a hard error" || bad "vision on without a projector was accepted"
eq "entries exclude shards and sidecars" "$(llm_model_entries | wc -l)" "4"
# Weights live on other mounts as often as not, and a link is the only way to
# reach them from the model directory without moving them.
mkdir -p "$S/elsewhere"
head -c 4096 /dev/zero > "$S/elsewhere/Linked-UD-Q4_K_XL.gguf"
ln -sfn "$S/elsewhere/Linked-UD-Q4_K_XL.gguf" "$M/Linked-UD-Q4_K_XL.gguf"
eq "entries follow a symlinked model" "$(llm_model_entries | wc -l)" "5"
eq "resolve a symlinked model" \
    "$(basename "$(llm_resolve_model Linked 2>/dev/null)")" "Linked-UD-Q4_K_XL.gguf"
eq "a symlinked model reports its target's bytes" "$(llm_model_bytes "$M/Linked-UD-Q4_K_XL.gguf")" "4096"
eq "resolve by unique substring" "$(basename "$(llm_resolve_model Unique-Alpha 2>/dev/null)")" "Unique-Alpha-UD-Q4_K_XL.gguf"
eq "resolve a name with a space" "$(basename "$(llm_resolve_model "With Space" 2>/dev/null)")" "With Space.gguf"
llm_resolve_model nosuchmodel >/dev/null 2>&1 && bad "unknown model resolved" || ok "unknown model fails"

# A file that is in the model directory but is not a model - a drafter, a
# projector, a later shard - is named as such and pointed at its model, rather
# than reported as "No model matching" for a file the user can see.
out=$(llm_resolve_model mtp-Model-Q8_0.gguf 2>&1)
[[ "$out" == *"is an MTP drafter, not a model"* && "$out" == *"Model-UD-Q4_K_XL.gguf"* ]] \
    && ok "a named MTP drafter is reported with the model it belongs to" \
    || bad "MTP drafter query got: $out"
out=$(llm_resolve_model mmproj-Model-BF16.gguf 2>&1)
[[ "$out" == *"is an image projector, not a model"* ]] \
    && ok "a named projector is reported as a projector" \
    || bad "projector query got: $out"
out=$(llm_resolve_model Model-UD-Q4_K_XL-00002-of-00002.gguf 2>&1)
[[ "$out" == *"is a later shard"* && "$out" == *"Model-UD-Q4_K_XL-00001-of-00002.gguf"* ]] \
    && ok "a named later shard points at the first shard" \
    || bad "later shard query got: $out"

# A safetensors checkpoint is a directory: params.json and tekken.json
# describe the model and the shards hold its weights. Gufo's NemoChonk
# extension reads it whole, so the directory is a model.
mkdir -p "$M/Chonk-Checkpoint"
printf '{"hybrid_layer_pattern":"M-EM-","dim":3072,"vocab_size":262144}\n' > "$M/Chonk-Checkpoint/params.json"
echo '{}' > "$M/Chonk-Checkpoint/tekken.json"
head -c 1024 /dev/zero > "$M/Chonk-Checkpoint/consolidated-00001-of-00002.safetensors"
head -c 2048 /dev/zero > "$M/Chonk-Checkpoint/consolidated-00002-of-00002.safetensors"
llm_is_model_dir "$M/Chonk-Checkpoint" && ok "a safetensors checkpoint is a model directory" || bad "checkpoint not recognised"
llm_is_model_dir "$M/empty" && bad "a directory without a checkpoint was a model" || ok "a plain directory is not a model"
eq "entries include the checkpoint directory" "$(llm_model_entries | wc -l)" "6"
eq "checkpoint bytes are the shard sum" "$(llm_model_bytes "$M/Chonk-Checkpoint")" "3072"
eq "checkpoint base name is the directory name" "$(llm_model_base_name "$M/Chonk-Checkpoint")" "Chonk-Checkpoint"
eq "resolve a checkpoint directory by its name" \
    "$(basename "$(llm_resolve_model Chonk-Checkpoint 2>/dev/null)")" "Chonk-Checkpoint"
eq "resolve a checkpoint directory by its path" \
    "$(basename "$(llm_resolve_model "$M/Chonk-Checkpoint" 2>/dev/null)")" "Chonk-Checkpoint"

# -------------------------------------------------------------- process ----
# shellcheck source=lib/process.sh
source "$LLM_ROOT/lib/process.sh"

cp /bin/sleep "$S/gufo-test-bin" 2>/dev/null || true
if [[ -x "$S/gufo-test-bin" ]]; then
    "$S/gufo-test-bin" 15 & pid=$!
    sleep 0.2
    llm_assert_gpu_exclusive gufo-test-bin >/dev/null 2>&1 && bad "running engine not detected" || ok "running engine detected by process name"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
fi
llm_assert_gpu_exclusive gufo-test-bin >/dev/null 2>&1 && ok "absent engine does not block" || bad "absent engine blocks"
eq "free port has no owner" "$(llm_pids_on_port 1 2>/dev/null | wc -l)" "0"

python3 -c "import socket,time; s=socket.socket(); s.bind(('127.0.0.1',18211)); s.listen(1); time.sleep(6)" & lpid=$!
sleep 0.3
llm_pids_on_port 18211 | grep -q . && ok "listener detected on its port" || bad "listener not detected"
kill "$lpid" 2>/dev/null; wait "$lpid" 2>/dev/null

# A restart must replace the server on the port it is about to use. Before
# this, the exclusivity check ran first and refused every restart: the old
# process kept serving with the old plan, and the log kept reporting it, so a
# changed --sessions looked ignored.

# A restart must not destroy the previous run's log. `tee` truncates it, so a
# fault that a restart makes go away took its own evidence with it.
printf 'run one\n' > "$S/rot.log"
llm_rotate_log "$S/rot.log" 3
printf 'run two\n' > "$S/rot.log"
llm_rotate_log "$S/rot.log" 3
printf 'run three\n' > "$S/rot.log"
llm_rotate_log "$S/rot.log" 3
eq "rotation keeps the previous run" "$(cat "$S/rot.log.1")" "run three"
eq "rotation keeps the run before that" "$(cat "$S/rot.log.2")" "run two"
eq "rotation keeps the run before that" "$(cat "$S/rot.log.3")" "run one"
printf 'run four\n' > "$S/rot.log"
llm_rotate_log "$S/rot.log" 3
eq "rotation keeps the newest first" "$(cat "$S/rot.log.1")" "run four"
eq "rotation keeps the previous run" "$(cat "$S/rot.log.2")" "run three"
[[ ! -f "$S/rot.log.4" ]] && ok "rotation drops past the ring" || bad "rotation kept too many runs"
llm_rotate_log "$S/absent.log" 3 && ok "rotation tolerates a missing log" || bad "rotation failed on a missing log"

cp "$(command -v python3)" "$S/gufo-stale" 2>/dev/null || cp /bin/sleep "$S/gufo-stale" 2>/dev/null || true
if [[ -x "$S/gufo-stale" ]]; then
    "$S/gufo-stale" -c 'import socket,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",18213)); s.listen(1); time.sleep(120)' & spid=$!
    sleep 1
    if llm_pids_on_port 18213 | grep -q .; then
        marker="$S/stale-marker"; rm -f "$marker"
        llm_stop_on_port 18213 gufo-stale "$marker" >/dev/null 2>&1
        llm_wait_process_gone gufo-stale 5
        eq "a stale server on our port is stopped" "$(llm_pids_on_port 18213 | wc -l)" "0"
        [[ -s "$marker" ]] && ok "stopping a stale server stamps the settle marker" || bad "stale stop left no settle marker"
        llm_assert_gpu_exclusive gufo-stale >/dev/null 2>&1 && ok "the replacement start is not refused" || bad "replacement start still refused"
    else
        ok "stale-server port bind unavailable, restart path not exercised"
    fi
    kill -KILL "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
fi

# A server with GiB of state mapped needs longer than a second to release it.
# The SIGKILL that used to follow the one-second sleep made the exit 137, which
# the supervisor that owned the server read as a crash and answered by loading
# the model again beside the replacement start.
cp "$(command -v python3)" "$S/gufo-slow" 2>/dev/null || cp /bin/sleep "$S/gufo-slow" 2>/dev/null || true
if [[ -x "$S/gufo-slow" ]]; then
    "$S/gufo-slow" -c '
import signal, socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", 18214)); s.listen(1)
def done(*_):
    time.sleep(2)
    open(sys.argv[1], "w").write("graceful\n")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, done)
time.sleep(120)
' "$S/slow-exit" & spid=$!
    sleep 1
    if llm_pids_on_port 18214 | grep -q .; then
        rm -f "$S/slow-exit"
        llm_stop_on_port 18214 gufo-slow >/dev/null 2>&1
        [[ -s "$S/slow-exit" ]] \
            && ok "a stale server that takes a moment is allowed to exit" \
            || bad "stale stop SIGKILLed a server before its graceful exit"
        eq "the slow stale server did exit" "$(llm_pids_on_port 18214 | wc -l)" "0"
    else
        ok "slow stale port bind unavailable, grace path not exercised"
    fi
    kill -KILL "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
fi

# ------------------------------------------------------------------ env ----
# shellcheck source=lib/env.sh
source "$LLM_ROOT/lib/env.sh"

ensure_drirc_unified_heap >/dev/null 2>&1
grep -q radv_enable_unified_heap_on_apu "$HOME/.drirc" 2>/dev/null && ok "drirc written" || bad "drirc not written"
before=$(md5sum "$HOME/.drirc" | cut -d' ' -f1)
ensure_drirc_unified_heap >/dev/null 2>&1
eq "drirc write is idempotent" "$(md5sum "$HOME/.drirc" | cut -d' ' -f1)" "$before"

cat > "$HOME/.drirc" <<'XML'
<?xml version="1.0"?>
<driconf>
  <device driver="radeonsi">
    <application name="keepme" application_name_match="keepme">
      <option name="x" value="1"/>
    </application>
  </device>
</driconf>
XML
ensure_drirc_unified_heap >/dev/null 2>&1
grep -q keepme "$HOME/.drirc" && ok "existing driconf entries preserved" || bad "existing driconf entries lost"
grep -q radv_enable_unified_heap_on_apu "$HOME/.drirc" && ok "unified heap merged into existing file" || bad "unified heap not merged"
python3 -c "import xml.etree.ElementTree as E,sys; E.parse(sys.argv[1])" "$HOME/.drirc" 2>/dev/null \
    && ok "merged drirc is valid XML" || bad "merged drirc is not valid XML"

# -------------------------------------------------------------- profile ----
# shellcheck source=lib/profile.sh
source "$LLM_ROOT/lib/profile.sh"

profile_reset
PROFILE_ENGINE="test" PROFILE_MODEL="/x/model.gguf" PROFILE_MODEL_NAME="model"
PROFILE_CTX=4096 PROFILE_ARGS=(-m /x/model.gguf --flag "with space") PROFILE_ENV=(A=1)
json=$(profile_emit_json)
python3 -c '
import json,sys
d=json.loads(sys.stdin.read())
assert d["engine"]=="test"
assert d["context"]==4096
assert d["args"]==["-m","/x/model.gguf","--flag","with space"]
assert d["env"]==["A=1"]
' <<< "$json" 2>/dev/null && ok "profile JSON round-trips arrays and spaces" || bad "profile JSON malformed"

PROFILE_MODEL_NAME="quote\"and\\backslash"
json=$(profile_emit_json)
python3 -c 'import json,sys
d = json.loads(sys.stdin.read())
assert d["model_name"] == '"'"'quote"and\\backslash'"'"', repr(d["model_name"])' <<< "$json" 2>/dev/null \
    && ok "profile JSON escapes quotes and backslashes" || bad "profile JSON escaping broken"

PROFILE_MODEL_NAME="model"
llm_save_pin "/x/model.gguf" >/dev/null 2>&1
[[ -f "$S/profiles/model.conf" ]] && ok "pin saved" || bad "pin not saved"
unset LLM_CTX
llm_load_pin "/x/model.gguf" >/dev/null 2>&1
eq "pin restores context" "${LLM_CTX:-}" "4096"


# ---------------------------------------------------------- supervisor ----
# llm_supervise decides whether a failed server is retried. Getting this
# wrong either restarts behind the user's back or never restarts at all.

mk_stub() {
    local path="$1" body="$2"
    printf '#!/bin/bash\n%s\n' "$body" > "$path"
    chmod +x "$path"
}

# clean exit
mk_stub "$S/ok.sh" 'echo "event=listening"; exit 0'
LLM_DEVICE_SETTLE_SECONDS=0 llm_supervise "event=listening" "$S/l.ok" "$S/m.ok" "$S/ok.sh" >/dev/null 2>&1
eq "supervise: clean exit returns 0" "$?" "0"

# served, then died: never restart behind the user's back
echo 0 > "$S/c.died"
mk_stub "$S/died.sh" "n=\$(( \$(cat $S/c.died) + 1 )); echo \$n > $S/c.died; echo 'event=listening'; exit 3"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_LOAD_ATTEMPTS=3 \
    llm_supervise "event=listening" "$S/l.died" "$S/m.died" "$S/died.sh" >/dev/null 2>&1
eq "supervise: a server that served is not restarted" "$(cat "$S/c.died")" "1"

# --restart: a server that served and then died is restarted, bounded by
# LLM_RESTART_ATTEMPTS consecutive crashes. A GPU queue abort poisons the
# context, so a fresh process is the only recovery.
echo 0 > "$S/c.restart"
mk_stub "$S/restart.sh" "n=\$(( \$(cat $S/c.restart) + 1 )); echo \$n > $S/c.restart; echo 'event=listening'; exit 134"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_RESTART=on LLM_RESTART_ATTEMPTS=2 \
    llm_supervise "event=listening" "$S/l.restart" "$S/m.restart" "$S/restart.sh" >/dev/null 2>&1
eq "supervise: --restart restarts a served crash" "$(cat "$S/c.restart")" "3"
[[ -s "$S/l.restart.1" ]]
if [[ -s "$S/l.restart.1" ]]; then
    ok "supervise: --restart keeps the crashed run's log"
else
    bad "supervise: --restart lost the crashed run's log"
fi

# A user stop is not a crash: SIGTERM (143) must not restart even when on.
echo 0 > "$S/c.stop"
mk_stub "$S/stop.sh" "n=\$(( \$(cat $S/c.stop) + 1 )); echo \$n > $S/c.stop; echo 'event=listening'; exit 143"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_RESTART=on LLM_RESTART_ATTEMPTS=3 \
    llm_supervise "event=listening" "$S/l.stop" "$S/m.stop" "$S/stop.sh" >/dev/null 2>&1
eq "supervise: --restart does not restart a user stop" "$(cat "$S/c.stop")" "1"

# What never reached readiness is still a load failure, not a crash: a
# named plan failure is not retried even with --restart on.
echo 0 > "$S/c.refusedr"
mk_stub "$S/refusedr.sh" "n=\$(( \$(cat $S/c.refusedr) + 1 )); echo \$n > $S/c.refusedr; echo \"Error loading model: no session fits at this context\"; exit 1"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_RESTART=on LLM_LOAD_ATTEMPTS=3 \
    llm_supervise "event=listening" "$S/l.refusedr" "$S/m.refusedr" "$S/refusedr.sh" >/dev/null 2>&1
eq "supervise: --restart still refuses a named load failure" "$(cat "$S/c.refusedr")" "1"

# never ready, allocation failure: retried up to LLM_LOAD_ATTEMPTS, because a
# device a previous instance fragmented can clear once it settles
echo 0 > "$S/c.never"
mk_stub "$S/never.sh" "n=\$(( \$(cat $S/c.never) + 1 )); echo \$n > $S/c.never; echo 'Failed to allocate device buffer'; exit 4"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_LOAD_ATTEMPTS=3 \
    llm_supervise "event=listening" "$S/l.never" "$S/m.never" "$S/never.sh" >/dev/null 2>&1
eq "supervise: an allocation failure is retried" "$(cat "$S/c.never")" "3"

# never ready, a named plan failure: not retried. The same argv against the
# same device fails the same way, and each attempt costs a device settle.
echo 0 > "$S/c.refused"
mk_stub "$S/refused.sh" "n=\$(( \$(cat $S/c.refused) + 1 )); echo \$n > $S/c.refused; echo \"Error loading model: no session fits at this context\"; exit 1"
LLM_DEVICE_SETTLE_SECONDS=0 LLM_LOAD_ATTEMPTS=3 \
    llm_supervise "event=listening" "$S/l.refused" "$S/m.refused" "$S/refused.sh" >/dev/null 2>&1
eq "supervise: a named load failure is not retried" "$(cat "$S/c.refused")" "1"

# The exit marker drives the device-settle wait on the next start. It is
# written by an EXIT trap, so it appears when the process exits, not when the
# function returns: check it in a subshell that exits immediately.
( LLM_DEVICE_SETTLE_SECONDS=0 llm_supervise "event=listening" "$S/l.mk" "$S/m.mk" "$S/ok.sh" >/dev/null 2>&1 ) 2>/dev/null
[[ -s "$S/m.mk" ]]
if [[ -s "$S/m.mk" ]]; then
    ok "supervise: exit marker written on exit"
else
    bad "supervise: exit marker not written"
fi

# errexit must be restored exactly as the caller had it
res=$(bash -c "set -e; source '$LLM_ROOT/lib/process.sh'; LLM_DEVICE_SETTLE_SECONDS=0 llm_supervise '' '$S/l.e' '$S/m.e' '$S/ok.sh' >/dev/null 2>&1; case \$- in *e*) echo restored;; *) echo lost;; esac" 2>/dev/null)
eq "supervise: restores errexit when the caller had it" "$res" "restored"
res=$(bash -c "set +e; source '$LLM_ROOT/lib/process.sh'; LLM_DEVICE_SETTLE_SECONDS=0 llm_supervise '' '$S/l.e2' '$S/m.e2' '$S/ok.sh' >/dev/null 2>&1; case \$- in *e*) echo added;; *) echo absent;; esac" 2>/dev/null)
eq "supervise: does not add errexit to a caller without it" "$res" "absent"

# ------------------------------------------------- self-contained loading --
# Every library and adapter must load and work on its own. A file that only
# functions when the caller happened to source something else is a latent
# break for the next consumer.
for f in lib/log.sh lib/common.sh lib/gpu.sh lib/env.sh lib/models.sh \
         lib/gguf.sh lib/process.sh lib/profile.sh lib/validate.sh \
         lib/download.sh lib/rust.sh lib/npu.sh lib/engines/llama.sh \
         lib/engines/gufo.sh solver/llama.sh solver/gufo.sh; do
    if bash -c "set -u; source '$LLM_ROOT/$f'" >/dev/null 2>&1; then
        pass=$((pass+1))
    else
        bad "$f does not load standalone"
    fi
done
ok "every library and adapter loads standalone"

# Adapter smoke: the environment mapping must work without the dispatcher.
smoke=$(bash -c "
    set -u
    source '$LLM_ROOT/lib/engines/gufo.sh'
    SOLVER_GUFO_FAMILY=laguna
    PROFILE_KV_CACHE=q8_0
    PROFILE_SPARSE_ATTN=on
    PROFILE_ENV=()
    LLM_SKIP_UNIFIED_HEAP=1 LLM_SKIP_GPU_PERF=1
    engine_env_gufo >/dev/null 2>&1
    printf '%s %s' "\${LAGUNA_KV_CACHE_TYPE:-none}" "\${LAGUNA_SPARSE_ATTN:-none}"
" 2>/dev/null)
eq "gufo adapter maps kv and sparse on its own" "$smoke" "q8_0 1"

smoke=$(bash -c "
    set -u
    source '$LLM_ROOT/lib/engines/gufo.sh'
    SOLVER_GUFO_FAMILY=inkling2
    PROFILE_KV_CACHE=q8_0
    PROFILE_ENV=()
    LLM_SKIP_UNIFIED_HEAP=1 LLM_SKIP_GPU_PERF=1
    engine_env_gufo >/dev/null 2>&1
    printf '%s' \"\${INKLING_KV_CACHE_TYPE:-none}\"
" 2>/dev/null)
eq "gufo adapter maps the inkling kv switch on its own" "$smoke" "q8_0"

smoke=$(bash -c "
    set -u
    source '$LLM_ROOT/lib/engines/llama.sh'
    printf '%s' \"\$(llama_resolve_backend 2>/dev/null || echo none)\"
" 2>/dev/null)
[[ -n "$smoke" ]] && ok "llama adapter resolves a backend on its own" || bad "llama adapter needs the dispatcher"

# ------------------------------------------------------------------ npu ----
# shellcheck source=lib/npu.sh
source "$LLM_ROOT/lib/npu.sh"

C="$S/CMakeCache.txt"
cat > "$C" <<'CACHE'
GUFO_ENABLE_NPU:STRING=ON
GUFO_IRON_PYTHON:FILEPATH=/tmp/iron/bin/python
CACHE
# A cache written by an earlier configure is only reusable when it already
# holds the NPU arguments, which is what makes an XRT install take effect
# without --clean.
npu_cache_matches "$C" -DGUFO_ENABLE_NPU=ON -DGUFO_IRON_PYTHON=/tmp/iron/bin/python \
    && ok "npu cache matches its configure arguments" || bad "npu cache should match"
npu_cache_matches "$C" -DGUFO_ENABLE_NPU=OFF \
    && bad "npu cache should not match another mode" || ok "npu cache detects a mode change"
npu_cache_matches "$C" -DGUFO_IRON_PYTHON=/other/python \
    && bad "npu cache should not match another IRON" || ok "npu cache detects an IRON change"

npu_missing=$(LLM_XRT_PREFIX="$S/xrt" bash -c "
    source '$LLM_ROOT/lib/npu.sh'
    npu_xrt_ready && echo ready || echo missing
" 2>/dev/null)
eq "npu reports a prefix without XRT" "$npu_missing" "missing"

# The design a modality opens is read from the build manifest. A build past a
# provider change without the NPU lists none of them and must say so.
M="$S/npu-artifacts.txt"
printf 'bfpgemm/a.xclbin\nq8gemm/a.xclbin\n' > "$M"
eq "npu names the designs an embedding needs" \
    "$(npu_modality_missing "$M" embedding | tr '\n' ' ')" ""
eq "npu names the designs an asr run is missing" \
    "$(npu_modality_missing "$M" asr | sort | tr '\n' ' ')" "qwen3dec qwen3pre "
eq "npu names the designs a tts run is missing" \
    "$(npu_modality_missing "$M" tts | tr '\n' ' ')" "qwen3dec "
eq "npu has no design list for a text model" \
    "$(npu_modality_designs llm || echo none)" "none"

echo ""
printf 'Summary passed=%d failed=%d\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
