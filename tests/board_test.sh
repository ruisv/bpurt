#!/usr/bin/env bash
# Board test for bpurt (include/bpurt/runtime.h), run on the board after building bpurt_compare.
#
# For each model: every output of every listed graph compared byte for byte with libdnn
# (plus, for two graphs, one reading the other's outputs, and for one graph, its outputs fed
# back as inputs); then each engine timed in its own process, alternating; a soak of ours
# over every listed graph; and a run that exits with everything still loaded, leaving the
# release to the module's exit handler. Timing runs and memory probes take a lock, so that
# nothing else using the same lock runs on the BPU meanwhile.
#
#   tests/board_test.sh "model.hbm:graph[,graph2]" ...
#
# Environment:
#   BPURT_BUILD     build directory holding bpurt_compare   (default: build)
#   BPURT_PLUGIN    a CPU-kernel plugin for libdnn (e.g. BLLM's libbllm_cpu_ops.so), needed to match graphs with
#                     MatMul nodes exactly: its MatMul is the same kernel as ours
#   BPURT_CORE      the BPU core graphs compiled for one core run on (boards with several; default 0)
#   BPURT_LOCK      lock file timing and probes take     (default: /tmp/bpu-timing.lock)
#   BPURT_TMP       where reference outputs go           (default: $TMPDIR or /tmp)
#   BPURT_SEPARATE  1: libdnn in a child process, 0: both runtimes in one process
#                     (default: 1 for files over 1 GiB, so a large model is never held twice)
#   BPURT_PINGPONG  steps for the feed-back test          (default: 3; 0 skips)
#   BPURT_TIME      timed runs per engine and round       (default: 30; 0 skips)
#   BPURT_SOAK      soak runs per graph                   (default: 200; 0 skips)
#   BPURT_FAIL      1: also provoke load and run failures (bpurt_compare --fail, through the
#                     module's test hooks; writes half the model to BPURT_TMP)
#   BPURT_STRIDES   for graphs with image inputs: layouts, space-separated bpurt_compare --strides
#                     specs (e.g. "640 672 768,704 4096"). The comparison runs once per layout
#                     (the last once more with both planes in one buffer) and every layout must
#                     give the same outputs; the soak changes layout before every run (both
#                     planes in one buffer); and bpurt_compare --bad-strides checks that broken
#                     strides are refused
set -uo pipefail

BUILD="${BPURT_BUILD:-build}"
LOCK="${BPURT_LOCK:-/tmp/bpu-timing.lock}"
TMP="${BPURT_TMP:-${TMPDIR:-/tmp}}"
PING="${BPURT_PINGPONG:-3}"
TIME="${BPURT_TIME:-30}"
SOAK="${BPURT_SOAK:-200}"
RT="$BUILD/bpurt_compare"
[ -x "$RT" ] || { echo "no $RT: build the bpurt_compare target first" >&2; exit 2; }
[ $# -gt 0 ] || { echo "usage: $0 model.hbm:graph[,graph2] ..." >&2; exit 2; }

base=(--tmp "$TMP")
[ -n "${BPURT_PLUGIN:-}" ] && base+=(--plugin "$BPURT_PLUGIN")
[ -n "${BPURT_CORE:-}" ] && base+=(--core "$BPURT_CORE")

# The vendor runtime logs its version banner on every start; keep it out of the report.
quiet() { grep -v -e 'log level' -e 'UCP version' -e 'BPU_MONITOR' -e 'HBRT)' || true; }

fail=0
for spec in "$@"; do
  model="${spec%%:*}"
  graphs="${spec#*:}"
  echo "=== $model ($graphs)"
  common=("${base[@]}")
  separate="${BPURT_SEPARATE:-}"
  [ -z "$separate" ] && { [ "$(stat -c %s "$model")" -gt 1073741824 ] && separate=1 || separate=0; }
  [ "$separate" = "1" ] && common+=(--separate)
  # Loading with too little BPU memory left ends in the kernel's allocation failure path,
  # which is not safe: check first that the copies this model needs fit, plus 1 GiB. The
  # check reads what processes hold rather than allocating (see include/bpurt/status.h).
  copies=2
  [ "$separate" = "1" ] && copies=1
  if ! flock "$LOCK" "$RT" "$model" - --fits "$copies" 2>&1 | quiet; then
    echo "=== SKIPPED $model: not enough free BPU memory"
    fail=1
    continue
  fi
  layouts=()
  read -r -a layouts <<< "${BPURT_STRIDES:-}"
  soakx=()
  if [ "${#layouts[@]}" = "0" ]; then
    "$RT" "$model" "$graphs" --check "${common[@]}" 2>&1 | quiet
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  else
    digests=""
    for l in "${layouts[@]}" "${layouts[-1]} --one-buffer"; do
      read -r -a lx <<< "$l"
      out=$("$RT" "$model" "$graphs" --check --strides "${lx[@]}" "${common[@]}" 2>&1)
      rc=$?
      echo "$out" | quiet | grep -e '^\[own\] input' -e 'bit-identical' -e '^\[result\]' -e DIFFERS -e 'bpurt_compare:'
      [ "$rc" = "0" ] || fail=1
      digests+="$(echo "$out" | sed -n 's/^\[own\].*digest \([0-9a-f]*\)$/\1/p' | paste -sd, -)"$'\n'
    done
    for l in "${layouts[@]}"; do soakx+=(--strides "$l"); done
    soakx+=(--one-buffer)   # as a decoder hands out frames: the chroma plane moves with the pitch
    if [ "$(echo -n "$digests" | sort -u | wc -l)" = "1" ]; then
      echo "=== the same outputs for all $(( ${#layouts[@]} + 1 )) layouts"
    else
      echo "=== OUTPUTS DEPEND ON THE LAYOUT"
      fail=1
    fi
    flock "$LOCK" "$RT" "$model" "${graphs%%,*}" --bad-strides "${common[@]}" 2>&1 | quiet | grep -e '^\[strides\]' | grep -v -e ' ok$' -e ' -> '
    [ "${PIPESTATUS[0]}" = "0" ] && echo "=== broken strides refused" || fail=1
  fi
  IFS=, read -r -a list <<< "$graphs"
  if [ "${#list[@]}" = "2" ]; then
    "$RT" "$model" "$graphs" --chain "${common[@]}" 2>&1 | quiet
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  if [ "$PING" != "0" ]; then
    "$RT" "$model" "${list[0]}" --pingpong "$PING" "${common[@]}" 2>&1 | quiet
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  if [ "$TIME" != "0" ]; then
    for g in "${list[@]}"; do
      # libdnn driven the way an LLM decoder drives it (a task released while the next one runs), then ours, twice
      for engine in dnn own own dnn; do
        extra=()
        [ "$engine" = "dnn" ] && extra=(--hold)
        flock "$LOCK" "$RT" "$model" "$g" --time "$TIME" --engine "$engine" "${extra[@]}" "${common[@]}" 2>&1 \
          | quiet | grep '^\[time\]'
      done
    done
  fi
  if [ "$SOAK" != "0" ]; then
    flock "$LOCK" "$RT" "$model" "$graphs" --soak "$SOAK" "${soakx[@]}" "${common[@]}" 2>&1 | quiet | grep '^\[soak\]'
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
  "$RT" "$model" "$graphs" --leak "${common[@]}" 2>&1 | quiet | grep '^\[leak\]'
  [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  if [ "${BPURT_FAIL:-0}" = "1" ]; then
    flock "$LOCK" "$RT" "$model" "${list[0]}" --fail "${common[@]}" 2>&1 | quiet | grep '^\[fail\]'
    [ "${PIPESTATUS[0]}" = "0" ] || fail=1
  fi
done
[ "$fail" = "0" ] && echo "=== all bit-identical, all checks passed" || echo "=== DIFFERENCES or errors above"
exit "$fail"
