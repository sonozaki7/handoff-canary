#!/usr/bin/env bash
# Larger models: Qwen2.5-Instruct with 3, 7 and 14 billion parameters, on one CUDA GPU with 16 GB of memory
# (for example the free T4 on Google Colab; see notebooks/larger_models_colab.ipynb).  Two to three hours.
#
# The 7B and 14B models do not fit on 16 GB in half precision, so they are loaded with 4-bit weights
# (bitsandbytes NF4).  Sender and receiver share those weights; the cache is still handed over in half precision.
# The 3B model is run both ways, to show what 4-bit weights change by themselves.
#
# Order: the short runs first (the core failure conditions on every model), then the long ones (longer notes).
# Answers are scored twice in every row: exact match, and ignoring capital letters ("Amber" for "amber"),
# because the larger models write one-word answers with a capital letter.
#
# Optional: set HC_NOTIFY to an https address that accepts PUT (for example an unlisted ntfy.sh topic) and every
# finished result file is also copied there, so an unattended run can be collected from another machine.
set -uo pipefail
cd "$(dirname "$0")/.."
R=results
Q=Qwen/Qwen2.5

say()  { echo "=== $(date -u +%H:%M:%S) $*"; }
tell() { [ -n "${HC_NOTIFY:-}" ] && curl -sS -m 60 -d "$1" "$HC_NOTIFY" > /dev/null; return 0; }
note() {  # copy a finished file to HC_NOTIFY, if set
  [ -n "${HC_NOTIFY:-}" ] && [ -s "$1" ] || return 0
  gzip -9 -c "$1" > "$1.gz"
  curl -sS -m 180 -T "$1.gz" -H "Filename: $(basename "$1").gz" "$HC_NOTIFY" > /dev/null || echo "(copy of $1 not sent)"
  rm -f "$1.gz"
}
stale() {    # a result file from before answers were also scored ignoring capital letters: run it again
  [ -s "$R/$1" ] && ! head -1 "$R/$1" | grep -q '"fold_case": true' && { echo "(removing $R/$1, written by an older version)"; rm -f "$R/$1"; }
  return 0
}
core() {     # core <model> <out> [4bit]
  stale "$2"
  say "core conditions: $1 ${3:-half precision}"
  python experiments/validate_engine.py "$1" float16 ${3:-} 2>&1 | grep -v Warning | tee "$R/${2%.jsonl}_engine_check.txt"
  python experiments/run_audit.py --sender "$1" ${3:+--quant $3} --conds core --n 30 --out "$R/$2" && note "$R/$2"
  note "$R/${2%.jsonl}_engine_check.txt"
}
scaling() {  # scaling <model> <out> <sizes> [4bit] [append]
  say "longer notes: $1 ${4:-half precision}, records $3"
  python experiments/run_scaling.py --model "$1" ${4:+--quant $4} --sizes "$3" --n 12 --out "$R/$2" ${5:+--append} && note "$R/$2"
}
drop() { rm -rf "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-$1"; }   # free disk space
room() {     # room <GB needed>: make room by dropping the models that can be fetched again
  free=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
  say "free disk: ${free} GB (need $1)"
  [ "$free" -ge "$1" ] || { drop 7B-Instruct; drop 3B-Instruct; }
}

for f in qwen3b_core.jsonl qwen3b_w4_core.jsonl qwen7b_core.jsonl qwen14b_core.jsonl; do stale "$f"; done

# 1. the core failure conditions, 30 messages per model
core    $Q-7B-Instruct  qwen7b_core.jsonl 4bit
room 40
core    $Q-14B-Instruct qwen14b_core.jsonl 4bit
core    $Q-3B-Instruct  qwen3b_core.jsonl
core    $Q-3B-Instruct  qwen3b_w4_core.jsonl 4bit
tell "CORE DONE"

# 2. longer notes, 12 messages per length
scaling $Q-14B-Instruct scaling_14b.jsonl 12,48,96,192 4bit
scaling $Q-7B-Instruct  scaling_7b.jsonl  12,48,96,192 4bit
scaling $Q-3B-Instruct  scaling_3b.jsonl  12,48,96,192
tell "SCALING DONE"

# 3. the longest notes the list of invented names allows (256 records; a size that runs out of memory is skipped)
scaling $Q-14B-Instruct scaling_14b.jsonl 256 4bit append
scaling $Q-7B-Instruct  scaling_7b.jsonl  256 4bit append
scaling $Q-3B-Instruct  scaling_3b.jsonl  256 "" append

say "all runs finished"
tell "ALL DONE"
exit 0
