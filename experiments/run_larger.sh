#!/usr/bin/env bash
# Larger models: Qwen2.5-Instruct with 3, 7 and 14 billion parameters, on one CUDA GPU with 16 GB of memory
# (for example the free T4 on Google Colab; see notebooks/larger_models_colab.ipynb).  About two hours.
#
# The 7B and 14B models do not fit on 16 GB in half precision, so they are loaded with 4-bit weights
# (bitsandbytes NF4).  Sender and receiver share those weights; the cache is still handed over in half precision.
# The 3B model is run both ways, to show what 4-bit weights change by themselves.
#
# Optional: set HC_NOTIFY to an https address that accepts PUT (for example an unlisted ntfy.sh topic) and every
# finished result file is also copied there, so an unattended run can be collected from another machine.
set -uo pipefail
cd "$(dirname "$0")/.."
R=results
Q=Qwen/Qwen2.5

say()  { echo "=== $(date -u +%H:%M:%S) $*"; }
note() {  # copy a finished file to HC_NOTIFY, if set
  [ -n "${HC_NOTIFY:-}" ] && [ -s "$1" ] || return 0
  gzip -9 -c "$1" > "$1.gz"
  curl -sS -m 180 -T "$1.gz" -H "Filename: $(basename "$1").gz" "$HC_NOTIFY" > /dev/null || echo "(copy of $1 not sent)"
  rm -f "$1.gz"
}
core() {     # core <model> <out> [4bit]
  say "core conditions: $1 ${3:-half precision}"
  python experiments/validate_engine.py "$1" float16 ${3:-} 2>&1 | grep -v Warning | tee "$R/${2%.jsonl}_engine_check.txt"
  python experiments/run_audit.py --sender "$1" ${3:+--quant $3} --conds core --n 30 --out "$R/$2" && note "$R/$2"
  note "$R/${2%.jsonl}_engine_check.txt"
}
scaling() {  # scaling <model> <out> <sizes> [4bit]
  say "longer notes: $1 ${4:-half precision}, records $3"
  python experiments/run_scaling.py --model "$1" ${4:+--quant $4} --sizes "$3" --n 12 --out "$R/$2" && note "$R/$2"
}
drop() { rm -rf "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-$1"; }   # free disk space for the next model

core    $Q-3B-Instruct  qwen3b_core.jsonl
core    $Q-7B-Instruct  qwen7b_core.jsonl 4bit
scaling $Q-7B-Instruct  scaling_7b.jsonl 12,48,96,192,384 4bit
drop 7B-Instruct
core    $Q-14B-Instruct qwen14b_core.jsonl 4bit
scaling $Q-14B-Instruct scaling_14b.jsonl 12,48,96,192,384 4bit
drop 14B-Instruct
core    $Q-3B-Instruct  qwen3b_w4_core.jsonl 4bit
scaling $Q-3B-Instruct  scaling_3b.jsonl 12,48,96,192,384

say "all runs finished"
[ -n "${HC_NOTIFY:-}" ] && curl -sS -m 60 -d "ALL DONE" "$HC_NOTIFY" > /dev/null
exit 0
