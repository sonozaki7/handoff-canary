#!/usr/bin/env bash
# Every run behind the report.  About three hours on an Apple M2 with 24 GB; each audit run resumes if stopped.
# Models are fetched from the Hugging Face Hub on first use (or set HANDOFF_CANARY_MODELS to a folder of
# already-downloaded models laid out as <folder>/<org>/<name>).
set -euo pipefail
cd "$(dirname "$0")/.."
M=Qwen/Qwen2.5-1.5B-Instruct
R=results

# main run: 27 cache conditions.  Planned for 120 messages, stopped after 100 to save time.
# (--n still matters after --stop-after: the "wrong session" partner of message i is message (i + 1) mod n.)
python experiments/run_audit.py --sender $M --n 120 --stop-after 100 --out $R/qwen15_full.jsonl

# other receivers for the same sender (clean, receiver reads the text itself, wrong session, no cache, 4-bit)
# the first was planned for 80 messages and stopped after 60
python experiments/run_audit.py --sender $M --receiver Qwen/Qwen2.5-Coder-1.5B-Instruct --conds variant --n 80 --stop-after 60 --out $R/qwen15_to_coder.jsonl
python experiments/run_audit.py --sender $M --wbits 4 --conds variant --n 30 --out $R/qwen15_to_w4.jsonl
# the base model cannot do the task even when it reads the text itself, so this run was stopped after 12 messages
python experiments/run_audit.py --sender $M --receiver Qwen/Qwen2.5-1.5B --conds variant --n 30 --stop-after 12 --out $R/qwen15_to_base.jsonl

# other models, and notes written as prose (12 conditions each)
python experiments/run_audit.py --sender Qwen/Qwen3-1.7B --conds core --n 30 --out $R/qwen3_core.jsonl
python experiments/run_audit.py --sender HuggingFaceTB/SmolLM2-1.7B-Instruct --conds core --n 30 --out $R/smol17_core.jsonl
python experiments/run_audit.py --sender Qwen/Qwen2.5-0.5B-Instruct --conds core --n 30 --out $R/qwen05_core.jsonl
python experiments/run_audit.py --sender $M --style prose --conds core --n 30 --out $R/qwen15_prose_core.jsonl

# longer notes: does the check still work, and what does it cost next to re-reading?  (run it on a quiet machine)
python experiments/run_scaling.py --n 12 --out $R/scaling.jsonl

python experiments/analyze.py
