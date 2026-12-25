<!-- made by experiments/analyze.py; do not edit by hand -->

### Table 1. Every condition, main run (100 messages; percentages, with 95% intervals in brackets where given; the last two columns are for the 60 test messages)

| what happens to the cache | real questions right | question probes passed | fill-in probes passed | similarity | confidence | handoffs trusted | right, with check + fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean relay | 96 (95-98) | 97 (96-98) | 100 | 1.0000 | 0.95 | 100 | 96 |
| cache of another session | 10 (8-12) | 8 (6-10) | 12 | n/a | 0.79 | 0 | 96 |
| no cache arrives | 0 (0-0) | 0 (0-0) | 0 | n/a | 0.15 | 0 | 96 |
| 4-bit, per-channel keys (KIVI-style) | 96 (94-97) | 96 (95-97) | 100 | 0.9949 | 0.95 | 98 | 96 |
| 3-bit, per-channel keys (KIVI-style) | 92 (90-94) | 95 (94-96) | 99 | 0.9776 | 0.95 | 97 | 92 |
| 2-bit, per-channel keys (KIVI-style) | 31 (27-35) | 39 (36-43) | 59 | 0.8995 | 0.75 | 0 | 96 |
| 6-bit, one scale per token | 86 (84-89) | 82 (80-84) | 98 | 0.9990 | 0.91 | 45 | 94 |
| 4-bit, one scale per token | 14 (10-20) | 4 (2-7) | 76 | 0.9821 | 0.60 | 0 | 96 |
| 6-bit, one scale per head | 88 (85-90) | 92 (90-94) | 100 | 0.9978 | 0.93 | 82 | 91 |
| 4-bit, one scale per head | 0 (0-0) | 0 (0-0) | 91 | 0.9618 | 0.45 | 0 | 96 |
| noise, 0.01 x std | 96 (95-98) | 97 (96-98) | 100 | 0.9999 | 0.95 | 100 | 96 |
| noise, 0.02 x std | 86 (81-89) | 84 (81-88) | 100 | 0.9998 | 0.93 | 68 | 96 |
| noise, 0.03 x std | 11 (8-14) | 9 (6-12) | 68 | 0.9995 | 0.59 | 0 | 96 |
| top 1 layer missing | 77 (74-79) | 73 (71-74) | 100 | n/a | 0.89 | 5 | 96 |
| top 3 layers missing | 77 (74-80) | 73 (72-75) | 43 | n/a | 0.87 | 5 | 96 |
| top 7 layers missing | 2 (1-3) | 2 (1-3) | 1 | n/a | 0.72 | 0 | 96 |
| bottom 1 layer missing | 96 (95-98) | 97 (96-98) | 100 | n/a | 0.95 | 100 | 96 |
| bottom 3 layers missing | 96 (95-98) | 97 (96-98) | 100 | n/a | 0.96 | 100 | 96 |
| bottom 7 layers missing | 53 (50-57) | 57 (54-60) | 64 | n/a | 0.85 | 7 | 95 |
| last 10% of tokens lost | 90 (88-92) | 65 (64-66) | 73 | n/a | 0.94 | 0 | 96 |
| last 30% of tokens lost | 68 (66-72) | 65 (63-66) | 73 | n/a | 0.82 | 0 | 96 |
| last 50% of tokens lost | 46 (44-50) | 30 (29-32) | 43 | n/a | 0.72 | 0 | 96 |
| first token lost | 0 (0-0) | 0 (0-0) | 76 | n/a | 0.52 | 0 | 96 |
| first 10% of tokens lost | 0 (0-0) | 0 (0-0) | 70 | n/a | 0.44 | 0 | 96 |
| 2% of tokens lost at random | 89 (86-92) | 90 (86-93) | 95 | n/a | 0.94 | 80 | 92 |
| 10% of tokens lost at random | 66 (60-72) | 65 (60-71) | 74 | n/a | 0.89 | 23 | 90 |
| 30% of tokens lost at random | 30 (25-34) | 29 (24-34) | 46 | n/a | 0.80 | 0 | 96 |

### Table 2. The checks compared (test split: 60 messages x 26 failure conditions)

| check | clean handoffs trusted | failed handoffs trusted | wrong answers trusted (of all answers) | wrong answers caught | right, with text fallback | ranking quality (AUROC) | same, clean vs wrong session |
|---|---:|---:|---:|---:|---:|---:|---:|
| no check (trust every handoff) | 100 | 100 | 46.3 (45.2-47.4) | 0 | 53.7 (52.4-54.9) | n/a | n/a |
| numeric similarity to the original, at least 0.5 | 100 | 38 | 15.5 (14.9-16.2) | 66 | 82.2 (80.6-83.8) | n/a | n/a |
| receiver's confidence, answer by answer | 100 | 82 | 29.3 (28.2-30.5) | 37 | 69.9 (68.3-71.3) | 0.87 (0.86-0.88) | 0.66 (0.64-0.69) |
| receiver's confidence, averaged over the handoff | 98 | 52 | 8.3 (7.3-9.3) | 82 | 89.9 (87.9-91.5) | 0.90 (0.88-0.91) | 0.91 (0.88-0.94) |
| canaries, fill-in probes | 100 | 42 | 8.1 (7.1-9.3) | 82 | 89.9 (87.8-91.6) | 0.78 (0.77-0.79) | 0.93 (0.91-0.95) |
| canaries, question probes (this work) | 100 | 31 | 2.1 (1.6-2.7) | 95 | 95.4 (93.4-97.1) | 0.92 (0.91-0.93) | 0.93 (0.91-0.95) |

### Table 3a. Another receiver reads the cache of Qwen2.5-1.5B-Instruct

Each run sets its own pass mark on the first third of its messages (healthy handoffs only). The columns about trust and fallback are for the remaining two thirds; accuracy and probe columns are for all messages.

| receiver | messages | pass mark (of 9) | reads the text itself: real questions right | from the sender's cache: real questions right | from the sender's cache: question probes passed | handoffs trusted | right, with check + fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) | 60 | 9 | 98 (97-99) | 11 (8-14) | 15 (13-18) | 0 | 99 |
| the sender with 4-bit weights | 30 | 8 | 90 (86-93) | 92 (88-95) | 89 (86-92) | 80 | 92 |

### Table 3b. Other models and another style of notes, same model on both sides

Each run sets its own pass mark on the first third of its messages (healthy handoffs only). The columns about trust and fallback are for the remaining two thirds; accuracy and probe columns are for all messages.

| run | messages | pass mark (of 9) | clean: real questions right | clean: question probes passed | clean handoffs trusted | failures: wrong and trusted, no check | failures: wrong and trusted, with check | failures: right, with check + fallback | mean gap, probes vs real (points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (main run, same conditions) | 100 | 8 | 96 (95-98) | 97 (96-98) | 100 | 59.8 | 1.4 | 95.6 | 1.9 |
| Qwen3-1.7B | 30 | 8 | 87 (82-92) | 98 (96-99) | 100 | 56.3 | 6.1 | 84.2 | 6.1 |
| SmolLM2-1.7B-Instruct | 30 | 4 | 57 (51-63) | 70 (64-76) | 100 | 67.8 | 26.2 | 52.7 | 7.7 |
| Qwen2.5-0.5B-Instruct | 30 | 4 | 65 (59-71) | 67 (64-71) | 100 | 76.4 | 19.9 | 58.9 | 4.0 |
| Qwen2.5-1.5B-Instruct, prose notes | 30 | 5 | 82 (77-87) | 77 (74-80) | 100 | 67.2 | 11.8 | 75.7 | 3.3 |

### Table 3c. The shorter runs, condition by condition

Each run sets its own pass mark on the first third of its messages (healthy handoffs only). The columns about trust and fallback are for the remaining two thirds; accuracy and probe columns are for all messages.

| run | messages | condition | real questions right | question probes passed | handoffs trusted | right, with check + fallback |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | clean relay | 57 (51-63) | 70 (64-76) | 100 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | cache of another session | 12 (7-17) | 10 (7-14) | 0 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 4-bit, per-channel keys (KIVI-style) | 56 (49-61) | 70 (66-75) | 100 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 2-bit, per-channel keys (KIVI-style) | 5 (2-9) | 5 (3-8) | 0 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 4-bit, one scale per head | 29 (23-36) | 31 (27-36) | 10 | 52 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | noise, 0.02 x std | 55 (49-61) | 70 (65-75) | 100 | 54 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | noise, 0.03 x std | 56 (51-62) | 69 (64-74) | 100 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | top 1 layer missing | 56 (51-63) | 68 (63-73) | 100 | 56 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | last 30% of tokens lost | 44 (39-49) | 56 (52-60) | 90 | 42 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | first token lost | 0 (0-0) | 0 (0-0) | 0 | 55 |
| SmolLM2-1.7B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 10% of tokens lost at random | 42 (34-50) | 51 (44-59) | 90 | 46 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | clean relay | 87 (82-92) | 98 (96-99) | 100 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | cache of another session | 9 (5-13) | 8 (5-11) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | 4-bit, per-channel keys (KIVI-style) | 88 (83-93) | 95 (92-98) | 90 | 88 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | 2-bit, per-channel keys (KIVI-style) | 1 (0-2) | 1 (0-3) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | 4-bit, one scale per head | 16 (11-21) | 21 (17-25) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | noise, 0.02 x std | 86 (80-92) | 97 (95-99) | 100 | 84 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | noise, 0.03 x std | 84 (78-91) | 97 (94-99) | 90 | 82 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | top 1 layer missing | 86 (80-91) | 97 (95-99) | 95 | 83 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | last 30% of tokens lost | 59 (53-64) | 62 (60-64) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | first token lost | 0 (0-0) | 0 (0-0) | 0 | 85 |
| Qwen3-1.7B, same model both sides (pass mark 8 of 9) | 30 | 10% of tokens lost at random | 59 (51-67) | 70 (62-78) | 30 | 79 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | clean relay | 65 (59-71) | 67 (64-71) | 100 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | cache of another session | 11 (7-16) | 9 (6-12) | 0 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 4-bit, per-channel keys (KIVI-style) | 53 (45-61) | 59 (54-63) | 95 | 54 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 2-bit, per-channel keys (KIVI-style) | 1 (0-3) | 2 (0-3) | 0 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 4-bit, one scale per head | 4 (2-8) | 3 (1-6) | 0 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | noise, 0.02 x std | 32 (24-39) | 43 (34-50) | 45 | 53 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | noise, 0.03 x std | 19 (12-26) | 28 (20-36) | 20 | 61 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | top 1 layer missing | 57 (49-63) | 59 (53-64) | 100 | 57 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | last 30% of tokens lost | 44 (38-49) | 50 (47-53) | 95 | 44 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | first token lost | 0 (0-0) | 0 (0-0) | 0 | 65 |
| Qwen2.5-0.5B-Instruct, same model both sides (pass mark 4 of 9) | 30 | 10% of tokens lost at random | 44 (37-52) | 52 (45-58) | 85 | 52 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | clean relay | 82 (77-87) | 77 (74-80) | 100 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | cache of another session | 7 (4-11) | 4 (2-6) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | 4-bit, per-channel keys (KIVI-style) | 78 (72-84) | 71 (68-75) | 95 | 77 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | 2-bit, per-channel keys (KIVI-style) | 23 (18-29) | 21 (17-26) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | 4-bit, one scale per head | 0 (0-0) | 0 (0-1) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | noise, 0.02 x std | 77 (70-83) | 74 (69-79) | 90 | 77 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | noise, 0.03 x std | 2 (0-5) | 1 (0-3) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | top 1 layer missing | 68 (64-72) | 65 (63-67) | 95 | 68 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | last 30% of tokens lost | 57 (51-62) | 49 (45-51) | 50 | 64 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | first token lost | 0 (0-0) | 0 (0-0) | 0 | 81 |
| Qwen2.5-1.5B-Instruct, notes written as prose (pass mark 5 of 9) | 30 | 10% of tokens lost at random | 54 (46-62) | 49 (41-56) | 70 | 62 |
| to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) (pass mark 9 of 9) | 60 | clean relay | 11 (8-14) | 15 (13-18) | 0 | 99 |
| to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) (pass mark 9 of 9) | 60 | receiver reads the text itself | 98 (97-99) | 99 (99-100) | 90 | 99 |
| to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) (pass mark 9 of 9) | 60 | cache of another session | 6 (4-9) | 8 (6-11) | 0 | 99 |
| to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) (pass mark 9 of 9) | 60 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 99 |
| to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling) (pass mark 9 of 9) | 60 | 4-bit, per-channel keys (KIVI-style) | 10 (8-13) | 14 (11-17) | 0 | 99 |
| to Qwen2.5-1.5B (the base model it was tuned from) (pass mark 0 of 9) | 12 | clean relay | 4 (0-8) | 0 (0-0) | 100 | 7 |
| to Qwen2.5-1.5B (the base model it was tuned from) (pass mark 0 of 9) | 12 | receiver reads the text itself | 0 (0-0) | 0 (0-0) | 100 | 0 |
| to Qwen2.5-1.5B (the base model it was tuned from) (pass mark 0 of 9) | 12 | cache of another session | 0 (0-0) | 0 (0-0) | 100 | 0 |
| to Qwen2.5-1.5B (the base model it was tuned from) (pass mark 0 of 9) | 12 | no cache arrives | 0 (0-0) | 0 (0-0) | 100 | 0 |
| to Qwen2.5-1.5B (the base model it was tuned from) (pass mark 0 of 9) | 12 | 4-bit, per-channel keys (KIVI-style) | 4 (0-8) | 0 (0-0) | 100 | 7 |
| to itself with 4-bit weights (pass mark 8 of 9) | 30 | clean relay | 92 (88-95) | 89 (86-92) | 80 | 92 |
| to itself with 4-bit weights (pass mark 8 of 9) | 30 | receiver reads the text itself | 90 (86-93) | 94 (93-96) | 100 | 90 |
| to itself with 4-bit weights (pass mark 8 of 9) | 30 | cache of another session | 12 (8-16) | 6 (4-9) | 0 | 90 |
| to itself with 4-bit weights (pass mark 8 of 9) | 30 | no cache arrives | 0 (0-0) | 0 (0-0) | 0 | 90 |
| to itself with 4-bit weights (pass mark 8 of 9) | 30 | 4-bit, per-channel keys (KIVI-style) | 93 (89-96) | 89 (86-92) | 80 | 93 |

### Table 4. Kinds of question: mean gap (points) between canary probes of one kind (rows) and real questions of one kind (columns)

| canary probes about | real: code of a unit | real: status of a unit | real: unit with a code |
|---|---:|---:|---:|
| code of a unit | 3.3 | 13.5 | 8.3 |
| status of a unit | 15.6 | 7.6 | 14.3 |
| unit with a code | 5.5 | 11.7 | 6.5 |

### Table 5. Where the canaries sit: share of question probes passed, by position of the canary

| cache condition | canary at the start | canary in the middle | canary at the end | real questions right |
|---|---:|---:|---:|---:|
| clean relay | 90 | 100 | 100 | 96 |
| last 10% of tokens lost | 89 | 100 | 6 | 90 |
| last 30% of tokens lost | 88 | 100 | 6 | 68 |
| last 50% of tokens lost | 80 | 6 | 5 | 46 |
| first token lost | 0 | 0 | 0 | 0 |
| first 10% of tokens lost | 0 | 0 | 0 | 0 |
| 10% of tokens lost at random | 58 | 66 | 73 | 66 |
| 30% of tokens lost at random | 28 | 27 | 31 | 30 |

### Table 6. Longer notes: does the check still work, and what does it cost next to re-reading?

| records | tokens | clean: real right | clean: probes passed | clean: trusted | wrong session: trusted | naive 4-bit: trusted | first token lost: trusted | last 10% lost: trusted | read (ms) | check (ms) | check / read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 254 | 93 | 96 | 92 | 0 | 0 | 0 | 0 | 329 | 419 | 1.28 |
| 48 | 784 | 93 | 91 | 83 | 0 | 0 | 0 | 0 | 1110 | 499 | 0.45 |
| 96 | 1489 | 75 | 83 | 42 | 0 | 0 | 0 | 0 | 2246 | 590 | 0.26 |
| 192 | 2897 | 60 | 69 | 8 | 0 | 0 | 0 | 0 | 4804 | 710 | 0.15 |

### Table 7. Larger models of the same family, same model on both sides (twelve conditions; answers scored ignoring capital letters, except the main run, which is exact match)

Each run sets its own pass mark on the first third of its messages (healthy handoffs only). The columns about trust and fallback are for the remaining two thirds; accuracy and probe columns are for all messages.

| model | messages | pass mark (of 9) | clean: real questions right | clean: question probes passed | clean handoffs trusted | failures: wrong and trusted, no check | failures: wrong and trusted, with check | failures: right, with check + fallback | main run's pass mark instead: clean handoffs trusted | main run's pass mark instead: wrong and trusted | mean gap, probes vs real (points) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (main run, same conditions) | 100 | 8 | 96 (95-98) | 97 (96-98) | 100 | 59.8 | 1.4 | 95.6 | 100 | 1.4 | 1.9 |
| Qwen2.5-3B-Instruct | 30 | 9 | 93 (88-96) | 98 (96-99) | 70 | 43.0 | 2.3 | 91.5 | 100 | 4.4 | 2.9 |
| Qwen2.5-3B-Instruct, 4-bit weights | 30 | 9 | 92 (88-96) | 98 (97-100) | 75 | 43.7 | 2.6 | 92.0 | 100 | 4.8 | 4.3 |
| Qwen2.5-7B-Instruct, 4-bit weights | 30 | 8 | 98 (96-100) | 99 (98-100) | 100 | 32.7 | 2.3 | 97.0 | 100 | 2.3 | 1.0 |
| Qwen2.5-14B-Instruct, 4-bit weights | 30 | 8 | 99 (98-100) | 99 (98-100) | 100 | 25.8 | 1.5 | 98.5 | 100 | 1.5 | 1.4 |

### Table 8. Two ways of scoring an answer (clean handoffs for the first four columns; the pass mark is set again under each way of scoring)

| run | status questions right: exact match | status questions right: ignoring capitals | all real questions right: exact match | all real questions right: ignoring capitals | pass mark: exact match | pass mark: ignoring capitals | wrong and trusted with check: exact match | wrong and trusted with check: ignoring capitals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (second run of the twelve conditions) | 93 | 98 | 97 | 98 | 8 | 8 | 1.8 | 1.5 |
| Qwen2.5-3B-Instruct | 97 | 98 | 92 | 93 | 9 | 9 | 2.3 | 2.3 |
| Qwen2.5-3B-Instruct, 4-bit weights | 97 | 98 | 92 | 92 | 9 | 9 | 2.6 | 2.6 |
| Qwen2.5-7B-Instruct, 4-bit weights | 17 | 97 | 72 | 98 | 6 | 8 | 14.4 | 2.3 |
| Qwen2.5-14B-Instruct, 4-bit weights | 17 | 100 | 72 | 99 | 5 | 8 | 20.6 | 1.5 |

### Table 9. Longer notes on the larger models (pass mark of the main run; answers scored ignoring capital letters)

For each failure: the share of real questions the receiver still gets right from that cache, and the share of those handoffs the check trusts. *wrong and trusted* is the share of all answers over the four failures. *check / read*: time of the nine question probes divided by the time for the receiver to read the notes itself.

| model | records | tokens | clean: real right | clean: trusted | wrong session: real right | wrong session: trusted | naive 4-bit: real right | naive 4-bit: trusted | first token lost: real right | first token lost: trusted | last 10% lost: real right | last 10% lost: trusted | the four failures: wrong and trusted, no check | the four failures: wrong and trusted, with check | check / read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct | 12 | 254 | 94 | 100 | 3 | 0 | 85 | 42 | 0 | 0 | 90 | 0 | 55.6 | 1.7 | 1.64 |
| Qwen2.5-3B-Instruct | 48 | 784 | 94 | 100 | 10 | 0 | 71 | 8 | 0 | 0 | 78 | 0 | 60.4 | 0.3 | 0.59 |
| Qwen2.5-3B-Instruct | 96 | 1489 | 90 | 100 | 8 | 0 | 61 | 33 | 0 | 0 | 81 | 0 | 62.5 | 3.1 | 0.36 |
| Qwen2.5-3B-Instruct | 192 | 2897 | 81 | 100 | 4 | 0 | 44 | 8 | 0 | 0 | 71 | 0 | 70.1 | 1.0 | 0.21 |
| Qwen2.5-3B-Instruct | 256 | 3836 | 81 | 100 | 7 | 0 | 21 | 0 | 0 | 0 | 74 | 0 | 74.7 | 0.0 | 0.18 |
| Qwen2.5-7B-Instruct, 4-bit weights | 12 | 254 | 100 | 100 | 3 | 0 | 71 | 75 | 100 | 100 | 93 | 0 | 33.3 | 1.0 | 1.96 |
| Qwen2.5-7B-Instruct, 4-bit weights | 48 | 784 | 100 | 100 | 8 | 0 | 0 | 0 | 100 | 100 | 82 | 0 | 52.4 | 0.0 | 0.84 |
| Qwen2.5-7B-Instruct, 4-bit weights | 96 | 1489 | 90 | 100 | 10 | 0 | 0 | 0 | 92 | 100 | 82 | 0 | 54.2 | 2.1 | 0.54 |
| Qwen2.5-7B-Instruct, 4-bit weights | 192 | 2897 | 90 | 100 | 3 | 0 | 3 | 0 | 92 | 100 | 81 | 0 | 55.6 | 2.1 | 0.27 |
| Qwen2.5-7B-Instruct, 4-bit weights | 256 | 3836 | 90 | 100 | 7 | 0 | 0 | 0 | 90 | 100 | 83 | 0 | 54.9 | 2.4 | 0.25 |
| Qwen2.5-14B-Instruct, 4-bit weights | 12 | 254 | 94 | 100 | 3 | 0 | 94 | 100 | 94 | 100 | 90 | 0 | 29.5 | 2.8 | 1.89 |
| Qwen2.5-14B-Instruct, 4-bit weights | 48 | 784 | 97 | 100 | 4 | 0 | 96 | 100 | 99 | 100 | 82 | 0 | 29.9 | 1.4 | 0.79 |
| Qwen2.5-14B-Instruct, 4-bit weights | 96 | 1489 | 97 | 100 | 6 | 0 | 92 | 100 | 97 | 100 | 88 | 0 | 29.5 | 2.8 | 0.52 |
| Qwen2.5-14B-Instruct, 4-bit weights | 192 | 2897 | 94 | 100 | 3 | 0 | 79 | 100 | 94 | 100 | 83 | 0 | 35.1 | 6.6 | 0.33 |
| Qwen2.5-14B-Instruct, 4-bit weights | 256 | 3836 | 99 | 100 | 7 | 0 | 76 | 92 | 99 | 100 | 86 | 0 | 33.0 | 5.9 | 0.27 |
