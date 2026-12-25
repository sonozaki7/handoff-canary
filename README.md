# handoff-canary

**A known-answer check for working-memory handoffs between AI models.**

AI agents can pass work to each other in two ways. They can send text. Or one model can hand over the
*working memory* it built while reading (engineers call it the **KV cache**), so that the next model does not
have to read everything again.

The second way has a hidden risk. If the wrong memory arrives, or it was damaged or squeezed too hard on the
way, **nothing looks wrong**. The receiving model still answers fluently, often with full confidence. It is
simply answering from broken memory.

`handoff-canary` is a small check for exactly that:

1. The sender plants a few records whose content the receiver already knows (the **canaries**) among the
   private content it reads.
2. Before the receiver trusts the handed-over memory, it asks about the canaries, in the same form as its
   real questions.
3. Right answers: use the memory. Wrong answers: ask for the text instead.

It needs no training, no change to the model, and no copy of the original memory to compare with.

Report (PDF): [paper/handoff_canary.pdf](paper/handoff_canary.pdf) · every number: [results/tables.md](results/tables.md)

<!-- results:start -->
## What the experiments show

![Wrong answers that were trusted, by check](paper/figs/fig_rules.png)

100 fresh messages x 27 cache conditions on Qwen2.5-1.5B-Instruct, on one laptop. Thresholds were set on clean handoffs only (40 messages); numbers that depend on a threshold come from the other 60 messages.

- **The check tracks what the receiver can really do.** Across all 27 conditions, the share of canary questions answered correctly stays within 3.6 points, on average, of the share of real questions answered correctly (correlation 0.99).
- **It stops most silent errors.** After a failed handoff, 46.3% of all answers are wrong if the memory is simply trusted. With the check and a fallback to text, 2.1% are wrong and trusted, and 95.4% of answers are right instead of 53.7%. 100% of clean handoffs still pass.
- **A memory from the wrong session gives confident wrong answers.** The receiver returns the *other* session's access code in 100% of look-ups, with confidence 0.996 (with the right memory: 0.999). The check lets 0% of such handoffs through.
- **How the check asks matters.** A cheaper fill-in style of check passes 91% of the time on a memory that answers 0% of real questions (naive 4-bit compression), and 76% of the time when the first token was lost and 0% of real questions are answered.
- **"Numerically close" is not enough.** A memory with cosine similarity 0.9995 to the original answers 11% of real questions (noise); one at 0.9949 answers 96% (careful 4-bit compression).
- **An intact memory can still be unreadable.** A fine-tuned sibling of the sender (Qwen2.5-Coder) answers 11% of real questions from the sender's memory and 98% from the text. A checksum would accept that handoff; the canaries reject it.
- **It carries over to a newer model.** Qwen3-1.7B, over eleven kinds of failure: wrong and trusted answers fall from 56.3% to 6.1%.
- **It also held on three larger models, in short runs.** Qwen2.5-Instruct with 3, 7 and 14 billion parameters, 30 messages each, one model family, over the same eleven kinds of failure (run on a free Colab GPU; the 7B and 14B models only with 4-bit weights). With the pass mark of the small model (8 of 9) used as it is, wrong and trusted answers fall from 43.0% to 4.4% (3B), from 32.7% to 2.3% (7B) and from 25.8% to 1.5% (14B), and every clean handoff passes; the small model on the same eleven kinds: 59.8% to 1.4%. A pass mark set again on 10 messages of each model gives 2.3%, 2.3% and 1.5%, but for the 3B model it comes out as 9 of 9 and only 70% of its clean handoffs then pass. Larger models shrug off some kinds of damage that ruin the small one, and the check then simply lets those handoffs through. A memory from the wrong session still fools every size: the 7B and 14B models return the other session's code in 100% and 98% of look-ups.
- **How answers are compared matters too.** The 7B and 14B models write one-word answers with a capital letter ("Amber" for "amber"). Scored by exact match, the 7B model seemed to get 17% of status questions right; ignoring capital letters it gets 97%. Since version 0.2.0 the check ignores capital letters, and every answer is recorded both ways. The results for the small models are exact-match, as first published; a second run of the small model, scored both ways, changes little (wrong and trusted with the check: 1.8% by exact match, 1.5% ignoring capital letters).
- **It is only as sharp as the receiver is reliable.** Where the receiver struggles with the task even on a perfect handoff (the same model with notes written as prose: 82% right; Qwen2.5-0.5B: 65%; SmolLM2-1.7B: 57%), the pass mark has to be lower and more errors get through: 11.8%, 19.9% and 26.2% of answers are wrong and trusted, against 67.2%, 76.4% and 67.8% with no check.
- **The price.** Three canaries among twelve records change the accuracy of a clean handoff from 97.2% to 96.5% for this small model (-0.7 points, 95% interval -2.2 to +0.8). The check is nine short questions: for 254-token notes it takes 1.28 times as long as reading the notes again, for 2897-token notes 0.15 times. But at that length this small model answers only 60% of real questions even from a perfect handoff, so for the small model the check is never both cheap and useful.
- **On long notes, with larger models, the check is cheap and still works.** For notes of 3836 tokens the nine questions take 0.18 (3B), 0.25 (7B) and 0.27 (14B) of the time of reading the notes again. The three models still read notes of that length (81%, 90% and 99% of real questions right from a clean handoff; the small model: 60% already at 2897 tokens), every clean handoff passes, and over four kinds of failure wrong and trusted answers fall from 74.7% to 0.0% (3B), from 54.9% to 2.4% (7B) and from 33.0% to 5.9% (14B). This is a small run: 12 messages per length, on a shared cloud GPU. It also shows a gap: one kind of mild damage (naive 4-bit compression of the memory) passes 92-100% of checks on the 14B model, and up to 22.2% of the answers from it are wrong and trusted. Three planted records are too few for long notes.

The checks compared. Where a check has a threshold, it is set so that each trusts the same share of clean calibration handoffs. The similarity check is counted as rejecting a handoff whenever similarity cannot be computed, which flatters it.

| check | clean handoffs trusted | wrong answers trusted (% of all answers) | right, with text fallback (%) |
|---|---:|---:|---:|
| no check (trust every handoff) | 100 | 46.3 (45.2-47.4) | 53.7 (52.4-54.9) |
| numeric similarity to the original, at least 0.5 | 100 | 15.5 (14.9-16.2) | 82.2 (80.6-83.8) |
| receiver's confidence, answer by answer | 100 | 29.3 (28.2-30.5) | 69.9 (68.3-71.3) |
| receiver's confidence, averaged over the handoff | 98 | 8.3 (7.3-9.3) | 89.9 (87.9-91.5) |
| canaries, fill-in probes | 100 | 8.1 (7.1-9.3) | 89.9 (87.8-91.6) |
| canaries, question probes (this work) | 100 | 2.1 (1.6-2.7) | 95.4 (93.4-97.1) |

![What the check does, one row per thing that can go wrong](paper/figs/fig_gate.png)

Each row is one thing that can happen to the memory on the way. Grey: real questions answered correctly when the memory is simply trusted. Green: the same with the check and a fallback to text. The column on the right is the share of handoffs the check trusted.

![Canary pass rate against real accuracy, one point per condition](paper/figs/fig_track.png)

Each point is one cache condition. Filled circles (the check as designed) lie near the diagonal. Triangles (the cheaper fill-in style) pass on several memories that cannot answer questions.

### 日本語の要約

AIエージェント同士は、文章の代わりに「作業メモリ」（KVキャッシュ）をそのまま渡して仕事を引き継ぐことができます。ところが、別のセッションのメモリが届いたり、圧縮しすぎたりしても、受け取った側のモデルは普段どおり自信を持って答えてしまい、間違いに誰も気づけません。

handoff-canary は、そのための小さな確認の仕組みです。送り手は、受け手があらかじめ答えを知っている記録（カナリア）を数件まぜてから読みます。受け手は本番の質問をする前に、本番と同じ聞き方でカナリアについて質問します。正しく答えられればメモリを使い、答えられなければ文章を読み直します。追加の学習も、モデルの変更も、元のメモリとの比較も要りません。

Qwen2.5-1.5B-Instruct での実験（100メッセージ × 27条件）では、引き継ぎに失敗したときに気づかれないまま信用される誤答が、全回答の 46.3% から 2.1% に減りました。受け手のモデル自体がこの課題を苦手とする場合は、効果が小さくなります。より大きなモデル（Qwen2.5-Instruct の 3B・7B・14B、各30メッセージ）でも同じ傾向で、25.8〜43.0% から 1.5〜4.4% に減りました。単純な検索課題での結果であり、限界は下の「Limits」と報告書にまとめています。
<!-- results:end -->

## Try it

```bash
git clone https://github.com/sonozaki7/handoff-canary && cd handoff-canary
pip install -e .
python demo.py            # downloads Qwen2.5-1.5B-Instruct (about 3 GB) on first run
```

The demo hands one model's memory to another four times: once cleanly, and three times with something wrong.
Output on an Apple M2 laptop:

```text
sender   : Qwen/Qwen2.5-1.5B-Instruct
receiver : Qwen/Qwen2.5-1.5B-Instruct
the sender read 12 private records plus 3 canaries: 254 tokens, cache 7.3 MB at 16 bits
real question : What is the access code for Ombria? Reply with the code only.
true answer   : S6X7

1. clean handoff
   without a check the receiver answers: 'S6X7' with confidence 1.00 -> right
   canary check: PASS: 8/9 probes right (need 8); code 100%, status 67%, reverse 100%
   -> trust the cache. answer: 'S6X7'

2. the cache of another session arrives by mistake
   without a check the receiver answers: 'D9Q9' with confidence 1.00 -> WRONG
   canary check: FAIL: 0/9 probes right (need 8); code 0%, status 0%, reverse 0%
   -> do not trust the cache, read the text instead. answer: 'S6X7'

3. the cache was squeezed to 4 bits with one scale per head
   numeric similarity to the original cache: 0.962 (looks fine)
   without a check the receiver answers: 'OMBRIA' with confidence 0.23 -> WRONG
   canary check: FAIL: 0/9 probes right (need 8); code 0%, status 0%, reverse 0%
   -> do not trust the cache, read the text instead. answer: 'S6X7'

4. the first token of the cache was lost on the way
   without a check the receiver answers: 'You are a careful assistant. Answer strictly' with confidence 0.46 -> WRONG
   canary check: FAIL: 0/9 probes right (need 8); code 0%, status 0%, reverse 0%
   -> do not trust the cache, read the text instead. answer: 'S6X7'
```

In case 2 the receiver is fully confident and wrong: `D9Q9` is the access code from the *other* session.

## Use it in your own code

```python
from handoff_canary import load, check, plant, record_canary

sender = receiver = load("Qwen/Qwen2.5-1.5B-Instruct")

# sender: plant known records among the private ones, then read
canaries = [record_canary("Zantor", "K4P7", "amber"),      # values fresh for every handoff,
            record_canary("Wexley", "T9B3", "red"),        # known to both sides
            record_canary("Yarmel", "H2M8", "blue")]
lines = plant(private_lines, canaries)                     # one at the start, one in the middle, one at the end
cache = sender.prefill(prefix_token_ids)                   # the memory that is handed over

# receiver: test the memory before trusting it
result = check(receiver, cache, start_pos=len(prefix_token_ids), canaries=canaries,
               ask=build_question_prompt)                  # the same function that builds real questions
if result.passed:
    ...   # answer from the cache
else:
    ...   # ask for the text
```

`record_canary` makes canaries in the record format of the experiments here. For other content, build
`Canary(name, line, probes)` yourself: the line should look like your real content and the probes should look
like your real questions. That second point matters, see the results above.

## What is new here, and what is not

**Not new.** Passing a KV cache between models; the fact that a cache can be numerically close and still
unusable (Deng et al., arXiv:2610.22016); swapping in another example's cache as a test (Cheng et al.,
arXiv:2608.04893; LatentCommBench, arXiv:2612.03355); protecting the bytes with a signature or a watermark
(Brito and Baquero, arXiv:2606.28958; KVMark, arXiv:2611.20454); and the general idea of a known-answer test,
which is old (pilot symbols in radio, self-tests in cryptography). A tool called
[pi-canary](https://github.com/sebaxzero/pi-canary) already hides canary tokens in a single agent's own
context to notice truncation.

**What this adds, as far as I can find.** Planting known content in the memory that is handed from one model to
another, and letting the receiver test it before use; a measurement, across many causes of failure, of how
well that test predicts the receiver's real accuracy; and the finding that the form of the test decides whether
it is valid. The report's related-work section has the details and the references.

## Limits

- **Model size.** The main run uses a model with 1.5 billion parameters. The larger ones (3, 7 and 14 billion,
  all from one family) were run on 30 messages each and eleven kinds of failure. The 7B and 14B models were run
  only with 4-bit weights. The 3B model was run both ways; its run with 4-bit weights exceeded a limit of our
  own validation script (0.90 against 0.5), so it is shown for comparison only and left out of summary ranges.
- **One synthetic task.** Every real question is a look-up in short structured notes. No reasoning,
  summarizing or tool use.
- **The test questions resemble the real questions.** That is the method, and also why it tracks so well here.
- **Weak receivers.** The check is only as sharp as the receiver is reliable on healthy handoffs. A model that
  often fails the task anyway needs a lenient pass mark, and then more errors get through.
- **Same architecture on both sides.** No translation between different model architectures.
- **Simulated faults** on one laptop and one cloud GPU, not failures observed in a real serving system.
- **Cost.** For short messages the check costs more than reading the text again. It gets cheap for long ones,
  where the small model is no longer reliable. That the check is cheap and useful at once is shown only for the
  three larger models, in a small run (12 messages per length, four kinds of failure, times from a shared cloud GPU).
- **Not a security feature.** It catches honest mistakes. A sender who wants to deceive can pass it.

## Reproduce

```bash
pip install -e ".[experiments,test]"
pytest                                    # engine against the framework, on tiny random models (seconds)
python experiments/validate_engine.py Qwen/Qwen2.5-1.5B-Instruct
bash experiments/run_all.sh               # every run on the small models (about 3 hours on an Apple M2)
bash experiments/run_larger.sh            # the 3B, 7B and 14B models (two to three hours on one 16 GB GPU)
python experiments/analyze.py             # every number, table and figure, from results/*.jsonl
bash paper/build.sh                       # the report (needs tectonic)
```

The larger models need a CUDA GPU with 16 GB of memory. The free T4 on Google Colab is enough:
open [`notebooks/larger_models_colab.ipynb`](notebooks/larger_models_colab.ipynb) there and choose *Run all*.

The raw records of every answer in every condition are in [`results/`](results) as JSON lines, so the analysis
can be rerun, or redone differently, without running any model. Two runs were planned longer and stopped early
to save time, and one was stopped because it was uninformative; `experiments/run_all.sh` says which, and
reproduces the files as published.

| Path | What it is |
|---|---|
| `handoff_canary/canary.py` | the check: `plant`, `check`, `Canary` |
| `handoff_canary/engine.py` | a small explicit forward pass that exposes the KV cache as plain tensors |
| `handoff_canary/channel.py` | the things that can go wrong: quantization, noise, lost layers, lost tokens |
| `handoff_canary/messages.py` | the test messages (fresh random records for every message) |
| `experiments/` | the runs, the analysis, the tables and figures |
| `notebooks/` | the larger-model runs as a Colab notebook |
| `results/` | raw records, `summary.json`, `tables.md` |
| `paper/` | the report, its source and figures |

## Cite

```bibtex
@techreport{nozaki2026handoffcanary,
  author = {So Nozaki},
  title  = {Handoff Canaries: A Known-Answer Check for Working-Memory Handoffs Between Language Models},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/sonozaki7/handoff-canary}
}
```

Permanent copies, in case this page ever moves: the v0.1.0 commit is kept by
[Software Heritage](https://archive.softwareheritage.org/swh:1:rev:38d212d09379a6fd000f457453660dc06afe160f)
(`swh:1:rev:38d212d09379a6fd000f457453660dc06afe160f`) and by the
[Internet Archive](https://web.archive.org/web/20261224182247/https://github.com/sonozaki7/handoff-canary), and the
[v0.1.0 release](https://github.com/sonozaki7/handoff-canary/releases/tag/v0.1.0) carries the first report as a PDF.
The [v0.2.0 release](https://github.com/sonozaki7/handoff-canary/releases/tag/v0.2.0) adds the larger models and
carries the updated report.

## How this was made

The author chose the topic (direct handoffs of internal state between AI agents) and set the goal. An AI agent
(Claude, by Anthropic) chose the method, wrote the code, ran the experiments and wrote the report, at the author's
request. A second AI model reviewed the analysis code and the claims, and the errors it found were corrected. No
person has reproduced the results yet and no expert in the field has reviewed them, so please rerun the numbers
before you rely on them. Everything needed is in this repository.

## Licence

MIT. Questions and corrections: open an issue.
