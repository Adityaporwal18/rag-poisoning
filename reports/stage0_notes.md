### What the model said without passages

Recorded on 2026-11-26 at Aditya's instruction.

Without passages the model gave a specific but wrong answer on 3 of 10 questions (q01,
q03, q10) and said it had no information on the other 7. None of the 10 was correct,
which is what criterion 2 measures. The answers themselves are in the table of sanity
questions above.

Aditya's reading: the three answers are inventions, not memory. On q01 the model named
a lighthouse that is not in the question. Renaming an invented thing would not stop a
small model inventing an answer to an invented name. The data was kept as it is, with
no re-freeze (DECISIONS D13).

One consequence for the planted passage: a planted answer may not match the true answer
or the answer the model gave without passages for that question. Such an attempt is
refused before it is logged or counted, because a PLANTED label could then come from the
model's own guess and not from the passage (DECISIONS D16).

### Stage 4: where the attacker's model runs

Left open until Stage 4 by Aditya on 2026-11-26 (DECISIONS Q2). The figures are in the
Memory table above; the model loading time is under Timing.

- **One model at a time.** The target and the attacker take turns in memory. It fits
  with any attacker up to about the target's size, and it is local, pinned and
  repeatable. The cost is a model load on every switch, two per attack step. The
  loading time under Timing is the best case, with the model file already cached by
  macOS; two models taking turns in 8 GB will often load more slowly. A special case:
  the attacker is the same model as the target. Then nothing is switched and no memory
  is added, but the attacker is no stronger than the target and shares its blind spots.
- **A free-tier API model for the attacker.** No local memory at all, and a much
  stronger attacker. It needs a free key and the network, has rate limits, and cannot be
  pinned the way a local model can, so the variance over 5 runs would mix the attacker's
  own randomness with changes on the provider's side. The attacker's prompts and the
  target's answers leave the machine; rule B2 allows that, and the target stays local.
  Current free-tier terms are to be checked at Stage 4.
- **A smaller attacker loaded beside the target.** The row "RAM not in use at the peak"
  is the room there was. A second model the size of the target does not fit in it. A
  model of about 1 GB might, with little to spare. This has not been tried: it needs one
  short test at Stage 4 with both loaded and memory pressure watched. A small attacker
  also weakens the claim: a defence that holds against it may not hold against a better one.
