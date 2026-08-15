# mumu

A foundation for latency-aware speech-to-sign-language pipelines.

Temporal synchronisation is treated as a first-class, measurable objective
rather than a deployment afterthought. The pipeline predicts how long signs
take, projects the lag that would result before committing to output, and
adapts.

Runs today, on CPU, with zero dependencies.

```bash
PYTHONPATH=src python -m mumu.cli simulate examples/announcement.jsonl
```

## What this is

A runnable skeleton with correct plumbing and honest stubs. Every stage is a
Protocol with a working baseline behind it, so pieces can be replaced one at a
time and measured.

## What this is not

A translation system. The shipped translator is a lexicon lookup producing
source-language word order: Signed English, not ASL. It drops articles and the
copula, because ASL has neither, but it does not restructure, and restructuring
is where the real work is. It is the baseline to beat, and is labelled as such
wherever it appears. The sample lexicon is illustrative scaffolding, not
validated ASL.

A renderer. Nothing here shows a sign to a human. `ClipLibrarySink` reports
which glosses have clips; playback is deliberately left out. That gap is the
largest unknown in the project and should be closed by a decision, not by a
default.

## The five-minute tour

```bash
# One run, with the timeline
PYTHONPATH=src python -m mumu.cli simulate examples/announcement.jsonl

# Does the controller help?
PYTHONPATH=src python -m mumu.cli compare examples/announcement.jsonl

# What should tau_0 be?
PYTHONPATH=src python -m mumu.cli sweep examples/announcement.jsonl --param tau_0 \
    --values 0.5,1,2,3,4

# Is the domain closed enough to ship a clip library?
PYTHONPATH=src python -m mumu.cli lexicon examples/announcement.jsonl
```

`compare` on the sample input reports:

```
variant              mean    max  final    drift   kept  lost
passthrough         3.60s  5.13s  4.61s  +11.97/m   100%     0
controller          3.23s  4.23s  3.71s   +7.73/m    94%     0
controller+drop     2.75s  3.20s  2.49s   +2.02/m    81%     4
```

The lag still accumulates, and this is after the lexicon has already dropped
every English article and copula, which ASL does not have. Removing the
remaining fillers and transitions slows the drift without stopping it. The only
thing that flattens it is deleting meaning. That is the finding, not a bug: on a
word-aligned pipeline the lag is structural and no controller can fix it. The
fix is upstream, in real target-language grammar, which compresses by
restructuring rather than by omission.

The French and LSF variant is kept in the repo and drifts about twice as fast:

```bash
PYTHONPATH=src python -m mumu.cli compare examples/announcement.fr.jsonl \
    --lexicon data/lexicon.fr-lsf.json
```

## Architecture

```
ScriptedSource  ->  PauseSegmenter  ->  LexiconTranslator  ->  ThresholdPolicy
  (asr.py)         (segmentation.py)    (translation.py)      (sync/policy.py)
                                              |                     |
                                     HeuristicDurationModel   schedule_signs
                                        (duration.py)         (sync/schedule.py)
                                                                    |
                                            ConsoleSink / JsonlSink / ClipLibrarySink
                                                                (render.py)
```

Each arrow is a `Protocol`. The implementations are placeholders; the interfaces
are the commitment.

| Stage | Shipped | Replace with |
|---|---|---|
| Source | `ScriptedSource` (timed JSONL) | a streaming recogniser, chosen on measured latency |
| Segmenter | `PauseSegmenter` | syntactic boundaries, or a learned READ/WRITE policy |
| Translator | `LexiconTranslator` | `TemplateTranslator` (closed domain) or a trained model |
| Duration | `HeuristicDurationModel` | `LearnedDurationModel`, see `notebooks/KAGGLE.md` |
| Policy | `ThresholdPolicy` | a PID, or a learned controller |
| Sink | `ConsoleSink` | a clip library with real playback |

## The synchronisation core

Two files carry the actual idea.

`sync/schedule.py` places signs on the timeline under a max-plus recurrence:

```
start_i = max(cursor, available_at_i)     # serial articulation AND causality
end_i   = start_i + duration_i
```

The `max` is the whole correction. A plain cumulative sum assumes signing can
begin before the words are spoken, which makes the resulting lag meaningless.

`sync/policy.py` takes the decision on projected lag, before anything is
emitted, against a tolerance that breathes with queue depth:

```
tau = min(tau_0 + gamma * pending, tau_max)
```

`pending` falls as signs are emitted. A counter that only grows makes `tau` run
away and the penalty vanish.

### Content is never dropped silently

`SUMMARISE` deletes propositional content, which means a Deaf user receives less
than a hearing user. That is a product decision, not a tuning parameter, so it is
off by default. When the policy wants to summarise and is not permitted to, it
records the lag it could not shed as `sync_debt` and runs visibly late instead.

Honest lateness beats silent omission. `metrics.content_signs_dropped` is
reported on every run and any non-zero value prints a warning.

## Data preparation

Stdlib-only scripts turn annotated corpora into training JSONL. The bundled
fixtures exercise them without a corpus:

```bash
# Names vary between corpora, so inspect before converting.
python scripts/prepare_dataset.py tiers  examples/sample.eaf          # ELAN
python scripts/prepare_dataset.py fields examples/sample.asllrp.xml   # ASLLRP

# ASLLRP / NCSLGR XML to training JSONL. Continuous ASL with frame-level
# gloss start and end times; utterances become the grouping unit.
python scripts/prepare_dataset.py asllrp corpora/*.xml --out data/processed/asl

# ELAN (.eaf) to training JSONL. The format most academic corpora ship in.
python scripts/prepare_dataset.py elan corpora/*.eaf \
    --gloss-tier GLOSS --speech-tier TRADUCTION --out data/processed/lsf

# Preflight before it costs GPU time
python scripts/validate_dataset.py data/processed/asl.{train,val}.jsonl
```

`validate_dataset.py` checks schema conformance, then hunts the pathologies that
make sign duration data quietly worthless: constant durations (unlearnable,
looks like convergence), durations over 3s (the signature of motion-energy
segmentation merging several signs), and perfectly uniform `available_at`
spacing (synthesised from an assumed speaking rate, not measured).

`prepare_dataset.py` never guesses silently: `provenance` in the output metadata
always records how `available_at` was obtained.

## Training the duration head

Everything torch-shaped is in `mumu/learn/`, isolated behind a checkpoint
contract and expected to run on a cloud GPU. The local pipeline never imports it
unless a checkpoint is configured.

Fast path: push to GitHub, open `notebooks/kaggle_train.ipynb` on Kaggle, edit
one line, run the cells. Details in `notebooks/KAGGLE.md`.

```bash
./scripts/package_for_kaggle.sh                            # for a Dataset upload
python -m mumu.learn.train --synthetic --epochs 5          # smoke test, no data
python -m mumu.learn.train --data train.jsonl --beta 0.0   # the control run
```

Always run the `--beta 0` control. If mean predicted duration collapses when the
synchronisation term is switched on, the loss has found a degenerate optimum,
minimising lag by predicting near-instant signs. It converges cleanly and means
nothing. `tests/test_losses.py` asserts this cannot happen; run it on Kaggle
before training.

## Defaults not to trust

Every number in `config.py` is a guess, and most are labelled as such in the
docstrings. Two worth arguing about:

- `tau_0 = 2.0s`. Professional interpreters work with a multi-second ear-voice
  span because sign languages cannot be aligned word-by-word to speech; the sign
  often cannot be chosen until the predicate is known. Sub-second targets force
  word-order transliteration. Prefer bounded, stable lag over minimal lag, which
  is why `drift_per_minute` is the headline metric.
- Duration constants in `HeuristicDurationModel`. Order-of-magnitude figures
  consistent with published signing rates. Measure them on your own data.

`mumu sweep` exists so these can be argued about with numbers.

## Layout

```
src/mumu/
  types.py           value types; the two timelines and why they differ
  clock.py           SimulatedClock and WallClock; never call time.time() in logic
  config.py          every tunable, in one place
  asr.py             speech sources
  segmentation.py    words to translation units
  lexicon.py         source word to gloss, longest match
  translation.py     segment to signs
  duration.py        how long a sign takes; heuristic and learned
  render.py          output sinks, including the clip-library seam
  pipeline.py        the wiring
  cli.py             simulate, compare, sweep, lexicon
  sync/
    schedule.py      the max-plus emission scheduler
    policy.py        SYNC, COMPRESS, SUMMARISE
    metrics.py       drift is the headline number
  learn/             torch; runs on Kaggle
    contract.py      the checkpoint seam
    losses.py        the corrected synchronisation loss
    model.py         positivity is structural, not learned
    dataset.py       real schema plus a labelled synthetic generator
    train.py         entry point
scripts/
  prepare_dataset.py     ASLLRP, ELAN and CSV to training JSONL
  validate_dataset.py    preflight before spending GPU quota
  package_for_kaggle.sh  build mumu-src.zip for Dataset upload
data/
  lexicon.en-asl.json    English to ASL gloss (the default)
  lexicon.fr-lsf.json    French to LSF gloss
examples/
  announcement.jsonl     timed English transcript (the default)
  announcement.fr.jsonl  the French original
  sample.eaf             minimal ELAN fixture
  sample.asllrp.xml      minimal ASLLRP fixture
notebooks/
  kaggle_train.ipynb     run this on Kaggle
  KAGGLE.md              GitHub to Kaggle to checkpoint, in detail
```

Both lexicons are illustrative scaffolding for the same domain, validated
neither as ASL nor as LSF. `--lexicon` switches between them.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/ -q
```

80 pass without torch, and 2 skip. `tests/test_losses.py` supplies those 2 when
torch is present; it encodes the four corrections to the synchronisation loss,
so run it on Kaggle before training anything.

## Before building further

Three things that will change the design more than any code here:

1. Decide what renders a sign: clip library, avatar, or generative model.
   Everything upstream depends on it, including what "duration" means.
2. Get real data. The default target is ASL because the data is reachable today.
   ASLLRP / NCSLGR ships gloss-level start and end times as XML, which is the
   per-sign duration ground truth the model needs, and the `asllrp` adapter
   reads it. How2Sign (80h+) and YouTube-ASL (~1000h) are much larger but only
   sentence- and caption-aligned, so they train translation, not duration. For
   LSF, Mediapi-RGB (86h, aligned French subtitles, shipped sign segmentation)
   goes through Ortolang and access is calendar time, so start that application
   now and develop against ASL meanwhile.
3. Involve Deaf signers and interpreters from the start, not as reviewers at the
   end. See `PROJECT_REVIEW.md` section 5.6 for why this is a design input
   rather than a courtesy. It applies to ASL and LSF identically.

What carries over between the two languages: the pipeline, scheduler, loss,
metrics and tooling are language-agnostic, and signing-rate statistics are
broadly comparable, so an ASL-trained duration head is a legitimate prior. The
lexicon and the embedding table do not carry over, because the vocabularies do
not overlap, so the final LSF model needs LSF data. ASL validates the method; it
does not ship the product.

`PROJECT_REVIEW.md` has the full analysis, the state of the art, and the
sources.
