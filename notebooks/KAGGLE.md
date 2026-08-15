# GitHub to Kaggle to checkpoint

The local machine runs the pipeline; Kaggle runs the GPU work. The only thing
crossing between them is a checkpoint conforming to `mumu.learn.contract`.

Fast path: push to GitHub, open `notebooks/kaggle_train.ipynb` on Kaggle, edit
one line, run the cells. Everything below is the detail behind that.

## 0. Push to GitHub

```bash
git remote add origin git@github.com:lambdaentropy-spec/moumou.git
git push -u origin main
```

Keep the repo private if corpus-derived data will ever be committed. Most sign
language corpora, Mediapi-RGB and ASLLRP included, are licensed for academic use
under terms that forbid redistribution. `.gitignore` already excludes
`data/corpora/` and `data/processed/`, but the licence is the user's
responsibility, not the tool's.

## 1. Get the code into a notebook

Option A, clone from GitHub. Set notebook settings, Internet on, then edit the
`REPO` line in cell 1 of `kaggle_train.ipynb`. Kaggle can import the notebook
directly: New Notebook, File, Import Notebook, GitHub URL.

Option B, upload as a Dataset. Works with Internet off, and ships the exact
working tree rather than the last commit:

```bash
./scripts/package_for_kaggle.sh          # builds mumu-src.zip
```

Upload at kaggle.com/datasets, New Dataset, name it `mumu-src`, keep it private.
In the notebook use Add Input, Datasets, mumu-src, then uncomment Option B in
cell 1. Re-run the script and use Update on the dataset page to push a new
version.

## 2. Notebook settings

| Setting | Value |
|---|---|
| Accelerator | GPU T4 x2 (or P100) |
| Internet | off, unless cloning from git |
| Persistence | Variables and Files |

The model is deliberately small and a T4 is more than enough. Needing more means
the model has outgrown what tens of hours of annotated signing can support,
which is a signal rather than a resource problem.

## 3. Preparing data, locally, before uploading

The scripts are stdlib-only and run anywhere.

```bash
# Inspect an unfamiliar corpus first; names vary between corpora
python scripts/prepare_dataset.py tiers  corpora/*.eaf   # ELAN
python scripts/prepare_dataset.py fields corpora/*.xml   # ASLLRP

# ASLLRP / NCSLGR XML to training JSONL. Continuous ASL with frame-level
# gloss start and end times. Utterances become the grouping unit, and the
# English translation track supplies segment-level availability.
python scripts/prepare_dataset.py asllrp corpora/*.xml \
    --gloss-field "main gloss" --out data/processed/asl

# ELAN (.eaf) to training JSONL. The format Dicta-Sign-LSF and most
# academic corpora ship in.
python scripts/prepare_dataset.py elan corpora/*.eaf \
    --gloss-tier GLOSS --speech-tier TRADUCTION \
    --out data/processed/lsf

# Or from a generic gloss,start,end CSV
python scripts/prepare_dataset.py csv annotations.csv --unit ms \
    --out data/processed/asl

# Preflight before it costs GPU time
python scripts/validate_dataset.py data/processed/asl.train.jsonl \
                                   data/processed/asl.val.jsonl
```

The bundled samples exercise both adapters without a corpus:

```bash
python scripts/prepare_dataset.py tiers  examples/sample.eaf
python scripts/prepare_dataset.py fields examples/sample.asllrp.xml
```

### Which ASL corpus

| Corpus | Size | Alignment | Trains duration? |
|---|---|---|---|
| [ASLLRP / NCSLGR](https://www.bu.edu/asllrp/ncslgr-for-download/download-info.html) | tens of hours | gloss-level start/end | yes |
| [How2Sign](https://how2sign.github.io/) | 80h+ | sentence | weak |
| [YouTube-ASL](https://arxiv.org/abs/2306.15162) | ~1000h, 2500+ signers | caption | no |

Per-sign timing, not size, is the criterion. The two large corpora are the right
data for a translation model and the wrong data for this one.

Isolated-sign datasets (WLASL, MS-ASL) carry citation-form signs, which are
systematically longer than the same sign in running signing, so a duration head
trained on them overestimates across the board. `validate_dataset.py` catches
this through the mean-duration check.

### What the validator looks for

Beyond schema conformance, it hunts the pathologies that make sign duration data
quietly worthless:

| Check | Why it matters |
|---|---|
| Constant durations | Unlearnable. The loss curve will look like convergence. |
| Durations > 3s | The signature of motion-energy segmentation: movement episodes spanning several signs, not single signs. |
| Uniform `available_at` spacing | Synthesised from an assumed speaking rate, not measured. Every lag number inherits the assumption. |
| High validation OOV | Validation loss mostly measures the unknown-token path. |
| Mostly-singleton vocabulary | The embedding table will memorise. |

Exit code 0 is safe to train, 2 is warnings, 1 is errors. `--strict` promotes
warnings to errors for CI.

### Where `available_at` comes from

The training signal needs to know when each sign's content was spoken. In
descending order of trustworthiness:

1. A speech or translation tier exists (`--speech-tier`). Used directly. The
   only fully grounded option, and what interpreted corpora provide.
2. Segment-level alignment only. The segment end time repeats across its signs.
   Workable; per-sign lag within a segment is not modelled.
3. No speech track at all. Synthesised from `--speech-rate`. The tool prints a
   warning and records it in the metadata.

`prepare_dataset.py` never guesses silently: `provenance` in the `.meta.json`
always states which case applied.

### On reconstructing durations from video

Avoid it. Use annotation that already carries sign boundaries, such as ASLLRP's
frame-level gloss times or Mediapi-RGB's shipped sign temporal segmentation.
Motion-energy thresholding detects movement episodes, and under coarticulation
those routinely span several signs with no measurable pause. Durations derived
that way are not sign durations, and everything downstream inherits the error.
The validator flags it, but not producing it is cheaper.

## 4. Upload the data

Upload the `.jsonl` files as a private Kaggle dataset, for example
`asl-durations`. Attach it via Add Input, Datasets. It lands at
`/kaggle/input/asl-durations/`.

## 5. Train

The notebook walks through this; the commands are plain:

```bash
# Smoke test, no data needed, validates the loop
python -m mumu.learn.train --synthetic --epochs 10

# The control run
python -m mumu.learn.train --data $DATA --beta 0.0 --epochs 30 --out control.pt

# The real run
python -m mumu.learn.train --data $DATA --beta 0.5 --epochs 30 --out sync.pt
```

### The control run

The most valuable diagnostic in the project, and not optional. Compare `d_mean`
between the two runs.

If mean predicted duration collapses towards the floor when `beta > 0`, the loss
has found a degenerate optimum: it is minimising lag by predicting near-instant
signs rather than learning anything. Lower `beta`, raise `alpha`, re-check. The
run converges cleanly either way, so this is invisible unless checked. Cell 11 of
the notebook does the comparison.

Read the diagnostics, not just the loss: a falling sync loss with a rising mean
lag means the tolerance ran away.

## 6. Bring the checkpoint home

Download `duration.pt` from the notebook Output panel into `checkpoints/`:

```json
{ "duration": { "checkpoint": "checkpoints/duration.pt" } }
```

```bash
mumu --config config.json compare examples/announcement.jsonl
```

If the learned head does not beat a rule that says "0.52 seconds plus a bit for
longer glosses", it is not ready, and one command establishes that.

`LearnedDurationModel` needs torch locally. To keep this machine
dependency-free, export to ONNX on Kaggle, or dump the weights to JSON and write
the forward pass in pure Python. Neither is done here.

## 7. Session hygiene

- GPU quota is roughly 30 hours a week. This model needs minutes. A long run
  means something is wrong with the data size or the loop.
- `/kaggle/working` is capped at 20 GB and only persists with the persistence
  setting on. Download checkpoints before the session ends.
- Set `--seed` and record it. An unreproducible result is not a result.
- `--notes` lands in the checkpoint contract. A checkpoint nobody can trace is
  worth little.
- Keep the `.history.json` beside each checkpoint, so runs can be compared later
  without rerunning them.

## Before opening Kaggle at all

```bash
PYTHONPATH=src python -m pytest tests/ -q
python scripts/prepare_dataset.py tiers examples/sample.eaf
```

If the loss tests fail on Kaggle, do not train: they encode the four corrections
that make the synchronisation term trainable at all.
