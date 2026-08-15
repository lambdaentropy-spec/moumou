# MouMou: Understanding & Technical Review

**Date:** 2026-08-12
**Scope:** everything in `Document/`: `technical description.docx`, `lsf.py`, `Prediction optimisation Algorithm.py`
**Status of the code:** design notes / prototype sketches, not a runnable system.

## 1. What I understand the project to be

**MouMou** is a real-time **speech → French Sign Language (LSF)** translation system. The
distinguishing idea is not the translation itself but **temporal synchronisation**: the system is
supposed to actively manage the growing delay ("décalage") between the spoken source and the
signed output, instead of letting it accumulate.

The three documents are three views of the same design:

| File | Role |
|---|---|
| `technical description.docx` | The design rationale, why lag accumulates and four strategies to fight it |
| `lsf.py` | Formulas + a data-acquisition script (MediaPipe) + a standalone duration predictor + deployment/optimisation notes |
| `Prediction optimisation Algorithm.py` | The same idea expressed as a T5-based training/inference pipeline |

### 1.1 The problem statement

Naive word-by-word speech→sign translation accumulates delay, because (in the documents' framing)
signs are slower to produce than spoken words. Once the interpreter output falls several seconds
behind, it becomes unusable.

### 1.2 The four proposed strategies (from the .docx)

1. **Change the translation unit**: move from word-level to *segment-to-sequence*: wait for a
   pause or a syntactic boundary and translate a whole meaning group.
2. **Look-ahead prediction**: a causal-attention model predicts the next ~3 signs before the
   source phrase finishes; a confidence classifier starts signing once P(end of phrase) > 80%.
3. **Time as an optimisation constraint**: a temporal loss penalising both lag and over-run, plus
   a controller (the .docx says *PID*) that speeds up generation when the buffer grows and slows it
   when the buffer empties.
4. **Semantic compression (pruning)**: drop fillers ("um", "you know"), condense redundancy, because
   LSF is synthetic and fewer signs = easier catch-up.

### 1.3 The technical schema

**Attention with temporal decay**: a forgetting factor so old words stop influencing the output:

```
weight(word_i) = softmax( score(word_i) − λ · (t_now − t_end(word_i)) )
```

**Dynamic tolerance / catch-up threshold:**

```
τ(t) = 0.5 s + 0.3 · (buffer size)
```

**Three-mode controller:**

| Lag | Mode | Action |
|---|---|---|
| < 0.5 s | SYNC | normal output rate |
| 0.5-1.5 s | ACCELERATE | drop transition signs ("et", "donc"), drop repetitions |
| > 1.5 s | SKIP | abandon the current phrase, emit a 2-sign summary, resynchronise |

**Composite loss:**

```
L_total = L_semantic (cross-entropy)  +  α · L_duration  +  β · L_sync
L_duration = (d_pred − d_true)²
L_sync     = max(0, lag − τ)²          α = 0.3, β = 0.5
```

The claimed novelty is that `L_sync` is **differentiable**: synchronisation is *learned* during
training rather than only patched at inference by the controller.

### 1.4 The intended pipeline

```
audio ──► CTC / ASR ──► word stream + timestamps
                            │
                            ├──► translation model (T5) ──► sign token sequence
                            └──► duration predictor (MLP or LSTM+attention) ──► d̂ per sign
                                            │
                                   lag estimator  δ(t) = Σd̂ − t_speech
                                            │
                                   3-mode controller (SYNC / ACCELERATE / SKIP)
                                            │
                                     ??? rendering ???  ← not specified anywhere
```

### 1.5 Data acquisition

`extract_sign_durations.py` (inside `lsf.py`) uses **MediaPipe Holistic** on LSF video, measures
frame-to-frame motion energy of upper-limb landmarks, and marks a "sign" as the interval between
motion rising above and falling below a threshold (`SEUIL_MOUVEMENT = 0.015`), discarding intervals
< 0.3 s. Output: `durees_signes.csv` with `(start, end, duration)`. There is a helper to merge
signs separated by < 0.3 s.

### 1.6 Deployment ambitions

INT8 quantisation → ONNX export → Raspberry Pi (JIT + threads + async display queue) and browser
(ONNX Runtime Web / WASM, canvas display).

## 2. What I think is genuinely good here

- **Framing latency as a first-class, trainable objective** is the right instinct. Most sign-language
  translation work optimises quality only and treats timing as a deployment afterthought.
- **The hinge form `max(0, lag − τ)²`** is well chosen: it is zero inside the tolerance band, so the
  model isn't penalised for acceptable delay, and gradients only appear when it actually drifts.
- **Segment-level rather than word-level translation** (strategy 1) is correct and is what the
  literature converged on too.
- **Predicting sign duration from context** is a real and under-explored need; it is what lets you
  schedule output rather than just emit greedily.
- **Separating the learned part (loss) from the reactive part (controller)** is a sound architecture.
- **Planning for edge/browser deployment early** is pragmatic for an accessibility product.

## 3. Where the design is wrong, or contradicts itself

These are the issues I'd want resolved before writing any more code.

### 3.1 The core premise ("signs are slower, so lag is inevitable") is only half true

The classic finding (Bellugi & Fischer, 1972, *Cognition*) is that **a sign takes roughly twice as
long as a spoken word, but a proposition takes about the same time in both modalities**. Signed
languages compensate through *simultaneity*: spatial grammar, classifiers, non-manual markers and
role shift carry several channels of information at once.

The implication is significant: **the lag you are fighting is mostly an artefact of a word-aligned
translation model, not a property of LSF.** A system that produces real LSF (topic-comment,
spatial verb agreement, buoys, simultaneous non-manuals) does not need to "catch up" nearly as
often as one producing word-order-mimicking *français signé*. Compression by *deletion* (your
ACCELERATE/SKIP modes) is the crude substitute for compression by *grammar*.

### 3.2 The 0.5 s target is not just hard, it's the wrong target

Professional interpreters work with a deliberate ear-voice span (*décalage*), typically several
seconds, precisely because they must hear enough to restructure. LSF is not linearly alignable to
French: you often cannot choose the sign until you know the predicate and its arguments.

Forcing lag below 0.5 s mechanically forces the model into word-order transliteration. **I'd
recommend re-specifying the objective as "bounded, stable lag" (e.g. keep δ within 2-4 s and never
let it drift) rather than "minimal lag."** Stability matters more than magnitude for comprehension.

### 3.3 SKIP mode is content deletion, and should be a product decision, not a control heuristic

"Lag > 1.5 s → summarise the phrase in 2 signs" means a Deaf user silently receives less
information than a hearing user, with no signal that anything was dropped. That is an accessibility
and arguably a legal problem, not a tuning parameter. The World Federation of the Deaf / WASLI
joint statement on signing avatars is directly relevant here, as is the Deaf-led critique of sign
language AI research agendas (see §5).

Minimum mitigations: (a) never drop propositional content, only redundancy and disfluency;
(b) surface an explicit "content compressed" indicator; (c) evaluate with Deaf users, not BLEU.

### 3.4 The dynamic threshold τ is implemented in the loss but *not* in the controller

`ThreeModeController.get_mode()` computes `tau = tau_0 + gamma * buffer_size`, **and then never
uses it.** It compares `lag` against the fixed constants `tau_sync` (0.5) and `tau_accel` (1.5).
`skip_threshold` is never read at all. So the central "dynamic tolerance" idea exists only at
training time. Training and inference optimise different criteria.

### 3.5 `buffer_size` is defined in a way that makes `L_sync` vanish

```python
buffer_size = torch.cumsum((durations_pred > 0).float(), dim=1)
tau = self.tau_0 + self.gamma * buffer_size
```

Predicted durations are essentially always > 0, so this cumsum is just the **position index**.
τ therefore grows as `0.5 + 0.3·t`: at position 20, τ = 6.5 s. The tolerance outruns any realistic
lag within a few tokens and `L_sync` collapses to ~0. The loss will look like it's converging while
teaching the model nothing.

`buffer_size` should mean **pending, not-yet-emitted signs** (a quantity that goes *down* when you
emit), not a monotonic counter. And it must be recomputed per emission step, not by cumsum over a
static sequence.

### 3.6 `L_sync` can be minimised by predicting zero durations

`lag = cumsum(d̂) − t_speech`. Driving all `d̂ → 0` (or negative; nothing constrains the sign)
minimises `L_sync` perfectly. The only counterweight is `L_dur` with weight α = 0.3, and the sync
term is weighted higher (β = 0.5). **This is a degenerate optimum and I'd expect the model to walk
straight into it.**

Fixes: constrain the duration head output to be positive (`softplus`/`exp`), predict in log-space,
and consider penalising `|lag|` asymmetrically rather than allowing unbounded negative lag.

### 3.7 Durations are predicted from the *speech* side but summed as if they were *sign* durations

`DurationPredictor` runs on `hidden_states` = **encoder** output, i.e. one value per *source*
token. `cumsum` over that is then compared against sign timing. Source and target sequences have
different lengths and different alignments. The duration head belongs on the **decoder** side, one
prediction per emitted sign.

### 3.8 The gloss/rendering gap: the biggest hole

Nothing in any document says what a "sign" *is* at the output. `afficher_signes()`,
`generateur_signes()`, `_decode_tokens()` are all stubs (`_decode_tokens` literally returns
`f"sign_{i}"`). The system as specified produces **a sequence of text tokens with timings** and
stops there.

Sign language *production*, text/gloss → pose → rendered avatar or video, is a whole second
research problem (see §5.3), and it dominates both the engineering cost and the perceived quality.
Also note that gloss is a lossy intermediate: it discards the non-manual and spatial layers that
carry the grammar. Deciding this is the single highest-leverage open question in the project.

### 3.9 Latency accounting ignores compute and ASR

The modelled "lag" is only the *schedule* lag of the generation loop. Real end-to-end delay =
ASR/VAD segmentation delay (200-600 ms for a bolted-on VAD alone) + translation inference +
duration prediction + rendering + display. A model that hits δ = 0.5 s in simulation can easily be
at 2.5 s in production. Use **computation-aware** latency from the start (see §5.4).

### 3.10 Doc/code divergences

- The .docx specifies a **PID controller**; the code implements a **3-threshold state machine**.
  Not the same thing (no integral or derivative term, so no anticipation, and threshold flapping).
- The **λ temporal-decay attention formula** appears in both design docs and is **implemented
  nowhere**.
- `update_thresholds(lag, tau)` appears in the pseudocode and is never defined.
- `lsf.py` clamps `décalage = max(0, décalage)` ("never be ahead"), which throws away accumulated
  slack: you can't bank being early to absorb a later burst.
- **Two incompatible duration predictors**: an MLP over T5 hidden states (768/512-dim) in
  `Prediction optimisation Algorithm.py`, and an LSTM + MultiheadAttention over 128-dim word
  embeddings in `lsf.py`. Pick one.

## 4. Concrete code defects

Neither `.py` file executes: both interleave prose section headings (`1. Core Components`,
`2 Training Loop Implementation`, `Architecture du Prédicteur de Durée`, …) as bare top-level
statements, which are syntax errors. Treating them as design notes, the substantive bugs are:

### `Prediction optimisation Algorithm.py`

| # | Location | Issue |
|---|---|---|
| 1 | `ProactiveTrainer.train_step` | `self.model.decoder(...)` on a `T5ForConditionalGeneration` returns `BaseModelOutput`; **`.logits` does not exist** → `AttributeError`. Use `model(input_ids=…, attention_mask=…, labels=…)` or apply `lm_head` manually. |
| 2 | `ProactiveInference.process_token` | `self.model.decoder(seq)` is passed **encoder input ids** with no `encoder_hidden_states`. Wrong tensor, wrong call, plus the same `.logits` failure. |
| 3 | `compute_sync_loss` | No padding mask. Padded positions enter `cumsum` and the MSE, corrupting both. |
| 4 | `compute_total_loss` | Same: `F.mse_loss` over padded duration targets. |
| 5 | `ProactiveSynchronizer.__init__` | Stores `self.model = model` while the trainer also holds it. `synchronizer.state_dict()` and `model.state_dict()` both serialise the full T5 → **checkpoints are 2× size**, and `.to(device)` runs twice. |
| 6 | `train_step` | `torch.cuda.amp.autocast()` / `torch.cuda.amp.GradScaler()` are deprecated (`torch.amp.autocast('cuda')`, `torch.amp.GradScaler('cuda')`), and `GradScaler` is constructed unconditionally, it breaks/warns on the CPU path the config explicitly allows. |
| 7 | `train_step` | Decoder gets `sign_tokens[:, :-1]` directly; T5 needs `_shift_right` with `decoder_start_token_id`. |
| 8 | `train_step` | `history['mode_counts']` is initialised and never written. The controller is passed to the trainer and **never called** during training. |
| 9 | `ProactiveInference.process_token` | Returns `WAITING` until the buffer reaches `max_seq_len = 20` → a hard 20-token cold-start delay, in a system whose entire purpose is low latency. |
| 10 | `ProactiveInference.process_token` | `self.cumulative_duration += torch.sum(durations_pred)` sums **all 20 window positions on every step**, over a sliding window → durations are counted ~20× and `lag` diverges. |
| 11 | `apply_acceleration` | Filters French stopwords (`'et'`, `'donc'`, …) from a list produced by `_decode_tokens`, which returns `"sign_0"`, `"sign_1"`, … → **the filter can never match**. `acceleration_rate` is unused. |
| 12 | `apply_skip` | Returns `str`; `apply_acceleration` returns `List[str]`. Callers get different types depending on mode. Docstring says "2-3 key signs", implementation keeps first + last. |
| 13 | `get_mode` | Computes `tau`, discards it (see §3.4). `skip_threshold` never used. |
| 14 | file-level | `main_training_pipeline` is defined **twice**, identically; the training loop body is `pass`; `save_checkpoint` is then called on an untrained model. |
| 15 | `DurationPredictor` | Default `hidden_dim=768`, but the config passes 512 (correct for `t5-small`). Mismatch waiting to happen, derive it from `model.config.d_model`. |
| 16 | `compute_sync_loss` | `torch.max(torch.tensor(0.0, device=…), x)` allocates a tensor per call; `F.relu(x)` / `x.clamp_min(0)` is cleaner. |
| 17 | pseudocode §5b | `base_delay` is used in the algorithm and silently dropped in the implementation (`sign_time = cum_durations  # Assume starting from 0`). |

### `lsf.py`

| # | Location | Issue |
|---|---|---|
| 18 | `preparer_donnees` | **`X` is pure `np.random.randn` noise.** The features have no relationship to the targets. Any model trained on this can only learn the mean duration; every training curve produced by this script is meaningless. This is the most important defect in the file. |
| 19 | `entrainer_modele` | `return model, scaler`, where `scaler` is not a local or a parameter. It only works because `__main__` happens to bind a global of the same name. Fragile; will `NameError` if called standalone. |
| 20 | `SignMotionDetector.update` | Comment says "poignets et coudes" (wrists and elbows) but MediaPipe Pose indices 15-20 are wrists (15,16), pinkies (17,18), index fingers (19,20). Elbows are 13/14. |
| 21 | `SignMotionDetector` | Uses **normalised image coordinates**, the motion magnitude scales with how close the signer is to the camera and the frame aspect. A fixed `SEUIL_MOUVEMENT` will not transfer between videos. Normalise by shoulder width (or torso diagonal) first. |
| 22 | `SignMotionDetector` | **Conceptual:** motion-energy thresholding detects *movement episodes*, not lexical signs. Because of coarticulation, adjacent signs frequently run together with no measurable pause, so one detected episode often spans 2-5 signs. The `duree > 0.3` filter and the merge helper both push further in the wrong direction. **The "sign durations" this produces are not sign durations**, and they are the ground truth for the entire duration model. |
| 23 | video loop | `holistic.process()` on every full-resolution frame, no downscaling, no frame skipping, far slower than necessary for an offline pass. |
| 24 | `RealTimeSynchronizer` | `mettre_a_jour` **overwrites** `self.temps_restant` on each new word, discarding the countdown that `est_pret_a_afficher` was decrementing. The two methods fight each other. |
| 25 | `quantifier_modele` | `fuse_modules(model, [['fc1','relu'],['fc2','relu']])`; `self.relu` is a **single shared module** reused three times; fusing it into two different pairs is invalid. There are no `QuantStub`/`DeQuantStub`, so eager-mode static quantisation won't produce a working INT8 model. LSTM and MultiheadAttention need *dynamic* quantisation, not fbgemm static. |
| 26 | `RaspberryPiSynchronizer.__init__` | Loads `predictor_int8.pth` (a quantised state dict) into a plain float `DurationPredictor()` → key/dtype mismatch. Then `torch.jit.script` on a `MultiheadAttention` model, which is not reliably scriptable. |
| 27 | `RaspberryPiSynchronizer` | Denormalises with a hardcoded `duree * 0.5 + 0.7`, whereas the training path uses `scaler.inverse_transform`. Two different denormalisations → **wrong durations in deployment**. Same constants are duplicated a third time in the JS. |
| 28 | `_afficher_async` | `while True` with a bare `except: pass` around a 50 ms-timeout `get` → busy-spins a core forever and swallows every error including `KeyboardInterrupt`. |
| 29 | `predire_duree` | Holds `self.verrou` across the whole forward pass, serialising producer and consumer. |
| 30 | ONNX name mismatch | `exporter_onnx` uses `input_names=['sequence'] / output_names=['duration']`; `pipeline_optimisation_complet` uses `['input'] / ['output']`; the browser code reads `results.duration`. Two of the three combinations fail at runtime. |
| 31 | `pipeline_optimisation_complet` | `quantize_static(..., calibration_data_reader=None, quant_format=QuantType.QInt8)`; `quant_format` expects a `QuantFormat`, not a `QuantType`, and a `None` reader cannot calibrate. The bare `except:` hides all of it behind "quantification optionnelle ignorée". |
| 32 | `pipeline_optimisation_complet` | Writes `deployment_config.json` claiming `"formats": ["jit","onnx","quantized"]` regardless of whether quantisation actually succeeded. |
| 33 | `index.html` | Loads ONNX Runtime from a CDN, fine for a demo, but pins `1.15.1` (long superseded) and won't work offline, which matters for an accessibility device. |
| 34 | MediaPipe API | `mp.solutions.holistic` is the **legacy** solution, marked for replacement as of 1 March 2023. New work should use `mediapipe.tasks.vision.HolisticLandmarker`. |

## 5. Relevant external state of the art

Researched online; sources listed at the end.

### 5.1 Data: this is your binding constraint

The plan assumes aligned `(speech, sign, per-sign duration)` triples. For LSF specifically:

- **Mediapi-RGB**: the largest LSF corpus with translation: **86 h** (66 train / 7 val / 13 test) of
  original LSF by Deaf journalists with aligned written-French subtitles. Released with skeleton
  keypoints, sign temporal segmentation, spatio-temporal features. Available via the Ortolang
  repository for academic research. **This is almost certainly your starting point**: note that it
  ships *sign temporal segmentation*, which is exactly what your MediaPipe script is trying (badly)
  to reconstruct.
- **Mediapi-SKEL**: the earlier 2D-skeleton version of the same material with aligned subtitles.
- **Dicta-Sign-LSF-v2** (LIMSI, 2020), ~8 h of continuous LSF dialogue, richly annotated.
- **Matignon-LSF**: a large corpus of *interpreted* LSF (2024). Interpreted material is directly
  relevant to you: it shows how human interpreters actually manage décalage.

Caveats: subtitle-level alignment ≠ sign-level timing; interpreted LSF differs from native LSF; and
86 h is small next to what the T5-style pipeline in your code implicitly assumes.

### 5.2 Translation quality: the field moved to gloss-free + LLM

Gloss-based pipelines are being displaced. Current gloss-free sign→text results on PHOENIX14T sit
around **BLEU-4 of roughly 24-25** (SpaMo, then SignClip at 24.71), typically by feeding off-the-shelf
visual features into an LLM with a lightweight visual-text alignment warm-up. There is also active
2025 work criticising automatic evaluation in SLT itself, BLEU is a poor proxy for whether a Deaf
user understood.

Note the direction: most of this is sign→text. Your problem is **text/speech→sign**, which is the
harder and much less mature direction.

### 5.3 Sign language production (your missing component)

Active 2024-2026 lines of work: **SignDiff** (diffusion for ASL production), **Sign-IDD** (AAAI
2025, iconicity-disentangled diffusion, 3D-joint → 4D-bone representation), **SignLLM**,
**Neural Sign Actors** (diffusion over 4D signing avatars with an anatomically informed GNN), and
photorealistic (rather than graphical-avatar) synthesis. Recent work also explores VAE latent-pose
design and phonology-guided motion generation. There are now large pose-native multi-sign-language
corpora (e.g. SignVerse-2M).

None of these are real-time. Adding a diffusion-based renderer to a system with a 0.5 s latency
budget is not currently feasible; a **pre-recorded/pre-rendered clip dictionary with learned
blending** is the realistic near-term option, at a known cost in fluency.

### 5.4 Simultaneous translation methodology: reuse it, don't reinvent it

- **wait-k** is the standard baseline read/write policy; **SimulSLT** already applied a masked
  transformer encoder + wait-k to end-to-end simultaneous sign language translation.
- Standard latency metrics: **AP, AL, DAL (differentiable), LAAL, ATD**, plus **StreamLAAL** for
  unbounded speech, all implemented in the **SimulEval** toolkit. `DAL` in particular is a
  differentiable latency objective, i.e. prior art that overlaps directly with your `L_sync`.
- **CA\*** (2024) addresses pitfalls in *computation-aware* latency, relevant to §3.9.

**Recommendation: report AL / LAAL / DAL via SimulEval rather than a bespoke "average lag".** It
makes your results comparable and it will surface the degenerate optimum in §3.6 immediately.

### 5.5 Front-end ASR (2026)

- **Voxtral Transcribe 2** (Mistral, Feb 2026), 4B, Apache-2.0, **native streaming**, ~5.9 % avg WER
  on FLEURS, 13 languages. Best fit for a French streaming front-end today.
- **Whisper large-v3**: ~7.4 % avg WER, broader language coverage, not natively streaming;
  in practice deployed as **faster-whisper** (CTranslate2, ~4× faster) with `whisper-streaming` for
  chunked real-time.
- **NVIDIA Parakeet TDT**: fastest option (RTFx > 2000) where latency dominates accuracy.
- **End-of-turn detection built into the model** (e.g. Flux-style) removes the 200-600 ms an external
  VAD adds, which is directly relevant to your segmentation step, which is on the critical path.

### 5.6 Deaf community position: read this before building further

- **WFD + WASLI joint statement on signing avatars** cautions against avatars as a *replacement* for
  human interpreters, on grounds of linguistic quality, the impossibility of word-to-sign mapping,
  and machine translation's inability to render culturally appropriate output.
- **"Systemic Biases in Sign Language AI Research: A Deaf-Led Call to Reevaluate Research Agendas"**
  (arXiv 2403.02563), argues for Deaf leadership rather than hearing researchers setting the agenda.
- **EUD, "Sign Language in the Era of Artificial Intelligence"** (2025), current European policy
  framing.
- Legal context in France: **Law 2005-102** recognises LSF as a full language and mandates provision
  in public services, education and media; there is a documented shortage of qualified interpreters,
  worse in rural areas.

The honest positioning for MouMou is **augmentation where no interpreter is available**, in narrow,
low-stakes, high-repetition domains (transport announcements, service counters, standard
administrative flows), not general-purpose interpretation. The interpreter shortage is a real
market driver; presenting the system as an interpreter replacement is what the community objects
to, and it is also a claim the technology cannot currently support.

## 6. What I'd do next

**Fix the premises before the code.**

1. **Answer the output question first.** What renders a sign: avatar, pose sequence, video
   dictionary? Everything upstream (gloss vs. pose targets, what "duration" even means) depends on
   this, and it is currently undefined.
2. **Get real data.** Apply for **Mediapi-RGB** via Ortolang. Use its shipped sign segmentation as
   ground truth. Retire the motion-threshold script, or keep it only as a weak-supervision
   fallback validated *against* Mediapi-RGB segmentation.
3. **Re-specify the latency objective** as bounded, stable lag (2-4 s, low variance) instead of
   sub-second, and adopt **SimulEval** metrics (LAAL / DAL, computation-aware).
4. **Rebuild `L_sync` correctly:** positive-constrained duration head (softplus), duration
   prediction on the *decoder* side, `buffer_size` = pending unemitted signs, padding-masked losses,
   and the *same* τ used in training and in the controller.
5. **Sanity-check for the degenerate optimum:** train once with `β = 0` and once with `β = 0.5`; if
   mean predicted duration collapses in the second run, §3.6 is confirmed.
6. **Replace the 3-threshold state machine with the PID the design doc actually calls for**, or drop
   the PID language from the doc. Threshold state machines flap at boundaries.
7. **Implement or delete the λ decay-attention formula.** It's in both design docs and no code.
8. **Reframe ACCELERATE/SKIP** as redundancy/disfluency removal only, with an explicit compression
   indicator; never drop propositional content silently.
9. **Involve Deaf LSF users and interpreters in evaluation from the start.** BLEU on gloss will not
   tell you whether the output is comprehensible, and the current SLT literature says so explicitly.
10. **Consolidate the two duration predictors into one** and delete the dead deployment path
    (§4 items 25-32) until there is a trained model worth deploying.

## Sources

Latency & simultaneous translation
- [SimulSLT: End-to-End Simultaneous Sign Language Translation](https://www.researchgate.net/publication/355374198_SimulSLT_End-to-End_Simultaneous_Sign_Language_Translation)
- [Adaptive Policy with Wait-k Model for Simultaneous Translation (EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.293/)
- [SimulEval: An Evaluation Toolkit for Simultaneous Translation](https://www.researchgate.net/publication/347234300_SIMULEVAL_An_Evaluation_Toolkit_for_Simultaneous_Translation)
- [Thinking Slow about Latency Evaluation for Simultaneous MT (DAL)](https://arxiv.org/pdf/1906.00048)
- [Length-Adaptive Average Lagging (LAAL)](https://arxiv.org/pdf/2206.05807)
- [CA*: Addressing Evaluation Pitfalls in Computation-Aware Latency](https://arxiv.org/pdf/2410.16011)
- [Towards Online Continuous Sign Language Recognition and Translation](https://arxiv.org/pdf/2401.05336)

LSF data
- [Mediapi-RGB (HAL)](https://hal.science/hal-04494094) · [PDF](https://www.scitepress.org/Papers/2024/123726/123726.pdf)
- [MEDIAPI-SKEL](https://www.semanticscholar.org/paper/MEDIAPI-SKEL-A-2D-Skeleton-Video-Database-of-French-Bull-Braffort/ece525e16b7828e2b35d3b0f3cf199e0022d8775)
- [Dicta-Sign-LSF-v2](https://www.sign-lang.uni-hamburg.de/lr/compendium/corpus/dictasignlsfv2.html)
- [Matignon-LSF](https://aclanthology.org/2024.signlang-1.10.pdf)

Translation & production models
- [SignClip](https://arxiv.org/pdf/2509.10266) · [SpaMo (NAACL 2025)](https://aclanthology.org/2025.naacl-long.197/) · [LLMs are Good Sign Language Translators](https://arxiv.org/pdf/2404.00925)
- [A Critical Study of Automatic Evaluation in Sign Language Translation](https://arxiv.org/pdf/2510.25434)
- [SignDiff](https://signdiff.github.io/) · [Sign-IDD (AAAI 2025)](https://ojs.aaai.org/index.php/AAAI/article/view/32781) · [Neural Sign Actors](https://baltatzisv.github.io/neural-sign-actors/) · [SignVerse-2M](https://arxiv.org/pdf/2605.01720)

ASR front-end
- [Best open source STT in 2026 (benchmarks)](https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks)
- [Voxtral vs Whisper 2026](https://weesperneonflow.ai/en/blog/2026-03-31-voxtral-whisper-open-source-speech-models-comparison-2026/)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)

Deaf community, linguistics, policy
- [WFD & WASLI Statement on Signing Avatars](https://wfdeaf.org/resources/statement-on-use-of-signing-avatars/) · [PDF](https://wasli.org/wp-content/uploads/2023/07/WFD-and-WASLI-Statement-on-Avatar-FINAL-14032018-Updated-14042018-1.pdf)
- [Systemic Biases in Sign Language AI Research: A Deaf-Led Call](https://arxiv.org/pdf/2403.02563)
- [EUD, Sign Language in the Era of Artificial Intelligence (2025)](https://eud.eu/wp-content/uploads/2025/07/Sign-Language-in-the-Era-of-Artificial-Intelligence.pdf)
- [Bellugi & Fischer (1972), A comparison of sign language and spoken language](https://www.researchgate.net/publication/222508819_A_comparison_of_sign_language_and_spoken_language)
- [Ear-voice span in simultaneous interpreting](https://www.jbe-platform.com/content/journals/10.1075/intp.00116.jan)
- [Deafness in France](https://en.wikipedia.org/wiki/Deafness_in_France)

Tooling
- [MediaPipe Holistic Landmarker (current API)](https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker) · [legacy solution notice](https://github.com/google/mediapipe/blob/master/docs/solutions/holistic.md)
