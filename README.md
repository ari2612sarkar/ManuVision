# 🪶 TalapatraAI — Palm Leaf Manuscript Research System

A complete, trainable, deployable system for the four **VT Lab palm-leaf
manuscript problem statements**, wrapped in a conversational web UI:

| # | Task | Model | Output |
|---|------|-------|--------|
| 1 | **Denoising** | U-Net (ink-mask head) | Clean text layer extracted from a degraded leaf |
| 2 | **Line segmentation** | Two-headed U-Net (text + line-core bands) | Each text line outlined as an instance |
| 3 | **Transcription** | CRNN (CNN + BiLSTM) trained with CTC — *no off-the-shelf OCR* | Devanagari → IAST romanisation (`vāsudevādimantranirūpaṇaṃ…`) |
| 4 | **Damage detection** | 4-class U-Net | Pixel map of holes / stains / cracks + condition rating |

All four are served by **one chatbot**: upload a manuscript, then just say
*"clean this"*, *"segment the lines"*, *"what does it say?"* or
*"how damaged is it?"*.

---

## The core idea: a synthetic manuscript engine

Real palm-leaf datasets with pixel-accurate ground truth are scarce, so this
project *generates* them ([src/manuscript/synth](src/manuscript/synth)):

1. **Procedural leaf textures** — ochre base, horizontal fibre striations,
   segment seams, vignettes, binding holes ([leaf_texture.py](src/manuscript/synth/leaf_texture.py)).
2. **Correctly-shaped Devanagari** — HarfBuzz shaping + FreeType rasterising
   (conjuncts and pre-base matras render properly; plain Pillow gets these
   wrong) using a Sanskrit corpus drawn from the Bhagavad Gita
   ([shaping.py](src/manuscript/synth/shaping.py), [corpus.py](src/manuscript/synth/corpus.py)).
3. **Rule-based Devanagari→IAST transliteration** for free labels
   ([transliterate.py](src/manuscript/synth/transliterate.py)).
4. **Simulated ageing & damage** — ink fade, blur, stains, insect holes,
   edge bites, fibre cracks — every damaged pixel recorded into a class mask
   ([degrade.py](src/manuscript/synth/degrade.py)).

One generation pass yields **paired supervision for all four tasks at once**
— pixel-perfect and infinitely scalable. Real data (Sharada Bhagavadgita
pages from archive.org, DIBCO, AMADI LontarSet) can be added for
fine-tuning via [scripts/download_datasets.py](scripts/download_datasets.py).

## Quick start

```powershell
pip install -r requirements.txt

# 1. generate the synthetic dataset (600 train / 60 val leaves, ~60k word crops)
python scripts/generate_data.py

# 2. train all four models (~1 h on a GTX 1650; CPU works but is slow)
python scripts/train_all.py            # add --quick for a 2-epoch smoke test

# 3. launch the chatbot
$env:PYTHONPATH = "src"
uvicorn app.server:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

No browser needed? Use the CLI:

```powershell
python scripts/analyze.py data/samples/reference_palmleaf.png --task all
```

## The chatbot

* Upload via drag-&-drop, paste, or the 🖼️ button — or press **✨ Try a sample**.
* Quick-action chips: 🧹 Denoise · 📏 Segment lines · 📜 Transcribe ·
  🔍 Damage report · 📋 Full analysis.
* Sessions remember your image, so follow-ups like *"now check for damage"*
  just work.
* It also answers domain questions — *"what are palm leaf manuscripts?"*,
  *"which scripts do you support?"*, *"how does the transcription model work?"*.

## Architecture

```
app/static (chat UI)  ──►  FastAPI (app/server.py)
                              │
                        ManuscriptBot (app/chatbot.py)
                        intent routing + knowledge base + sessions
                              │
                    ManuscriptPipeline (src/manuscript/infer)
                  ┌─────────┬──────────┬───────────┬─────────┐
              U-Net      U-Net 2-head   CRNN+CTC    U-Net 4-class
             denoise      line seg     transcribe     damage
                  └─────────┴──────────┴───────────┴─────────┘
                       trained on src/manuscript/synth
```

* Training details: AMP on CUDA, AdamW + cosine schedule, BCE+Dice for
  masks, weighted CE for damage classes, CTC for transcription with
  character-error-rate model selection. Checkpoints land in `models/`.
* Line instances at inference: connected components over the predicted core
  bands → every text pixel is assigned to the vertically-nearest core →
  coloured contours per line.
* Whole-leaf transcription: line segmentation first, then the CRNN reads
  each line crop (it was trained on word *and* multi-word fragments so it
  knows the space character).

## Deployment

```bash
docker build -t talapatra .
docker run -p 8000:8000 talapatra
```

The image is CPU-only (runs anywhere); for GPU serving swap the base image
for `nvidia/cuda` and install the matching torch build.

## Repository layout

```
src/manuscript/synth/      synthetic data engine (textures, shaping, damage)
src/manuscript/models/     UNet, CRNN
src/manuscript/train/      per-task training scripts + shared loop
src/manuscript/infer/      unified inference pipeline
app/                       FastAPI server, chatbot, static chat UI
scripts/                   generate_data, train_all, analyze, download_datasets
data/synthetic/            generated dataset (leaves + word crops)
data/raw/                  downloaded real datasets (Sharada pages, DIBCO…)
data/samples/              demo images for the “Try a sample” button
models/                    trained checkpoints (*.pt)
docs/                      problem statement + reference images
```

## Honest limitations

* Transcription is trained purely on synthetic Nirmala-UI-rendered
  Devanagari; on real handwritten leaves it degrades — the problem statement
  itself calls this "purely experimental". Fine-tuning on labelled real
  lines is the intended path (hooks already in `download_datasets.py`).
* Damage classes reflect the synthetic damage model; exotic degradations
  (mould textures, lamination glare) need real annotated examples.
* The chatbot NLU is rule-based by design (offline, fast, predictable); it
  can be swapped for an LLM endpoint without touching the pipeline.
