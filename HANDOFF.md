# Handoff Notes — Fruit Classification Mini Project (ET0732)

Read this before you touch the notebook. It explains what was wrong, what got fixed,
and what's still left to do before Sunday midnight.

## What was actually wrong

The last progress update said InceptionV3 hit 95.71%, MobileNetV2 hit 98.57%, and the
Custom CNN hit 100% — with the note that the kernel got restarted so the training
history/graphs were lost. When I actually read the saved notebook file, the real
picture was different:

1. **No models were ever in the repo.** `models/*.keras` is in `.gitignore`, so
   "saved as `models/inceptionv3_fruit.keras`" only ever meant *saved on that one
   laptop*. Nobody else could pull the repo and get those files.
2. **The notebook was broken, not just missing graphs.** Reading the saved cell
   outputs directly:
   - InceptionV3's real test accuracy was **92.86%**, not 95.71%.
   - MobileNetV2's training run cut off mid-epoch 5 — the evaluate/save cells
     never ran, so 98.57% wasn't backed by anything in the file.
   - The Custom CNN cell literally has `NameError: train_generator is not defined`
     as its output. It never trained. The "100% accuracy" wasn't real.

None of this was anyone's fault exactly — restarting a kernel after training and
then running cells out of order is an easy mistake. But it meant three of the
required deliverables (working custom CNN, confusion matrices, model comparison)
didn't actually exist yet.

## What I did about it

- Rewrote the notebook so every cell runs top-to-bottom in one clean kernel session
  (no more "run cells 23-29 after a restart and hope `train_generator` still
  exists"). It's fully re-executed and committed with real outputs — 47 cells,
  zero errors.
- Fixed the Custom CNN, which needed two rounds of actual debugging, not just
  "add more epochs":
  - **Attempt 1** (Flatten + BatchNorm): severely overfit. `Flatten()` on the
    224×224 conv output feeds ~86,528 values into a `Dense(128)` layer — about
    11 million parameters for only 318 training images. Train accuracy hit 97%,
    validation stayed at 33–55%. Test accuracy: 42.86%.
  - **Attempt 2** (GlobalAveragePooling2D + BatchNorm): worse — validation
    accuracy went *flat* at exactly 32.8% every epoch, meaning the model
    collapsed to predicting one constant class. Root cause: BatchNorm's running
    statistics are unreliable when you only have ~10 batches per epoch and stop
    training after a handful of epochs.
  - **Attempt 3** (final, working): GlobalAveragePooling2D, **no BatchNorm**,
    a 4th conv block for more capacity, `Dense(64)` + `Dropout(0.3)` head,
    EarlyStopping on validation loss. Result: **95.71% test accuracy**, clean
    precision/recall on all 3 classes, smooth (non-collapsed) learning curve.
- Added confusion matrices, classification reports (precision/recall/F1), and a
  model comparison table + bar charts for all three models — none of this
  existed before.
- Added training-time tracking so the comparison table has real numbers, not
  just accuracy.
- Built `fruit_app.py` — a Streamlit app with both a live camera tab
  (`st.camera_input`, good for the "real-time image recognition" live-demo
  requirement) and a file-upload tab. It loads the best model and shows a
  confidence bar chart per class. Smoke-tested against real test images from
  all 3 classes — correct predictions with high confidence.
- Added `requirements.txt` with the exact package versions used.

## Real final results (honest, reproducible — just re-run the notebook)

| Model | Test Accuracy | Test Loss | Training Time | Params |
|---|---|---|---|---|
| **MobileNetV2** ⭐ best | **98.57%** | 0.0146 | 182s | 2.6M |
| Custom CNN | 95.71% | 0.069 | 919s | 249K |
| InceptionV3 | 92.86% | 0.156 | 703s | 22.9M |

`fruit_app.py` is wired to MobileNetV2 since it's the clear winner (best accuracy,
lowest loss, *and* fastest to train — makes for a good "why we picked it" point in
the presentation).

## Where everything is

- Branch: `agent/publish-fruit-dataset` (this is **not** merged into `main` yet —
  `main` still has the old broken notebook and no dataset). Someone should decide
  whether to merge before final submission.
- `fruit_classification.ipynb` — the fixed, fully-executed notebook.
- `fruit_app.py` — the Streamlit app.
- `requirements.txt` — pinned dependency versions.
- `models/class_indices.json`, `models/model_comparison.csv`,
  `models/history_*.json` — small result artifacts, committed.
- `models/*.keras` — **not committed** (InceptionV3 alone is ~100MB, no Git LFS
  set up, GitHub would reject/choke on it). Run the notebook locally to
  regenerate them — takes about 15-20 min total on a CPU-only machine, faster
  with a GPU.

## What's still left before Sunday midnight (2 Aug 2026)

1. **Decide on `main`** — merge this branch in, or submit straight from
   `agent/publish-fruit-dataset`.
2. **Academic Integrity Declaration Form** — needs actual signatures from
   everyone in the group. Can't be automated.
3. **Presentation slides** — not built yet. Should cover: dataset (455 images,
   70/15/15 split, why augmentation was needed), the three models and their
   real numbers above, and — this is a good one for Q&A — the overfitting
   story on the Custom CNN (what went wrong twice, what fixed it). That's
   exactly the "techniques used to improve model performance and prevent
   overfitting" the rubric asks for, and it's a much stronger answer than "it
   just worked."
4. **Video presentation** (MS Teams, 5 min/student) — on the team.
5. **Run the notebook locally once** to regenerate the actual `.keras` files
   before the "Real-Time Image Recognition (live testing on the spot)" demo —
   `fruit_app.py` needs `models/mobilenetv2_fruit.keras` to exist on whichever
   laptop is used for the live demo.
6. **Zip and rename for submission**:
   - `Program_<names>.zip` — declaration form, slides, `fruit_classification.ipynb`, `requirements.txt`
   - `Dataset_<names>.zip` — `dataset_raw/` and/or `dataset_split/`
   - Video as `<names>.mp4`

## If you want to sanity-check any of this yourself

```
git pull origin agent/publish-fruit-dataset
pip install -r requirements.txt
jupyter notebook fruit_classification.ipynb   # re-run All Cells, ~15-20 min
streamlit run fruit_app.py                     # after models/*.keras exist
```
