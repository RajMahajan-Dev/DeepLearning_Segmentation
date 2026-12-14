# Surface Anomaly Segmentation

Segmenting four industrial surface defect types (`defect_a` to `defect_d`) on
128x800 surface images, with a live demo anyone can test in the browser.

**Live demo:** https://huggingface.co/spaces/RajKing2151/DeepLearning_Segmentation

Upload a surface image and the model paints each defect type in its own
colour, with a per-defect verdict, classifier probability and mask coverage.

## Problem

The Kaggle industrial surface defect competition provides 11,393 training
images and 3,000 test images. Each image can contain up to four defect types,
and the data is heavily imbalanced: 38,371 of 45,572 annotation rows have an
empty mask and 5,516 images are completely clean. A model that predicts
nothing still scores 0.30 under the official metric
(0.7 x foreground Dice + 0.2 x false-positive score + 0.1 x empty accuracy),
so the real work is finding small defects without painting clean surfaces.

## Approach

Three approaches were trained and compared on common metrics:

| Approach | Design | Result |
|---|---|---|
| Scratch baseline | SimpleUNet built from scratch, 2-level U-Net, 117,092 parameters, BCE + Dice | Validation official score 0.3684 |
| Pretrained model | EfficientNet-B3 U-Net with a classifier head and a 2x upscale wrapper, EMA weights, flip test-time augmentation, per-defect threshold tuning | Out-of-fold official score 0.7516, Kaggle leaderboard 0.69 |
| Ensemble | Average of pretrained and scratch probability maps | Scored below the pretrained model alone, so the final submission uses the pretrained model |

Key design choices in the deployed model:

- **2x upscale wrapper:** the network runs at 256x1600 and the mask is pooled
  back to 128x800, which helps the smallest defect type (mean mask area about
  19 pixels).
- **Classifier head:** a per-defect presence probability gates the mask, so
  clean images stay clean instead of collecting false-positive pixels.
- **Per-defect post-processing:** probability threshold, minimum component
  area and classifier gate tuned separately for each defect type on
  out-of-fold predictions (`params_v2.json`), including a peak-component
  fallback for `defect_a`.
- **Stratified folds** by defect combination, so rare combinations appear in
  every validation fold.

Per-defect out-of-fold official scores after tuning: `defect_a` 0.6305,
`defect_b` 0.6105, `defect_c` 0.7566, `defect_d` 0.8356.

## Run the demo locally

```bash
pip install -r requirements.txt gradio
# place the trained weights next to app.py (v2_fold0.pt)
python app.py
```

The app loads every `v2_fold*.pt` file it finds and averages them. If
`scratch_unet3_best.pt` is present, a model selector appears so the scratch
baseline can be compared side by side. The `examples/` folder holds sample surface images that show up in the
demo as one-click examples, so visitors can test the model without
uploading anything.

## Repository structure

- `app.py` - Gradio demo: model definition, inference, thresholding, rendering
- `requirements.txt` - CPU-only dependencies
- `params_v2.json` - tuned per-defect thresholds
- `examples/` - sample surface images for one-click testing in the demo
- Model weights live in the Hugging Face Space, not in this repository

## Links

- Live demo: https://huggingface.co/spaces/RajKing2151/DeepLearning_Segmentation
- Kaggle notebook: https://www.kaggle.com/code/rajshyammahajan/dl-23f1001305-notebook-t32026
- Experiment tracking (Weights & Biases): https://forge.coreweave.com/wandb/rajmahajan-indian-institute-of-technology-madras/SurfaceGaurdAI1
- Portfolio: https://rajportfolio.framer.ai/

Built by Raj Mahajan.
