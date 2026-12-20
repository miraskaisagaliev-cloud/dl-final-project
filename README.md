# Can you trust your model outside the lab? Wrapper classification: web photos vs phone photos

DSSC5113 Final Project, Option A.

## Research question
How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?

## Hypotheses (written before the test set was evaluated)
- **H1.** The fine-tuned pretrained ResNet-18 will lose less macro-F1 on phone photos than the same architecture trained from scratch.
- **H2.** After temperature scaling fitted on validation only, the fine-tuned ResNet-18 keeps higher accuracy than the scratch ResNet-18 at the same coverage in selective prediction.

## Main comparison (fixed before the test run)
- ResNet-18 fine-tuned (lr 1e-4) vs ResNet-18 from scratch (lr 3e-4), 30 epochs, seeds 42, 43, 44.
- Metric: macro-F1 on the 400 phone photos, mean and standard deviation over seeds (sample std, ddof=1).
- CI: paired bootstrap over the same phone photos.
- Domain drop: validation macro-F1 minus phone macro-F1, one 95% CI; validation and phone sets are resampled independently in each bootstrap iteration.
- Everything else (EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny, OOD sets) is exploratory and reported separately.

## Repository layout
- `data/` : training/validation metadata and images (`data/train/`), own phone test set (`data/test/`), unknown packages (`data/ood/`).
- `predictions/` : saved logits of every model and seed on validation, phone test and OOD photos (CSV).
- `results/` : experiment log, tables, figures, error list, files recomputed by `reproduce.ipynb`.
- `configs/` : final learning rates and training configuration. `requirements.txt`, `environment.json` : environment.
- `dl_main.ipynb` : training and evaluation code. `reproduce.ipynb` : recomputes the numbers of this README. `demo.ipynb`, `demo.py` : inference demo.

## Classes (8)
snickers, mars, kinder_bueno, milky_way, kitkat, twix, mms, skittles.

Bounty and Nutella B-ready are **not** classes. Open Food Facts had too few usable photos of them for training, so they are used only as unknown (out-of-distribution) packages, see "OOD set" below.

## Data
### Training/validation (web)
- Source: Open Food Facts (product images, cited per row in `data/train/meta_clean_split.csv`: url, sha256, barcode group, author, license). Licenses: CC BY-SA (images), ODbL (database).
- Pretrained weights: torchvision ImageNet-1k weights (ResNet-18, EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny).
- Wikimedia was tried but not used.
- Manual review removed bad photos. Exact duplicates removed by sha256.
- Split: by barcode group within each class, seed 42, ~25% of groups to validation, so photos of one product never appear in both splits.
- Train / val: 702 / 233 images. Class imbalance: kinder_bueno 45 train vs skittles 111; a class-weighted loss is used.

### Test (own phone photos)
- 400 photos, 50 per class, iPhone 13 Pro, 4 stores: Magnum (TSUM), Yubileiny, Redfish, ZaBeerai.
- Resized to max 1600 px, EXIF/GPS removed; originals with metadata are kept offline.
- Committed before any training.

### OOD set (unknown packages, exploratory)
- `data/ood/bounty/` (35 phone photos) and `data/ood/nutella_bready/` (20 phone photos). Manifest files list path, brand and date.
- Bounty was committed before training. Nutella B-ready was added after training but before any model was run on it; models never saw it and no threshold was chosen on it.
- Metric: share of unknown packages accepted (confidence above the validation-chosen threshold); lower is better.

## Labeling rules
- One sealed, undamaged package per photo; no objects of other classes in frame.
- Label = the product on the package. Ambiguous cases are decided by the product name printed on the package, not by color or shape.
- Hard cases added deliberately: yellow Skittles (look-alike of yellow M&M's), a Snickers variant similar to mini Twix.
- No faces, plates, receipts or personal data.

### Labeled examples
| file | label | why ambiguous |
|---|---|---|
| data/test/skittles/skittles_036.jpg | skittles | yellow, resembles M&M's |
| data/test/snickers/snickers_047.jpg | snickers | resembles mini Twix |

## Models and training
- Architectures (torchvision): ResNet-18 (main pair); EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny (exploratory). Each in two modes: ImageNet-pretrained (fine-tuned) and random init (scratch). New 8-class head in all cases.
- Loss: cross-entropy with inverse-frequency class weights. Optimizer: AdamW (weight decay 1e-4), cosine schedule, 30 epochs, batch 32, input 224x224.
- Augmentation (train only): RandomResizedCrop(scale 0.6-1.0), rotation 10 deg, ColorJitter. Eval: resize 256, center crop 224.
- Checkpoint = the epoch with the best validation macro-F1.
- Learning rate chosen on validation macro-F1 (seed 42) from {1e-4, 3e-4, 1e-3}; the final runs use seeds 42, 43, 44.
- Grid-extension rule (introduced after seeing the grids of the exploratory models, validation only): if the best lr is at the upper edge and F1 grew by more than 0.02 over the previous value, try lr x3 (max 1e-2). It was triggered for EfficientNet-B0 and MobileNetV3 from scratch (3e-3 was worse); applied retrospectively to ResNet-18 it would not have changed any choice.
- Selected lr: ResNet-18 fine-tuned 1e-4, scratch 3e-4; EfficientNet-B0 1e-4 / 1e-3; MobileNetV3 3e-4 / 1e-3; ConvNeXt-Tiny 3e-4 / 1e-3.
- Early pilot runs and lr tuning runs are kept in `results/experiment_log.csv`; pilots are marked as trial runs and are not part of the final comparison.

## Calibration and selective prediction (validation only)
- Temperature T fitted by NLL on validation logits of each model and seed. ECE (15 bins) before and after.
- Abstention threshold: the smallest confidence (after temperature scaling) for which accuracy on accepted validation images is at least 0.99.
- Test: apply the frozen T and threshold, report ECE, coverage and accuracy on accepted photos.

## Validation results (3 seeds, macro-F1, mean ± std)
| Model | Fine-tuned | Scratch |
|---|---|---|
| ResNet-18 | 0.9732 ± 0.0023 | 0.9154 ± 0.0059 |
| EfficientNet-B0 | 0.9805 ± 0.0056 | 0.8659 ± 0.0445 |
| MobileNetV3-Large | 0.9765 ± 0.0076 | 0.7401 ± 0.0337 |
| ConvNeXt-Tiny | 0.9805 ± 0.0034 | 0.6205 ± 0.0278 |

The validation set has 233 images, so one error changes macro-F1 by about 0.004. Same-seed runs on a GPU are not bit-identical (e.g. EfficientNet-B0 scratch seed 42 gave 0.8814 in the lr grid and 0.9168 in the final run).

## Results (phone test set, 400 photos, evaluated once)
Macro-F1, mean ± std over seeds 42, 43, 44. Domain drop = validation minus phone macro-F1, 95% CI from a bootstrap that resamples validation and phone sets independently (2000 iterations).

| Model | Validation | Phone | Drop [95% CI] |
|---|---|---|---|
| ResNet-18 fine-tuned | 0.973 ± 0.002 | 0.888 ± 0.022 | 0.085 [0.053; 0.118] |
| ResNet-18 scratch | 0.915 ± 0.006 | 0.757 ± 0.073 | 0.159 [0.109; 0.208] |
| EfficientNet-B0 fine-tuned | 0.981 ± 0.006 | 0.908 ± 0.019 | 0.073 [0.045; 0.103] |
| EfficientNet-B0 scratch | 0.866 ± 0.045 | 0.737 ± 0.045 | 0.129 [0.081; 0.176] |
| MobileNetV3 fine-tuned | 0.977 ± 0.008 | 0.898 ± 0.041 | 0.078 [0.049; 0.107] |
| MobileNetV3 scratch | 0.740 ± 0.034 | 0.603 ± 0.037 | 0.137 [0.069; 0.193] |
| ConvNeXt-T fine-tuned | 0.981 ± 0.003 | 0.987 ± 0.008 | -0.006 [-0.023; 0.010] |
| ConvNeXt-T scratch | 0.621 ± 0.028 | 0.302 ± 0.029 | 0.319 [0.249; 0.383] |

**Main comparison (H1).** On the same 400 phone photos, ResNet-18 fine-tuned beats scratch by +0.132 macro-F1 (95% paired bootstrap CI [+0.101; +0.164]). Fine-tuned loses 0.085 from validation to phone, scratch loses 0.159. H1 is supported. The fine-tuned model is better for all four architectures (differences +0.171, +0.297, +0.687 for EfficientNet-B0, MobileNetV3, ConvNeXt-T; all CIs exclude 0). ConvNeXt-T fine-tuned shows no measurable drop.

### Calibration (ECE, 15 bins, T fitted on validation only; mean over seeds)
| ResNet-18 | Val before | Val after | Phone before | Phone after |
|---|---|---|---|---|
| fine-tuned | 0.0244 | 0.0187 | 0.0474 | 0.0567 |
| scratch | 0.0452 | 0.0421 | 0.0848 | 0.0689 |

Temperature scaling helps on validation, where T was fitted, but not consistently on phone photos: for fine-tuned ResNet-18 phone ECE rises. Accuracy and macro-F1 do not change with T. Other architectures: `results/reproduced_calibration.csv`.

### Selective prediction (phone, validation-chosen threshold, mean over seeds)
| ResNet-18 | Mean threshold | Coverage | Accuracy on accepted | Accuracy without abstention |
|---|---|---|---|---|
| fine-tuned | 0.70 | 0.910 | 0.931 | 0.893 |
| scratch | 0.92 | 0.422 | 0.974 | 0.757 |

Coverage-accuracy curves are in `results/figures/`.

**H2 (partly supported).** Without abstention (coverage 1.0) the fine-tuned model is far more accurate (0.893 vs 0.757). At the thresholds chosen on validation the two models work at very different operating points: fine-tuned keeps 91% of the photos at 0.931 accuracy, scratch keeps only 42% at 0.974. So the scratch model reaches a higher accuracy on accepted photos only by rejecting most of the test set. A comparison at identical coverage is read from the coverage-accuracy figure and is not tabulated here.

The 0.99 accuracy target used to pick the threshold on validation is not reached on phone photos (0.931 for fine-tuned), so the threshold gives less protection under shift than it promises.

### OOD check (unknown packages accepted at the validation-chosen threshold; mean ± std over seeds)
| ResNet-18 | Bounty (35) | Nutella B-ready (20) |
|---|---|---|
| fine-tuned | 0.38 ± 0.27 | 0.38 ± 0.23 |
| scratch | 0.01 ± 0.02 | 0.03 ± 0.03 |

The scratch model rejects most unknown packages mainly because it is rarely confident at all (phone coverage 0.42), not because it recognises them as unknown. With 55 photos and large seed spread, treat this as an observation, not an estimate.

### Failure analysis
Gallery of errors grouped by cause: `results/figures/gallery_page_1`, `gallery_page_2`, `gallery_page_3`; list of errors `results/errors_resnet18_ft_seed42.csv`; Grad-CAM of errors `results/figures/fig7_gradcam_errors`.

## Negative result
Confidence-based abstention helps on known classes but does not protect against unknown packages, and temperature scaling does not transfer reliably to phone photos.
1. Temperature fitted on validation does not transfer to phone photos: for ResNet-18 fine-tuned the phone ECE goes from 0.0474 to 0.0567 after scaling (scratch improves from 0.0848 to 0.0689, but the sign is not stable across models, see `results/reproduced_calibration.csv`).
2. The threshold lets many unknown packages through: fine-tuned ResNet-18 accepts about 38% of Bounty and Nutella photos with confidence above the threshold; ConvNeXt-T fine-tuned (best accuracy) accepts 47% of Bounty photos.
3. Scratch training of ConvNeXt-T fails: validation 0.62, phone 0.30, and its threshold (0.91) is never reached, so it abstains on every phone photo.

Likely reason: max-softmax confidence does not measure distance from the training classes, and a temperature fitted on web images reflects web-image difficulty, not phone-photo difficulty.

## Reproduce
- Hardware: Google Colab, Tesla T4. Exact package versions: `requirements.txt` and `environment.json`. Seeds: 42, 43, 44 (global seed 42 for the data split).
- **Numbers in this README** (no GPU, about 1 minute): open `reproduce.ipynb` in Colab and run all cells. It reads `predictions/*.csv` and recomputes macro-F1, domain drop with paired bootstrap CI (2000 iterations, seed 0), ECE before/after temperature scaling, coverage and selective accuracy, and the OOD check. Outputs are saved to `results/reproduced_*.csv`.
- **Inference demo:** open `demo.ipynb` in Colab and run all cells (it mounts Google Drive and expects the weights there), or run `python demo.py path/to/photo.jpg` locally (without arguments it starts a Gradio UI). Outside the author's Drive: download `finetune_seed42_lr0.0001.pt` from the weights folder below and save it as `weights/resnet18_finetune_seed42.pt`.
- **Training:** `dl_main.ipynb`. Blocks marked "do not rerun" were already executed; their results are in `results/experiment_log.csv` and `predictions/`. GPU runs with the same seed are not bit-identical (see above).
- Trained weights (64 checkpoints, all models and seeds): [Google Drive folder](https://drive.google.com/drive/folders/1GclVcModdj-JoB1_eyEXOmbBOJB6DyLz?usp=drive_link). The demo uses `finetune_seed42_lr0.0001.pt` (ResNet-18 fine-tuned, seed 42).
- Experiment log of all runs, including trials and lr-grid runs: `results/experiment_log.csv`.

## Limitations
- Test photos are cleaner than real shelf photos (one package, no occlusion) and partly adversarial.
- Validation is small (233 images) and the test photos come from 4 stores and one phone.
- Bootstrap resamples photos, not stores or seeds; photos from one store are correlated, so the CIs are likely somewhat optimistic.
- Scratch models are unstable across seeds; some (ConvNeXt, MobileNetV3) barely train on 702 images.
- OOD check covers only two unseen brands.

## AI-use statement
I used a chat-based AI assistant (Perplexity) to explain concepts, debug code, suggest code snippets, I did not use coding agents or any tool that edits the repository. All code was run by me in Colab, every number in this README was recomputed from the saved predictions (`reproduce.ipynb`), and I verified the AI output and understand every line I submit.
