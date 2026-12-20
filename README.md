# Can you trust your model outside the lab? Wrapper classification: web photos vs phone photos

DSSC5113 Final Project, Option A.

## Research question
How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?

## Hypotheses (written before the test set was evaluated)
- **H1.** The fine-tuned pretrained ResNet-18 will lose less macro-F1 on phone photos than the same architecture trained from scratch.
- **H2.** After temperature scaling fitted on validation only, the fine-tuned ResNet-18 keeps higher accuracy than the scratch ResNet-18 at the same coverage in selective prediction.

## Main comparison (fixed before the test run)
- ResNet-18 fine-tuned (lr 1e-4) vs ResNet-18 from scratch (lr 3e-4), 30 epochs, seeds 42, 43, 44.
- Metric: macro-F1 on the 400 phone photos, mean and standard deviation over seeds.
- CI: paired bootstrap over the same phone photos.
- Domain drop: validation macro-F1 minus phone macro-F1, one 95% CI; validation and phone sets are resampled independently in each bootstrap iteration.
- Everything else (EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny, OOD sets) is exploratory and reported separately.

## Classes (8)
snickers, mars, kinder_bueno, milky_way, kitkat, twix, mms, skittles.

Bounty and Nutella B-ready are **not** classes. Open Food Facts had too few usable photos of them for training, so they are used only as unknown (out-of-distribution) packages, see "OOD set" below.

## Data
### Training/validation (web)
- Source: Open Food Facts (product images, cited per row in `data/train/meta_clean_split.csv`: url, sha256, barcode group, author, license). Licenses: CC BY-SA (images), ODbL (database).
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
- Metric: share of unknown packages rejected at the validation-chosen threshold.

## Labeling rules
- One sealed, undamaged package per photo; no objects of other classes in frame.
- Label = the product on the package.
- Hard cases added deliberately: yellow Skittles (look-alike of yellow M&M's), a Snickers variant similar to mini Twix.
- No faces, plates, receipts or personal data.

### Labeled examples
| file | label | why ambiguous |
|---|---|---|
| data/test/skittles/skittles_0xx.jpg | skittles | yellow, resembles M&M's |
| data/test/snickers/snickers_0xx.jpg | snickers | resembles mini Twix |

## Models and training
- Architectures (torchvision): ResNet-18 (main pair); EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny (exploratory). Each in two modes: ImageNet-pretrained (fine-tuned) and random init (scratch). New 8-class head in all cases.
- Loss: cross-entropy with inverse-frequency class weights. Optimizer: AdamW (weight decay 1e-4), cosine schedule, 30 epochs, batch 32, input 224x224.
- Augmentation (train only): RandomResizedCrop(scale 0.6-1.0), rotation 10 deg, ColorJitter. Eval: resize 256, center crop 224.
- Checkpoint = the epoch with the best validation macro-F1.
- Learning rate chosen on validation macro-F1 (seed 42) from {1e-4, 3e-4, 1e-3}; the final runs use seeds 42, 43, 44.
- Grid-extension rule (introduced after seeing the grids of the exploratory models, validation only): if the best lr is at the upper edge and F1 grew by more than 0.02 over the previous value, try lr x3 (max 1e-2). It was triggered for EfficientNet-B0 and MobileNetV3 from scratch (3e-3 was worse); applied retrospectively to ResNet-18 it would not have changed any choice.
- Selected lr: ResNet-18 fine-tuned 1e-4, scratch 3e-4; EfficientNet-B0 1e-4 / 1e-3; MobileNetV3 3e-4 / 1e-3; ConvNeXt-Tiny 3e-4 / 1e-3.
- Early pilot runs and lr tuning runs are kept in `experiment_log.csv`; pilots are marked as trial runs and are not part of the final comparison.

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

## Reproduce
- Hardware: Google Colab, Tesla T4. Versions: torch 2.14.1, torchvision 0.29.1, scikit-learn 1.6.1, Python [see notebook cell 1].
- Seeds: 42, 43, 44 (global seed 42 for the data split).
- Run `dl_main.ipynb` top to bottom in Colab with a T4 GPU (blocks marked "do not rerun" were already executed; their results are in `experiment_log.csv` and `outputs/preds/`).
- `requirements.txt`: [TODO: pin versions]
- Inference demo: [TODO: `python predict.py path/to/photo.jpg`]
- Trained weights: [TODO: link]

## Results (phone test set, evaluated once)
[TODO after the test run]

## Negative result
[TODO]

## Limitations
- Test photos are cleaner than real shelf photos (one package, no occlusion) and partly adversarial.
- Validation is small (233 images) and the test photos come from 4 stores and one phone.
- Scratch models are unstable across seeds; some (ConvNeXt, MobileNetV3) barely train on 702 images.
- OOD check covers only two unseen brands.

## AI-use statement
[TODO at the end]
