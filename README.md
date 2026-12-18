# Can you trust your model outside the lab? Wrapper classification: web photos vs phone photos

## Research question
How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?

## Hypothesis (written before experiments)
The fine-tuned pretrained ResNet-18 will lose less macro-F1 on phone photos than the same architecture trained from scratch.
# Deep Learning: Final Project
## Classes (8)
snickers, mars, kinder_bueno, milky_way, kitkat, twix, mms, skittles.
Bounty and other candidates (kinder_delice, nutella_b-ready, etc.) were dropped: Open Food Facts had too few usable photos for train/validation.

## Data
### Training/validation (web)
- Source: Open Food Facts (product images, cited per row in meta_clean_split.csv: url, sha256, barcode group).
- Wikimedia was tried but not used.
- Manual review removed bad photos. Exact duplicates removed by sha256.
- Split: by barcode group within each class, seed 42, ~25% groups to validation, so photos of one product never appear in both splits.
- Train / val: 702 / 233 images. Class imbalance: kinder_bueno 45 train vs skittles 111.

### Test (own phone photos)
- 400 photos, 50 per class, iPhone 13 Pro, 4 stores: Magnum (TSUM), Yubileiny, Redfish, ZaBeerai.
- Resized to max 1600 px, EXIF/GPS removed; originals with metadata kept offline.
- Committed before any training.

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

## Reproduce
[TODO: pinned requirements, Colab GPU, commands, seeds]

## Results
[TODO after experiments]

## Limitations
Test photos are cleaner than real shelf photos (one package, no occlusion) and partly adversarial.
