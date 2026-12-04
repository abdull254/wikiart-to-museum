# ArtFusionNet: can it be tested fairly on this project?

Paper: "ArtFusionNet", *Scientific Reports* (2025), https://doi.org/10.1038/s41598-025-20087-6.
Status (Dec 4, 2026): code ready and tested end to end on synthetic images. **No real results yet**: the training runs need the images (`colab_data.zip` on Drive) and a GPU (`notebooks/artfusionnet.ipynb`, about 2.5 h on a T4 for 3 seeds).

## 1. What the paper gives us

| Item | In the paper | Used here |
|---|---|---|
| Inputs | Image only, 224 x 224 | Same (our 256 px squares resized to 224, as for ResNet-50) |
| CNN branch | ResNet-50 with dilated convolutions + pyramid pooling module (PPM) | Same; ImageNet weights |
| Which stages are dilated | Not stated | layer4 (output stride 16); layers 3-4 (stride 8) as an option |
| Tokens | 1x1 conv, P x P patches, positional encoding | Same; 196 tokens, learnable positions |
| Transformer size (layers, heads, width, P) | Not stated | 4 layers, 8 heads, width 512 |
| Fusion (AFM) | Channel-attention weight over the two branches + learnable scale weights | Same idea (SE-style softmax over branches; 5 scales = map + 4 PPM bins) |
| Head | 2 FC layers, dropout 0.3 | Same |
| Loss | Cross-entropy + label smoothing (contrastive / multi-task losses described, use unclear) | Cross-entropy + label smoothing 0.1 + class weights (baseline loss) |
| Optimizer, LR | AdamW, cosine schedule, best lr 1e-4 | AdamW, lr 1e-4; one-cycle (baseline) or cosine (`--paper-recipe`) |
| Batch size | 64 in one section, 32 "best" in another | 64 (baseline) |
| Epochs | Not stated (early stopping) | 12, best epoch on WikiArt val (baseline) |
| Augmentation | Rotation +-15 or +-30, H + V flips, crop 0.8-1.0, colour/contrast | Baseline augmentation by default; paper's with `--paper-recipe` |
| Code | MATLAB, Zenodo 10.5281/zenodo.16906622 (26 kB) | Not used: could not be downloaded from this workspace. PyTorch re-implementation from the text |

Size and compute (measured): **45.3 M parameters, 9.3 GMACs per image** (ResNet-50: 23.5 M, 4.1 GMACs), so about 2.3x the training time. Stride 8: 46.3 M, 23.6 GMACs.

## 2. Is it compatible with our data?

Yes. ArtFusionNet is an image-only classifier with a K-way softmax, so it trains on our six-style WikiArt train split and scores the existing Met and Rijksmuseum test sets with no data changes. Nothing in the paper needs extra labels, text or metadata.

Kept fixed (checked by code, the run stops if any differs):
- `data/final/wikiart_split.csv` (artist-disjoint, SHA-256 `d5bb835c8cd9526a`), train / val / test boundaries
- `data/final/museum_test.csv` (Met 937, Rijks 3,092), labels and seen / unseen groups
- removed-overlap list (`museum_wikiart_overlap.csv`); the comparison script asserts none is scored
- six classes; identical test paintings and labels to the ResNet-50 baseline

Museum labels are never used for training, tuning, early stopping or picking a recipe. If both recipes are run, the one reported is chosen on **WikiArt val** only.

## 3. Limitations to state in the paper

1. **Reported accuracy does not carry over.** The paper's 92-99% comes from random 70/15/15 stratified splits; artist-disjoint splits are not mentioned. Random splits put the same painters in train and test, which inflates style accuracy (our own seen-artist boost is about +12 points at the Met). Expect our numbers to be far lower.
2. **Unspecified details.** Transformer size, patch size, dilated stages, epochs and the final loss are not given, so this is a re-implementation, not a reproduction. The MATLAB code was not checked.
3. **Scale dependence.** The authors note smaller gains on small data (Painting-91). Our training set is 18,501 images, and the new Transformer and fusion layers start from random weights.
4. **Paper recipe and paintings.** Vertical flips and rotation create images that never occur in museum scans; colour jitter did not help us before. That is why the default run uses the baseline recipe (it isolates the architecture).
5. **ImageNet only.** Like ResNet-50 (and unlike CLIP / SigLIP), it has no web-scale pretraining, so it keeps the "cleanest transfer test" property, but it competes with the 68-72% probes from a much lower start.
6. **Compute.** About 2.3x ResNet-50 per seed. Three seeds are feasible on a free Colab T4 (with resume after disconnects).

## 4. How to run and compare

1. Commit `src/artfusionnet.py`, the `src/train.py` / `src/evaluate.py` changes, `src/compare_artfusionnet.py` and `notebooks/artfusionnet.ipynb`.
2. In Colab: open `notebooks/artfusionnet.ipynb`, T4 GPU, Run all. Runs go to `MyDrive/.../wikiart_runs/artfusionnet/`.
3. The last cell runs `src/compare_artfusionnet.py` and writes `results/artfusionnet/artfusionnet_{summary,per_style_recall,paired}.csv` and `artfusionnet_report.txt`: balanced accuracy, macro-F1 and per-style recall for WikiArt test, the Met and the Rijksmuseum (all and unseen painters), mean +- SD over 3 seeds, painter-level bootstrap CIs, and ArtFusionNet minus ResNet-50 (and minus CLIP probe) with a painter-level paired bootstrap.
4. Claim an improvement only where the paired 95% CI is above zero, on unseen painters.

The comparison script was checked on the committed grayscale-augmentation runs: it reproduces the README's grayscale-aug table (+0.5 / +1.4 / +1.9 points; same seed SDs and paired CIs within 0.2 points).
