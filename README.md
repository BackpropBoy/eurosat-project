# EuroSAT land-cover classification: bands, augmentation and model size

I trained CNNs to classify Sentinel-2 satellite images from EuroSAT into 10 land-cover classes. I asked three questions, one experiment each:

1. Does data augmentation help, for a small CNN trained from scratch and for a pretrained ResNet-18?
2. Do more spectral bands help: RGB (3 bands) vs RGB + near-infrared (4) vs all 13 bands?
3. Does a bigger CNN change the band result?

Every setting was trained with 3 seeds (42, 43, 44). I report mean ± std, and I only call one setting better than another when the gap is bigger than the spread across seeds.

This README goes through the project in the order I did it.

## In short (test accuracy, mean ± std over 3 seeds)

- **More bands helped the small CNN a lot:** 84.96% (RGB) → 90.75% (RGB + NIR) → 95.04% (all 13). NIR alone added more (+5.79) than the other 9 bands together (+4.29).
- **A bigger CNN helped even more:** on RGB alone it reached 93.01%, beating the small CNN *with* NIR. With all 13 bands it reached 97.18%.
- **A pretrained ResNet-18 on RGB only was best:** 98.98% with flip + crop, still above my best from-scratch model with all 13 bands.
- **Augmentation helped only a little:** about +0.4 points for ResNet-18, and no clear gain for the small CNN.
- **NIR helped water and crops most:** River +9.07 points, SeaLake +4.43, AnnualCrop +4.19.

## How I worked

I used Andrej Karpathy's *A Recipe for Training Neural Networks* as my checklist. Its main point: neural network training fails silently. The code runs without errors, and the results just come out worse. So the Recipe goes one step at a time and checks each step before adding the next.

| Recipe step | What I did | Section |
|---|---|---|
| 1. Become one with the data | Looked at the tiles, checked pixel ranges, computed NDVI, chose clipping | 1, 2, 3 |
| 2. Set up training and evaluation, get dumb baselines | Human baseline, loss at the start, overfit 4 images, a linear baseline, no-leak check | 5 |
| 3. Overfit (get a model that can fit the data) | Used known architectures (TinyVGG, ResNet-18) instead of designing my own | 4 |
| 4. Regularize | Data augmentation, ImageNet pretraining | 7 |
| 5. Tune | Batch size and learning-rate search | 6 |

For the training settings I also used Google's *Deep Learning Tuning Playbook* (batch size) and Andrew Ng's *Deep Learning Specialization* (learning-rate search on a log scale). Section 6 explains each.

## Contents

1. [The data](#1-the-data)
2. [What the bands measure](#2-what-the-bands-measure)
3. [Preparing the data](#3-preparing-the-data)
4. [Models](#4-models)
5. [Checks before training](#5-checks-before-training)
6. [Training settings](#6-training-settings)
7. [Experiment 1: augmentation](#7-experiment-1-augmentation)
8. [Experiment 2: bands](#8-experiment-2-bands)
9. [Experiment 3: a bigger CNN](#9-experiment-3-a-bigger-cnn)
10. [Which classes NIR helped](#10-which-classes-nir-helped)
11. [Limits](#11-limits)
12. [How to run](#12-how-to-run)
13. [Files](#13-files)
14. [References](#14-references)

## 1. The data

- **Dataset:** EuroSAT, multispectral version: 27,000 Sentinel-2 tiles, 64×64 pixels, 13 bands
- **10 classes:** AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake
- **Split:** TorchGeo's official split: train 16,200 / validation 5,400 / test 5,400
- Every experiment uses the same split, so all results are measured on the same test images.
- RGB and NIR are taken from the same 13-band files, so between band settings the only difference is which bands go in.

## 2. What the bands measure

Sentinel-2 measures how much sunlight each patch of ground reflects, separately in 13 wavelength bands:

```
reflectance = light reflected by the surface / light arriving at the surface
```

| Band | Wavelength (nm) | What it sees | Resolution (m) | Used in |
|---|---|---|---|---|
| B01 | 443 | Coastal aerosol | 60 | 13 bands |
| B02 | 490 | Blue | 10 | RGB, RGB + NIR, 13 bands |
| B03 | 560 | Green | 10 | RGB, RGB + NIR, 13 bands |
| B04 | 665 | Red | 10 | RGB, RGB + NIR, 13 bands |
| B05 | 705 | Red edge | 20 | 13 bands |
| B06 | 740 | Red edge | 20 | 13 bands |
| B07 | 783 | Red edge | 20 | 13 bands |
| B08 | 842 | Near-infrared (NIR) | 10 | RGB + NIR, 13 bands |
| B8A | 865 | Narrow NIR | 20 | 13 bands |
| B09 | 945 | Water vapour | 60 | 13 bands |
| B10 | 1375 | Cirrus (thin cloud) | 60 | 13 bands |
| B11 | 1610 | Shortwave infrared (SWIR) | 20 | 13 bands |
| B12 | 2190 | Shortwave infrared (SWIR) | 20 | 13 bands |

In EuroSAT every band comes as 64×64 pixels. In the code the band order is B01 to B12, then B8A last (TorchGeo's order), so RGB = indices `[3, 2, 1]` and NIR (B08) = index `7`.

### Why NIR matters

- **Healthy plants:** chlorophyll absorbs red light for photosynthesis, so plants are dark in red (B04). The inside of the leaf (its cell structure) strongly reflects near-infrared, so plants are very bright in NIR (B08).
- **Water** absorbs almost all NIR, so water is very dark in B08.
- **Soil, roads and roofs** are in between and change less from red to NIR.

Human eyes and RGB images can't see NIR, so this difference is invisible in RGB.

### NDVI

NDVI (Normalized Difference Vegetation Index) turns this into one number per pixel:

```
NDVI = (NIR − Red) / (NIR + Red) = (B08 − B04) / (B08 + B04)
```

It goes from −1 to +1: dense green plants are close to +1, bare soil and buildings are close to 0, and water is below 0.

Average NDVI per class (200 random training tiles each):

| Class | NDVI |
|---|---|
| Forest | 0.72 |
| Pasture | 0.66 |
| Highway | 0.44 |
| HerbaceousVegetation | 0.37 |
| PermanentCrop | 0.37 |
| AnnualCrop | 0.36 |
| Residential | 0.36 |
| River | 0.32 |
| Industrial | 0.22 |
| SeaLake | −0.25 |

What I expected from this:

- **Pasture vs HerbaceousVegetation** look alike in RGB, but their NDVI is different (0.66 vs 0.37), so NIR should help separate them.
- **AnnualCrop, PermanentCrop and HerbaceousVegetation** have almost the same NDVI (about 0.37), so NDVI alone can't separate them; the model has to use texture and shape (crop rows, orchard rows, field patches).
- **River and Highway** tiles overlap a lot in NDVI (averages 0.32 vs 0.44), because the river or road is a thin strip and most of the tile is the fields and trees around it.
- **SeaLake** is the only class below 0, because water absorbs NIR.

I check these against the results in [section 10](#10-which-classes-nir-helped).

## 3. Preparing the data

The raw values are large, and every band has a different range. So each band is z-scored:

```
z = (x − mean) / std
```

The mean and std come from the **training set only**, and the same numbers are used for validation and test, so nothing from those sets leaks into training.

**Problem: a few extremely bright pixels.** Clouds and sun glint on water make some pixels very bright. In a sample of 1,000 training tiles, the brightest red (B04) pixel was 21,139, while 98% of B04 values in the training set are below 2,518. These rare pixels make the std very large, so normal pixels get squashed close together and the model can barely tell them apart.

**Fix: clip first, then z-score.** Each band is clipped at its 2nd and 98th percentile, then z-scored with the mean and std of the clipped values. All four numbers per band are computed once on the whole training set and saved in `src/data.py`.

Every model gets this same preprocessing, including ResNet-18 (EuroSAT's own per-band numbers, not ImageNet's). ResNet-18's input is also resized to 224×224.

## 4. Models

| Model | What it is | Parameters (RGB input) |
|---|---|---|
| TinyVGG | Daniel Bourke's TinyVGG: 2 conv blocks (conv, ReLU, conv, ReLU, max-pool), 10 filters, no BatchNorm | 28,620 |
| TinyVgg2 | Same layout, 64 filters, BatchNorm after every conv | 276,682 |
| ResNet-18 | My own implementation, using torchvision's layer names so torchvision's ImageNet weights load straight into it (all keys matched); last layer changed to 10 classes | 11,181,642 |

For 4 or 13 bands, only the first conv layer's input channels change (3 → 4 → 13).

## 5. Checks before training

These checks come from Step 2 of Karpathy's Recipe. The idea is to catch bugs cheaply, in seconds, before spending hours on real training runs.

- **Human baseline.**
  - *Why:* it shows how hard the task is and gives a number to compare the model with. Karpathy suggests measuring your own accuracy whenever you can.
  - *Result:* I classified 50 random validation tiles by eye in RGB and got 28/50 = 56% (about ±7% with only 50 tiles). Random guessing is 10%.
- **Loss at the start.**
  - *Why:* before training, the model knows nothing, so it should give each of the 10 classes about the same chance. The loss should then be −ln(1/10) ≈ 2.30. If it's far off, something is wrong before training even starts.
  - *Result:* TinyVGG gave 2.31. ResNet-18 first gave 9.38: its last layer still had ImageNet's 1,000 classes. After changing it to 10 classes, it gave about 2.5. **This check caught a real bug.**
- **Overfit 4 images.**
  - *Why:* 4 images are so few that any working model should memorize them. If it can't, something in the code is broken: labels that don't match the images, a missing `optimizer.zero_grad()` or `optimizer.step()`, a wrong loss, or gradients that don't reach the weights.
  - *Result:* a single linear layer (the dumb baseline), TinyVGG and ResNet-18 each trained on 4 images for 100 steps and memorized them (loss close to 0, all 4 predictions right). So the training loop (forward, loss, backward, update) works.
- **No leaking.**
  - *Why:* if the same image were in both the training and validation sets, validation accuracy would look better than it really is.
  - *Result:* no image appears in both the training and validation files.

## 6. Training settings

- **Optimizer:** Adam (default settings) · **loss:** cross-entropy · **epochs:** 30 for every real run

### Batch size: 128

- **Method:** Google's *Deep Learning Tuning Playbook*.
- **Why:** the batch size mainly decides how fast training runs, so it's picked for speed, not to chase validation accuracy. It's picked **before** the learning rate, because the best learning rate depends on the batch size.
- **What I did:** I timed ResNet-18 training steps on a T4 GPU. Images per second were almost flat: 32 → 329, 64 → 334, 128 → 341, 256 → 346. The GPU was already full at 32, so a bigger batch didn't make an epoch faster. I picked 128 (127 updates per epoch).
- Later, on an L4 GPU, smaller batches were slightly faster, but I kept 128: changing the batch size would have meant redoing the learning-rate search.

### Learning rate

- **Method:** Andrew Ng's *Deep Learning Specialization* (Course 2, Week 3: using an appropriate scale to pick hyperparameters), plus Karpathy's Recipe.
- **Why a log scale:** a learning rate's effect changes by orders of magnitude: going from 0.0001 to 0.001 matters as much as going from 0.001 to 0.01. If you tried values spread evenly between 0.0001 and 1, about 90% of them would land between 0.1 and 1. So I tried values evenly spread on a **log scale**, each step about ×3 (√10 ≈ 3.16): 0.0001, 0.0003, 0.001, 0.003, …
- **How:** short runs of 3 epochs each, keeping the value with the best validation accuracy. If the best value was at the edge of what I tried, I tried one step further, to make sure the best wasn't outside my range.

| Model | Tried (validation accuracy after 3 epochs) | Picked |
|---|---|---|
| ResNet-18 | 0.001 (94.7%, jumped around), 0.0003 (96.2%), 0.0001 (98.2%), 0.00003 (98.0%) | **0.0001** |
| TinyVGG | 0.0003 (59.4%), 0.001 (67.0%), 0.003 (76.8%), 0.01 (69.6%) | **0.003** |
| TinyVgg2 | 0.0001 (70.7%), 0.0003 (76.2%), plus larger values (outputs not saved) | **0.0003** |

### Learning-rate schedule: cosine decay

- **What it does:** the learning rate starts at the picked value and slides down to almost 0 by the last epoch. Big steps early to learn fast, small steps at the end to settle:

```
lr at epoch t = 0.5 × lr₀ × (1 + cos(π × t / T)),   T = total epochs
```

- **Why this one:** I picked it over Andrew Ng's decay formula, lr = lr₀ / (1 + decay_rate × epoch), because cosine decay has no extra decay rate to tune.

## 7. Experiment 1: augmentation

**Why.** The idea came from the RandAugment paper: its results table has models as rows, augmentation settings as columns, and mean ± std in every cell. I wanted the same table for EuroSAT.

**What I expected.** ResNet-18 is pretrained on ImageNet (over a million photos), so it already knows edges, textures and shapes. TinyVGG starts from random weights and learns only from EuroSAT. So I expected augmentation to matter more for TinyVGG and less for ResNet-18.

**Setup.**
- **Changes:** augmentation
  - **none**
  - **flip + crop:** random horizontal and vertical flips, a random 90° rotation, and a random resized crop (scale 0.5 to 1.0)
  - **TrivialAugment:** one random image operation per image, at a random strength
- **Stays the same:** RGB bands, each model's learning rate, 30 epochs, seeds 42/43/44
- RGB only, because pretrained ResNet-18 expects RGB, and TrivialAugment's colour operations need 3-channel images
- Augmentation is applied to the training set only

**Results** (accuracy %, mean ± std):

| Model | Augmentation | Validation | Test |
|---|---|---|---|
| ResNet-18 | None | 98.73 ± 0.12 | 98.57 ± 0.02 |
| ResNet-18 | Flip + crop | 98.95 ± 0.01 | **98.98 ± 0.05** |
| ResNet-18 | TrivialAugment | 98.81 ± 0.03 | 98.93 ± 0.12 |
| TinyVGG | None | 84.21 ± 0.72 | 84.33 ± 0.85 |
| TinyVGG | Flip + crop | 84.27 ± 0.41 | 84.96 ± 0.44 |
| TinyVGG | TrivialAugment | 84.60 ± 0.26 | 85.17 ± 0.53 |

**What it means.**
- It went the opposite way from what I expected. ResNet-18 got a small but real gain from flip + crop (+0.41 on test; every flip + crop run beat every no-augmentation run, on validation and test). TrivialAugment's gain was clear on test (+0.36) but not on validation.
- TinyVGG stayed around 84–85% with every setting; the gaps were within the spread across seeds.
- With augmentation, TinyVGG's training accuracy fell below its validation accuracy (for example, TrivialAugment seed 44 ended at 80.5% train vs 84.3% validation). So it wasn't overfitting, yet validation accuracy didn't rise. **TinyVGG's problem wasn't overfitting; the model was too small.** That led to Experiment 3.

## 8. Experiment 2: bands

**Why.** Many EuroSAT projects use only RGB. I wanted to check whether the extra bands help, especially NIR, because plants reflect a lot of NIR and water almost none, and RGB can't show that ([section 2](#2-what-the-bands-measure)).

**Setup.**
- **Changes:** the bands (3 → 4 → 13); only the first conv layer's input channels change
- **Stays the same:** TinyVGG, flip + crop, learning rate 0.003, 30 epochs, seeds 42/43/44
- **Flip + crop only:** TrivialAugment's colour operations can't take 4 or 13 channels, and colour changes would distort the NIR values
- **TinyVGG, not ResNet-18:** ResNet-18's first layer was trained on RGB, so NIR weights would start random while the RGB weights are already trained, which isn't a fair test. TinyVGG starts from scratch for every band, so the comparison is fair.

**Results** (accuracy %, mean ± std):

| Bands | Validation | Test |
|---|---|---|
| RGB | 84.27 ± 0.41 | 84.96 ± 0.44 |
| RGB + NIR | 91.01 ± 0.48 | 90.75 ± 0.61 |
| All 13 | 94.67 ± 0.26 | **95.04 ± 0.21** |

**What it means.**
- NIR alone added +5.79 points on test, more than the other 9 bands together (+4.29).
- Every run with more bands beat every run with fewer bands, on validation and test, so these gains are far bigger than seed-to-seed noise.
- With 13 bands, training and validation accuracy were about 1 point apart, so the model wasn't overfitting.

## 9. Experiment 3: a bigger CNN

**Why.** Experiment 1 showed that TinyVGG (10 filters, 28,620 parameters) was too small.

**Setup.**
- **Changes:** the model: TinyVgg2, with 64 filters and BatchNorm after every conv (276,682 parameters)
- New learning-rate search because the model changed (picked 0.0003)
- **Stays the same:** flip + crop, 30 epochs, seeds 42/43/44, the same three band settings

**Results** (accuracy %, mean ± std):

| Bands | Validation | Test |
|---|---|---|
| RGB | 92.44 ± 0.27 | 93.01 ± 0.21 |
| RGB + NIR | 95.14 ± 0.33 | 94.99 ± 0.20 |
| All 13 | 97.20 ± 0.04 | **97.18 ± 0.11** |

**What it means.**
- The bigger model was better everywhere: +8.05 points on RGB, +4.24 on RGB + NIR, +2.14 on all 13 bands (test).
- TinyVgg2 on RGB alone (93.01%) beat TinyVGG with NIR (90.75%).
- Extra bands still helped, but less: NIR now added +1.98 (it was +5.79), and the other 9 bands +2.19. The bigger model already gets more out of RGB, so there's less left for the extra bands to add.
- It's still below pretrained ResNet-18 on RGB (98.98%).

## 10. Which classes NIR helped

I compared TinyVgg2 trained on RGB vs RGB + NIR (everything else the same), using per-class accuracy on the test set (correct ÷ images of that class), seed 42.

| Class | RGB | RGB + NIR | Gain (points) |
|---|---|---|---|
| River | 88.47 | 97.54 | **+9.07** |
| SeaLake | 93.27 | 97.70 | +4.43 |
| AnnualCrop | 88.76 | 92.95 | +4.19 |
| PermanentCrop | 87.55 | 90.52 | +2.97 |
| HerbaceousVegetation | 92.84 | 95.29 | +2.44 |
| Highway | 88.31 | 90.73 | +2.42 |
| Industrial | 94.21 | 93.81 | −0.40 |
| Residential | 99.64 | 99.10 | −0.54 |
| Forest | 99.18 | 98.19 | −0.99 |
| Pasture | 95.45 | 93.94 | −1.52 |

Checking the expectations from [section 2](#2-what-the-bands-measure):

- **River gained the most (+9.07), even though River and Highway tiles overlap a lot in average NDVI.** In NIR, water is very dark and land is bright. The tile average mixes the thin river with the fields around it, but the CNN looks at NIR pixel by pixel, so the dark strip of water most likely stands out anyway. With RGB alone, rivers were mostly confused with PermanentCrop and Highway.
- **SeaLake** (+4.43), the only class with negative NDVI, also improved.
- **Crops improved** (AnnualCrop +4.19, PermanentCrop +2.97, HerbaceousVegetation +2.44), even though their average NDVI is almost the same. So NIR helps in ways a single tile average can't show.
- **Pasture went down slightly (−1.52)**, although I expected NIR to separate it from HerbaceousVegetation. This is one seed, so the small drops could be noise.
- **Forest and Residential** were already above 99% with RGB, so NIR had little left to fix.

## 11. Limits

- Each model's learning rate was tuned on RGB and reused for 4 and 13 bands.
- Only 3 seeds, so small gaps may not be real.
- The per-class analysis uses one seed (42).
- Python's `random` (used for the 90° rotation) wasn't seeded, and GPU training isn't fully deterministic, so a rerun can differ slightly.
- TrivialAugment works on 8-bit images, so for it the clipped values were mapped to 0–255 and back, which rounds them to 256 levels.
- The human baseline is from only 50 tiles.
- A planned experiment (training on 10% of the data, with vs without augmentation) was skipped.

## 12. How to run

```bash
git clone https://github.com/BackpropBoy/eurosat-project.git
cd eurosat-project
pip install -r requirements.txt
```

The data is TorchGeo's EuroSAT; pass `download=True` the first time to download it into `data/`.

The trained models (`.pt` files) are too big for GitHub. They're on Google Drive: [models folder](https://drive.google.com/drive/folders/1IbKJF8PQf9lhJGbyHqY67Xjoqx70knuO?usp=sharing).

**Note:** the notebooks are written for Google Colab. They read the data and the saved models from Google Drive at `/content/drive/MyDrive/eurosat/`, so they won't run anywhere else without changing those paths.

## 13. Files

| File | What's in it |
|---|---|
| `src/data.py` | Band lists, clipping and normalization values, augmentation, preprocessing functions |
| `src/models.py` | TinyVGG, TinyVgg2, ResNet-18 |
| `src/train.py` | Training and evaluation functions |
| `notebooks/Project1.ipynb` | Looking at the data, bands, NDVI, clipping, checks, batch size and learning-rate search |
| `notebooks/Project1_runs.ipynb` | All experiment runs, results tables, confusion matrices and per-class analysis |
| `requirements.txt` | Libraries needed |

The notebooks don't import from `src/`: they define their own functions (for example `prepare_tiny`, `prep_nir`), and the results in this README come from those notebook versions.

## 14. References

- Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification* (2019)
- Stewart et al., *TorchGeo: Deep Learning with Geospatial Data* (2022)
- He et al., *Deep Residual Learning for Image Recognition* (2016)
- Cubuk et al., *RandAugment: Practical Automated Data Augmentation with a Reduced Search Space* (2020)
- Müller & Hutter, *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation* (2021)
- Andrej Karpathy, *A Recipe for Training Neural Networks* (2019)
- Google Research, *Deep Learning Tuning Playbook*
- Andrew Ng, *Deep Learning Specialization*, Course 2: *Improving Deep Neural Networks: Hyperparameter Tuning, Regularization and Optimization* (DeepLearning.AI)
- Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017), where cosine learning-rate decay comes from
- Daniel Bourke, *Learn PyTorch for Deep Learning* (TinyVGG), learnpytorch.io
- Prof. Eswar Rajasekaran, *Remote Sensing: Principles and Applications*, NPTEL (IIT Bombay)
- USGS EROS, *Sentinel-2* (band wavelengths and resolutions)
