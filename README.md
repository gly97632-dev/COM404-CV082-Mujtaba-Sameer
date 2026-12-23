# CV-082 — Weather recognition from outdoor photos

**COM404 Computer Vision | Al-Farabi University**  
**Assigned student:** Mujtaba Sameer Musa Muhaysin

## Objective
Identify four outdoor weather categories from a still image and compare a handcrafted support vector machine (SVM) against a compact, pretrained convolutional neural network (CNN). The evaluated classes are cloudy, rain, shine and sunrise; fog and snow are not labels in this dataset.

## Data provenance
Original dataset: Gbeminiyi Ajayi (2018), *Multi-class Weather Dataset for Image Classification*, Mendeley Data V1, [DOI 10.17632/4drtyfjtfy.1](https://doi.org/10.17632/4drtyfjtfy.1), [dataset page](https://data.mendeley.com/datasets/4drtyfjtfy/1), CC BY 4.0. The original archive returned HTTP 403 during this experiment. We therefore used the credited [PerceptiLabs Weather-Analysis mirror](https://github.com/PerceptiLabs/Weather-Analysis/tree/ad78ac8fcf1b1aae229ca6e5310aa75b06783787), which contains 1,123 resized 224 x 224 images (300 cloudy, 214 rain, 252 shine, 357 sunrise), two fewer than the 1,125 images specified in the assignment. No substitute weather classes were added.

All images were resized to 96 x 96 RGB. We removed 26 exact duplicates identified by SHA-256 of the resized RGB pixels, retaining the first image in deterministic folder/file order. A stratified 70/15/15 split of the remaining 1,097 images (seed 82) gave 767 training, 165 validation and 165 test images. The split and predictions are recorded in `results/split.csv`.

## Reproduce
Use Python 3.11 or 3.12 with a CPU (GPU not needed).

```bash
pip install -r requirements.txt
python fetch_data.py
python weather_experiment.py
```

The fetch script uses the pinned public mirror. TensorFlow downloads the exact official ImageNet MobileNetV2 1.0/128/no-top weights used in the experiment (SHA-256 checked) on its first run. The model accepts the 96 x 96 resized inputs. Alternatively, supply the original matching MobileNetV2 no-top .h5 weights with `--weights PATH` and an extracted mirror with `--data PATH`. The full image dataset and trained model checkpoints are omitted from this lightweight repository; rerun training to reproduce the results. Minor CNN differences can occur between software/hardware environments.

## Method
- **SVM:** normalized 16-bin HSV histogram for each channel; four grayscale contrast/gradient statistics; 10-bin uniform LBP over four spatial cells (92 features total). StandardScaler is fit only on training examples. Compare RBF-SVM C = 1, 5 and 20 on validation; select C = 5.
- **Fine-tuned CNN:** ImageNet MobileNetV2 at 96 x 96. Freeze and cache all layers through block_15_add; train a four-class head with global average pooling and dropout for five epochs, then unfreeze the final block and convolution (keep batch-normalization frozen) with a lower Adam learning rate. Early stopping based on validation loss restores the best fine-tuned weights.
- Both methods use exactly the same held-out test images. Grouped permutation importance: shuffle each descriptor family together 20 times on test examples and report the mean accuracy decrease and its standard deviation.

## Actual results
| Method | Test correct | Accuracy |
|---|---:|---:|
| Handcrafted SVM | 157 / 165 | 95.15% |
| Fine-tuned CNN | 157 / 165 | 95.15% |

Both models tie in overall accuracy, but their mistakes differ. SVM confuses 3 shine images with cloudy, versus 1 for CNN. CNN misclassifies one rain image as sunrise; SVM recognizes all 31 rain examples. Colour is the most important feature family for the SVM (47.52 percentage-point mean decrease when shuffled), followed by LBP (29.24 pp) and contrast (0.76 pp).

![Confusion matrices](results/confusion_matrices.png)

![Grouped permutation importance](results/feature_importance.png)

![Held-out mistakes](results/example_errors.png)

Numerical confusion matrices, feature importance, and training history are in `results/metrics.json`. The two-page report is `report.pdf`.

## Limitations
The processed mirror omits two original images. Exact deduplication does not eliminate near-duplicates, and the split is image-level rather than location-level. Small sample sizes, a single split, and camera/lighting domain shift limit generalization. The four labels are not a complete set of weather conditions and cannot establish on-road safety performance. Permutation importance describes this SVM, not a causal weather mechanism.

## Attribution and AI assistance
- Gbeminiyi Ajayi (2018), MWD, DOI: https://doi.org/10.17632/4drtyfjtfy.1 (CC BY 4.0).
- Resized image mirror: https://github.com/PerceptiLabs/Weather-Analysis (CC BY 4.0).
- ImageNet MobileNetV2 pretrained model: Mark Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, https://arxiv.org/abs/1801.04381; Keras: https://keras.io/api/applications/mobilenet/.
- scikit-learn (https://scikit-learn.org/stable/), OpenCV (https://docs.opencv.org/), Matplotlib (https://matplotlib.org/).
- ChatGPT assisted implementation, evaluation, plots, and report drafting. Numerical results came from a real experiment with the cited mirror. The code is original AI-assisted implementation, not copied from another student's project.
