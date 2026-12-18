# Classify
## Skin Lesion Image Classification: Deep Learning on Android

> **An Android app and a reproducible training pipeline that classify dermatoscopic images as benign or malignant. Built to demonstrate the full machine learning workflow: leakage-free data splitting, transfer learning and fine-tuning, controlled experiments, honest evaluation with confidence intervals, and on-device deployment with TensorFlow Lite.**

[![Android](https://img.shields.io/badge/Platform-Android-green.svg)](https://developer.android.com/)
[![Kotlin](https://img.shields.io/badge/Language-Kotlin-purple.svg)](https://kotlinlang.org/)
[![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Not a medical device.** Classify is a portfolio project that demonstrates machine learning and software engineering skills. It is not clinically validated and must not be used to make decisions about anyone's health. See the [disclaimer](#license--disclaimer).

## Overview

Classify runs a MobileNetV3-Large classifier on the phone, trained on the HAM10000 dataset of 10,015 dermatoscopic images. On a held-out test set of 1,502 images, which the model never saw during training or tuning, it reaches:

| Test set: 1,502 images, 290 malignant | Result (95% CI) |
|---|---|
| **AUC** | **0.902** (0.880–0.922) |
| Recall (sensitivity), at the app's 0.5 cutoff | 82.8% (77.4–87.7%) |
| Specificity, at the app's 0.5 cutoff | 81.1% (78.3–83.9%) |
| Improvement in AUC over the original training recipe | +0.047 (+0.026 to +0.067) |

Confidence intervals come from a bootstrap that resamples whole lesions (2,000 samples).

**What the project shows:** an earlier version (v2.0) reported 91.2% recall. A review before publishing the training notebooks found that its validation set overlapped with its training set. Those results were withdrawn, the pipeline was rebuilt so that kind of error cannot recur, and everything was measured again. That process is documented below, under [Data leak found and fixed](#data-leak-found-and-fixed).

---

## Data Leak Found and Fixed

### What happened
With the labels used at the time, HAM10000 had about five benign images for every malignant one. To balance the classes, the v2.0 notebook repeated each malignant image about five times, **then** split the images 80/20 into training and validation. The split treated each copy as a separate image, so most malignant images ended up on both sides.

### How it was found
Recreating the v2.0 split with its own code and random seed, then counting the validation images that also appeared in training, showed the overlap: **1,615 of the 1,620 malignant validation images (99.7%)**. Benign images were never copied, so the leak mainly inflated recall, which is measured on malignant images only.

### How much it mattered
The same notebook was retrained with only the order changed: split first, then copy malignant images within the training set. Both runs use the original labels and a 50/50 validation set:

| Same notebook, same settings | AUC | Recall | Precision |
|---|---|---|---|
| Copies made before the split (leak) | 0.939 | 94.3% | 81.0% |
| Copies made after the split (fixed) | 0.859 | 84.7% | 76.2% |

The leak added about 8 points of AUC and 10 points of recall.

### What changed
The v3.0 pipeline is built so that no image, and no lesion, can be on both sides of a split:

1. **Split by lesion.** HAM10000 contains 10,015 images of 7,470 lesions; some lesions were photographed several times. All photos of a lesion go to the same group, which avoids a second, quieter leak.
2. **Split once, before anything else.** The split is saved with a fingerprint (a hash of every image's group and label), and each notebook checks the fingerprint before it runs.
3. **Balance and augment the training images only.**
4. **Set the rules before seeing results.** The metric, the bar for keeping a change and the way the winner is chosen are written at the top of the experiments notebook.
5. **Use the test set once.** The test images are not loaded until the final notebook, after every choice has been made.
6. **Report uncertainty.** Every test result has a 95% confidence interval from a bootstrap that resamples whole lesions.

A second bug turned up during the rebuild: the earlier notebooks fed MobileNetV2 pixel values from 0 to 1, but the network was pre-trained on values from −1 to 1. Fixing it raised validation AUC by 0.011.

---

## Results

### Experiments (validation set)
Each change was tested on top of the best setup so far and kept only if it raised validation AUC by more than 0.003. Class weights were the one exception: they were kept if they scored within 0.003 of copying images, because they train on about 40% fewer images per epoch.

| Run | Change | Validation AUC | Kept |
|---|---|---|---|
| 0 | Original v2.0 settings on the new split | 0.877 | Baseline |
| 1 | Correct pixel scaling | 0.888 | Yes |
| 2 | Class weights instead of copied images | 0.887 | Yes (tie rule) |
| 3a | Fine-tune the last third of the base network | **0.902** | Yes |
| 3b | Fine-tune every layer | 0.900 | No |
| 4 | Stronger augmentation | 0.902 | No |
| 5a | MobileNetV3-Large | **0.914** | Yes |
| 5b | EfficientNetV2-B0 | 0.904 | No |
| 6a | Lower learning rate | 0.884 | No |
| 6b | Less dropout | 0.911 | No |

The two best setups were each repeated with two more random seeds. MobileNetV3-Large averaged **0.911** (0.909–0.914), against 0.907 (0.904–0.911) for the same model with less dropout, so it was chosen for the final test. Seed-to-seed variation was about 0.004, roughly the size of the 0.003 bar, so the larger gains (scaling, fine-tuning, the model change) are the ones to trust. Stronger augmentation was tested only on MobileNetV2.

### Final test
Validation scores are optimistic because the model was chosen from 14 runs on those images. The test set gives the fair estimate.

| Test set (1,502 images, 290 malignant) | Final model | Original recipe (run 0) | Difference |
|---|---|---|---|
| **AUC** | **0.902** (0.880–0.922) | 0.855 (0.829–0.882) | **+0.047** (+0.026 to +0.067) |
| Recall at cutoff 0.5 | 82.8% (77.4–87.7%) | 83.4% (78.1–88.4%) | −0.7 (−5.7 to +4.4) |
| Specificity at cutoff 0.5 | 81.1% (78.3–83.9%) | 70.3% (67.2–73.4%) | **+10.8** (+8.1 to +13.3) |
| Precision at cutoff 0.5 | 51.2% (46.6–56.0%) | 40.2% (36.7–44.0%) | +11.0 (+7.8 to +14.2) |

Both models catch about the same share of malignant lesions; **the improvement is in false alarms**, which fell by about a third. The three random seeds of the final model scored 0.902, 0.901 and 0.902 on the test set.

Confusion matrix at the app's cutoff (0.5):

|  | Predicted benign | Predicted malignant |
|---|---|---|
| **Actually benign** (1,212) | 983 | 229 |
| **Actually malignant** (290) | 50 | 240 |

Precision depends on how common malignant lesions are. In this test set they make up 19.3% of images; in everyday life they are far rarer, so most "malignant" results would be false alarms.

### Results by diagnosis
The share of each diagnosis that the model called malignant, at a cutoff of 0.359 (chosen on the validation set to catch 90% of malignant images):

| Diagnosis | Type | Test images | Called malignant |
|---|---|---|---|
| Actinic keratosis / intraepithelial carcinoma (akiec) | Malignant | 52 | 100% |
| Basal cell carcinoma (bcc) | Malignant | 71 | 94.4% |
| Melanoma (mel) | Malignant | 167 | 80.2% |
| Dermatofibroma (df) | Benign | 20 | 80.0% |
| Benign keratosis (bkl) | Benign | 167 | 62.9% |
| Vascular lesion (vasc) | Benign | 21 | 47.6% |
| Melanocytic nevus (nv) | Benign | 1,004 | 17.7% |

Melanoma, the most dangerous type, is caught least often, and benign keratoses cause most of the false alarms. At this cutoff the model caught 87.2% of malignant test images (82.4–91.6%) at 74.5% specificity. The app keeps the 0.5 cutoff.

### Limitations
- **One dataset, no external test.** HAM10000 comes from two clinics, in Austria and Australia, and does not represent the full range of skin tones. Published work using a similar leakage-free protocol found a large drop on outside data ([Wen et al., 2026](https://doi.org/10.3390/diagnostics16233912)).
- **Dermatoscope vs. phone camera.** The model was trained on dermatoscopic images, taken through a magnifying lens with controlled lighting. Ordinary phone photos look different, and the app's accuracy on them is unknown.
- **Small subgroups.** Some diagnoses have only 20–71 test images, so their percentages are imprecise.

---

## Training Pipeline

The model is trained in three Google Colab notebooks in [`training_notebooks/`](training_notebooks/):

| Notebook | What it does | Hardware |
|---|---|---|
| `classify_1_data_preparation.ipynb` | Labels the images, splits them by lesion (70/15/15), resizes them once to 256 × 256 and checks the result | CPU |
| `classify_2_experiments.ipynb` | Runs the experiments above on the validation set, one change at a time; resumes after a disconnect | T4 GPU |
| `classify_3_final_test.ipynb` | Scores the chosen model on the test set once, with confidence intervals, and exports `skin_lesion_model.tflite` | CPU or GPU |

### Data split

| Group | Images | Lesions | Malignant |
|---|---|---|---|
| Train | 6,981 | 5,229 | 1,356 (19.4%) |
| Validation | 1,532 | 1,120 | 308 (20.1%) |
| Test | 1,502 | 1,121 | 290 (19.3%) |

The split was stratified by diagnosis, so each group has its share of the rare types. Split fingerprint: `dec81ba5d2a2`.

### Labels
- **Malignant (1,954 images):** melanoma (`mel`), basal cell carcinoma (`bcc`), and actinic keratoses / intraepithelial carcinoma (`akiec`), following [Wen et al. (2026)](https://doi.org/10.3390/diagnostics16233912). Earlier versions labeled `akiec` benign.
- **Benign (8,061 images):** melanocytic nevi (`nv`), benign keratoses (`bkl`), dermatofibroma (`df`) and vascular lesions (`vasc`).

### Final model

```
Input: 224 × 224 × 3, pixel values 0–1 (as the app sends them)
    ↓
Rescaling to 0–255 (built into the model)
    ↓
MobileNetV3-Large (ImageNet weights), last 36% of layers fine-tuned,
batch-normalization statistics kept fixed
    ↓
GlobalAveragePooling2D → Dropout(0.4) → Dense(128, ReLU) → Dropout(0.2)
    ↓
Dense(1, sigmoid): probability that the lesion is malignant
```

**Training**
- **Stage 1:** new layers only, AdamW, learning rate 1e-3, 4 epochs.
- **Stage 2:** fine-tuning, AdamW, learning rate 1e-5, weight decay 1e-4, up to 30 epochs. Learning rate halved after 3 epochs without improvement; early stopping on validation AUC (patience 6), keeping the best epoch.
- **Class balance:** class weights in the loss, inversely proportional to class size.
- **Augmentation (training images only):** rotation ±10°, zoom ±10%, shift ±10%, horizontal flips, applied while resizing the stored 256 × 256 images to 224 × 224.
- **Other:** batch size 32, mixed precision on a T4 GPU, random seed 42.

### Reproduce the results
1. Download `HAM10000_metadata.csv`, `HAM10000_images_part_1.zip` and `HAM10000_images_part_2.zip` from [Kaggle](https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000) or the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), and put them in `MyDrive/HAM10000` on Google Drive.
2. Run the three notebooks in order with **Runtime > Run all**.
3. Copy `classify_v3/final/skin_lesion_model.tflite` from Drive to `app/src/main/assets/`, then rebuild the app.

GPU training is not bit-for-bit deterministic, so expect small differences in the third decimal place.

---

## Installation & Setup

### Prerequisites
- Android Studio (current version)
- Android device or emulator running Android 7.0 (API 24) or later

#### 1. Clone the repository
```bash
git clone https://github.com/danaharper151/Classify.git
cd Classify
```

#### 2. Open in Android Studio
```
File → Open → select the Classify folder
Wait for Gradle sync to complete
```

#### 3. Build and run
```
Run → select a device → Run
```

---

## Usage

### Taking a photo
1. Tap **"Take Photo"**
2. Grant camera permission (first time only)
3. Photograph the lesion
4. View the result

### Using a gallery image
1. Tap **"From Gallery"**
2. Choose an image
3. View the result

### Reading the result
- **Result:** Benign (green) or Malignant (red), using a cutoff of 0.5
- **Confidence:** the model's score for the result shown. It is not a calibrated probability.
- **Reminder:** the app shows that it is for educational use only

---

## Screenshots
<p>
  <img src="images/classifymalignantscreen.jpg" alt="Result Screen: Malignant" width="200" style="margin: 10px;"/>
  <img src="images/classifybenignscreen.jpg" alt="Result Screen: Benign" width="200" style="margin: 10px;"/>
  <img src="images/classifyhomescreen.jpg" alt="Home Screen" width="200" style="margin: 10px;"/>
</p>

---

## App Architecture

**Structure**
- `MainActivity.kt`: user interface, camera and gallery input, and displaying results
- `SkinLesionClassifier.kt`: loads the TensorFlow Lite model, prepares images and runs inference

**Image input**
- Camera and gallery through Android's Activity Result APIs (`TakePicture`, `GetContent`)
- Images decoded with `ImageDecoder` and converted to ARGB_8888 when needed, so camera photos and gallery images in different formats are read the same way

**Inference**
- TensorFlow Lite 2.14.0, 4 interpreter threads
- Each image is resized to 224 × 224 and its RGB values scaled to 0–1
- Inference runs on a background thread, with results posted back to the UI thread

**Model file**
- `app/src/main/assets/skin_lesion_model.tflite`: 11.8 MB, 32-bit float weights (not quantized)
- Before release, its scores were checked against the Keras model on 50 test images; the largest difference was 0.000005

The pixel scaling for MobileNetV3 is built into the model, so the app's preprocessing did not change when the model did: any model that takes 224 × 224 images with values from 0 to 1 can replace it.

---

## Technical Challenges & Solutions

### Challenge 1: Data leakage in the evaluation
**Problem:** the v2.0 validation set overlapped with its training set (see [above](#data-leak-found-and-fixed)), so its results could not be trusted.

**Solution:** lesion-level splitting before any balancing, a saved split checked by fingerprint, decision rules written before running experiments, and a test set used once.

**Result:** results that can be defended, with confidence intervals. AUC on unseen lesions is 0.902.

### Challenge 2: Class imbalance (about 4:1 benign to malignant)
**Problem:** a model trained on imbalanced data tends to call everything benign.

**Solutions compared:** copying malignant training images vs. weighting the loss by class.

**Result:** the two tied on validation AUC (0.888 vs. 0.887). Class weights were kept because each epoch trains on about 40% fewer images.

### Challenge 3: Wrong input scaling for the pre-trained network
**Problem:** the pre-trained network expects pixel values in a specific range, which the earlier notebooks did not supply.

**Solution:** a rescaling layer inside the model, which fixes the range without changing the app's code.

**Result:** validation AUC +0.011.

### Challenge 4: Limited GPU time on Colab
**Problem:** Colab sessions are limited and can disconnect.

**Solutions:** images resized once and stored as a single file; images held in memory during training; each finished run saved to Drive, so a rerun continues where it stopped; the final notebook loads saved weights instead of retraining.

**Result:** all 14 experiments ran on a Colab T4 GPU, each in about 4–20 minutes.

---

## Technical Skills Demonstrated

### Machine learning
- Transfer learning and two-stage fine-tuning of pre-trained CNNs (MobileNetV2, MobileNetV3-Large, EfficientNetV2-B0)
- Leakage-free evaluation design: grouped splitting, pre-set decision rules, a held-out test set used once
- Class-imbalance handling, data augmentation and hyperparameter tuning, tested one change at a time
- Statistical evaluation: ROC analysis, cutoff selection on validation data, and cluster bootstrap confidence intervals

### Software engineering
- Native Android app in Kotlin with on-device inference through TensorFlow Lite
- A stable model interface, so the model can be replaced without changing app code
- Reproducible, restartable training notebooks with automated checks
- Version control and a documented release history

---

## Project Structure

```
Classify/
├── app/
│   ├── src/main/
│   │   ├── java/com/example/classify/
│   │   │   ├── MainActivity.kt              # UI, camera and gallery input
│   │   │   └── SkinLesionClassifier.kt      # TFLite inference
│   │   ├── res/                             # Layouts, strings, colors, icons
│   │   ├── assets/
│   │   │   └── skin_lesion_model.tflite     # Trained model (11.8 MB)
│   │   └── AndroidManifest.xml
│   └── build.gradle.kts
├── training_notebooks/
│   ├── classify_1_data_preparation.ipynb
│   ├── classify_2_experiments.ipynb
│   └── classify_3_final_test.ipynb
├── images/                                  # Screenshots
├── gradle/
├── LICENSE
└── README.md
```

---

## Version History

| Version | Model | Evaluation | Result |
|---|---|---|---|
| **3.0** (Dec 2026) | MobileNetV3-Large, fine-tuned | Lesion-level split, held-out test set, 95% CIs | Test AUC 0.902 |
| 2.0 (Mar 2026) | MobileNetV2, frozen base | Malignant images copied before the split | **Withdrawn**: validation set overlapped with training |
| 1.0 | MobileNetV2, frozen base, undersampled | Image-level split | Recall 78.5%; not comparable with v3.0 (different split and labels) |

---

## Technologies & Tools

### Machine learning
- TensorFlow and Keras 3, TensorFlow Lite
- scikit-learn (metrics, splitting), pandas, NumPy, Matplotlib
- Google Colab (T4 GPU), Google Drive

### Mobile development
- Kotlin, Android SDK (minimum API 24, target API 34)
- TensorFlow Lite 2.14.0
- Material Components

---

## Academic Context

**Author:** Dana Harper
**Education:** B.S. and M.S. in Computer Science, California State University Channel Islands
**Background:** built after graduate coursework in Advanced Software Engineering and Neural Networks
**Purpose:** a demonstration of machine learning engineering, research methodology and mobile development

---

## References & Resources

### Dataset
- Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018). [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

### Architectures
- Sandler, M. et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR (2018).
- Howard, A. et al. *Searching for MobileNetV3.* ICCV (2019).

### Methods
- Wen, Lin & Lee. *Benchmarking Deep Learning Protocols in Dermoscopic Skin-Cancer Classification: Performance Sensitivity and the Limits of Grad-CAM in Auditing Data Leakage.* Diagnostics 16(23), 3912 (2026). [doi:10.3390/diagnostics16233912](https://doi.org/10.3390/diagnostics16233912)
- Perez, F. et al. *Data Augmentation for Skin Lesion Analysis.* ISIC Skin Image Analysis Workshop (2018). [doi:10.1007/978-3-030-01201-4_33](https://doi.org/10.1007/978-3-030-01201-4_33)

### Related work
- Esteva, A. et al. *Dermatologist-level classification of skin cancer with deep neural networks.* Nature 542, 115–118 (2017).
- Haenssle, H. A. et al. *Man against machine: diagnostic performance of a deep learning convolutional neural network for dermoscopic melanoma recognition.* Annals of Oncology 29(8), 1836–1842 (2018).

---

## License & Disclaimer

### License
This project is available under the [MIT License](LICENSE). The HAM10000 dataset is licensed separately under Creative Commons Attribution-NonCommercial 4.0.

### Medical disclaimer
**This application is a software engineering demonstration, not a medical diagnostic tool.**

- It is not FDA-cleared or clinically validated.
- It must not be used for diagnosis, treatment or any decision about someone's health.
- Anyone concerned about a skin lesion should see a dermatologist or other qualified clinician.

The author accepts no liability for decisions made on the basis of this application's output.

---

## Contact

**GitHub:** [@danaharper151](https://github.com/danaharper151)
**Repository:** [github.com/danaharper151/Classify](https://github.com/danaharper151/Classify)

Questions and suggestions are welcome through GitHub issues.

---

## Acknowledgments

- The authors of HAM10000 and the Harvard Dataverse, for making the dataset available
- The TensorFlow and Keras teams
- Google Colab, for GPU time
- Anthropic's Claude, for build and analysis assistance

---

**Version:** 3.0
**Last updated:** December 2026
