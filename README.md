# BRSET Research Code

**Vascular information and image preprocessing for three-class diabetic retinopathy classification.**

Research repository associated with the master's thesis:

> **Evaluating vascular information utility and image preprocessing for improving diabetic retinopathy classification in fundus images**  
> 안저이미지의 혈관 정보 활용성 검토 및 이미지 전처리를 통한 당뇨망막병증 분류 성능 개선

**Author:** Hyeong-Gyu Kim (김형규)  
**Affiliation:** Department of Statistics, Graduate School, Chungbuk National University, Republic of Korea  
**Thesis manuscript date:** February 2027

## Repository status

This repository now includes three research notebooks and selected input-preparation and optic-disc remeasurement scripts. It is a **partial research-code release**, not an end-to-end reproduction package. Some preprocessing provenance, cohort exclusions, split generation and correspondence to the thesis tables remain to be verified. No training or full reproduction has been run for this release.

BRSET images and patient-level records are not distributed here. Dataset access is provided separately through PhysioNet.

## Research overview

This study investigates two questions using retinal fundus photographs from BRSET:

1. Do vessel segmentation images and quantitative vascular measurements improve classification when added to a fundus-image model?
2. Does a combined pipeline of retinal normalization, illumination/color correction, and higher-resolution input improve fundus-only classification?

The target task groups the International Clinical Diabetic Retinopathy (ICDR) grades into three classes:

| Study class | ICDR grade(s) | Meaning |
| --- | --- | --- |
| Normal | 0 | No diabetic retinopathy |
| NPDR | 1, 2, 3 | Non-proliferative diabetic retinopathy |
| PDR | 4 | Proliferative diabetic retinopathy |

Here, **Normal refers to the diabetic retinopathy label**, and does not imply the absence of every other ocular condition.

## Dataset and study cohort

The study uses the [Brazilian Multilabel Ophthalmological Dataset (BRSET)](https://physionet.org/content/brazilian-ophthalmological/), which contains 16,266 fundus photographs from 8,524 patients.

For consistent comparisons between fundus-only and vascular-information models, the thesis excluded 1,050 images with missing or unsuccessful vascular measurements or optic-disc detection errors. The final analysis cohort contains **15,216 images from 8,340 patients**.

The data are strongly imbalanced toward the Normal class. Macro-F1 is therefore the primary classification metric, with accuracy and Matthews correlation coefficient (MCC) also reported.

### Access to BRSET

Obtain the dataset directly from the [official PhysioNet project](https://physionet.org/content/brazilian-ophthalmological/). Access requires PhysioNet credentialing, the required training, and acceptance of the applicable data use agreement, as described on that page.

This repository does not grant access to BRSET or replace its access conditions. The [PhysioNet data use agreement](https://physionet.org/content/brazilian-ophthalmological/view-dua/1.0.1/) includes a requirement to share the code used to produce openly disseminated results. Some related research code is now available here, but the exact code for every thesis result has not been established.

## Included research code and limitations

- [Input preprocessing comparison notebook](Code/3.%20preprocessing_comparison/ConvNeXtV2_Raw_Preprocessed_PreprocessedOD_3Fold_896.ipynb): compares raw 896 × 896, preprocessed 896 × 896, and preprocessed images with an additional optic-disc crop. The raw 896 comparison is **not** the 224 × 224 thesis baseline. Its inputs include previously prepared NPZ images, image/patient manifests, optic-disc coordinates, and a patient split CSV that are not supplied here.
- [Optic-disc, vessel and features experiment notebook](Code/2.%20abligation/ConvNeXtV2_Fundus_OD_Probability_Features_3Fold_896.ipynb): tests four combinations including optic-disc crops and vessel probability maps. These four combinations differ from the thesis's three vascular-fusion conditions; do not treat it as an exact reproduction of Table 7. The working directory must be the notebook's own directory; its machine-specific path was changed to the current working directory for this release.
- [Swin-L 224 × 224 three-fold experiment](Code/4.%20swinl_224/SwinL_224_Fundus_Vessel_Features_3Fold.ipynb): compares a fundus-only Swin-L baseline with fundus/vessel and fundus/vessel/42-feature models using patient-wise 3-fold validation. This is a separate preliminary Swin-L experiment, not the thesis's ConvNeXt V2 224 × 224 baseline, and its cohort and results have not been established as identical to the final thesis experiments. The notebook requires BRSET and AutoMorph-derived inputs. Set the `BRSET_PROJECT_ROOT` environment variable or change the paths in the configuration cell; machine-specific paths were removed and saved outputs cleared for this release. The notebook was not rerun for this release.
- [Input-generation scripts](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/): include retinal normalization, preparation, and vessel probability export scripts. Their exact provenance relative to every thesis result has not been confirmed. The included example configuration uses a placeholder project path and omits the original case-specific exclusion IDs; it cannot reproduce the exact study cohort as-is. Review inputs and configure paths before use.
- [AutoMorph optic-disc remeasurement scripts](Code/etc/Extraction_Preprocessing/ODfix/): use an existing AutoMorphalyzer installation and previously generated M0/M2 outputs; the runner does not perform the initial segmentation. Its original machine-specific project path was changed to the current working directory. Provide `--project-root` and `--automorph-dir` as needed. The local AutoMorphalyzer checkout used [this upstream repository](https://github.com/jaburke166/AutoMorphalyzer) with HEAD `e68843e2d3bc7f8585b6db34e29e2dfae68c7545`; the working tree may contain local modifications. Its Apache 2.0 license is included alongside these scripts. Check the origin and terms of any model weights separately.

The notebook cell outputs are removed to avoid redistributing restricted images or patient-level records. The repository excludes data, derived images, individual prediction files and checkpoints. The original dependencies lists are included, but package versions are not fully fixed. No code for the thesis's repeated Kruskal–Wallis test or verified 224 × 224 baseline is included; neither the relevant model-to-table mapping nor a complete end-to-end pipeline has been validated.

## Methods

### 1. Vascular feature extraction and exploratory analysis

AutoMorph was used to extract vessel segmentation images and **42 quantitative vascular measurements**, including vessel density, fractal dimension, vessel width, tortuosity, central retinal artery equivalent (CRAE), central retinal vein equivalent (CRVE), and the artery-to-vein ratio (AVR).

Measurements cover the full image and optic-disc-referenced B and C regions, with separate measurements for all vessels, arteries, and veins where applicable.

For the group comparison, one image per patient was randomly selected and fixed. Balanced samples of 100 patients per class were then drawn over 100 repetitions. Kruskal-Wallis tests compared Normal, NPDR, and PDR, using a per-test threshold of p < 0.05. These are exploratory repeated-subsampling results.

### 2. Incremental contribution of vascular information

Three input configurations were evaluated using ConvNeXt V2-Large image encoders and, where applicable, an MLP for the quantitative measurements:

- Fundus image only.
- Fundus image + vessel segmentation image.
- Fundus image + vessel segmentation image + 42 vascular measurements.

Each image branch and the measurement branch produce 256-dimensional features. The available branch features are concatenated and passed to the classifier.

### 3. Image preprocessing and input resolution

The final fundus-only comparison uses the same ConvNeXt V2-Large model architecture with two input conditions:

- **Baseline:** original RGB fundus images resized to 224 x 224.
- **Preprocessed:** retinal size and position normalization, mask-aware Gaussian illumination/color correction, and 896 x 896 input.

The preprocessing estimates the retinal center and radius, normalizes retinal geometry, and reduces slowly varying illumination and color differences while emphasizing local image structure.

**Both preprocessing and input resolution change in this comparison.** The reported improvement therefore applies to the combined input pipeline; it does not isolate the effect of either component.

### 4. Training and evaluation

The thesis uses **patient-level 3-fold cross-validation**. In each iteration, one fold is held out for testing and the remaining patients are divided into training and validation sets. Images from the same patient are kept within a single partition, and matched patient splits are used for the compared input configurations. Model selection uses validation Macro-F1; the selected model is then evaluated on the held-out test fold.

The final baseline-versus-preprocessed experiments use:

| Setting | Value |
| --- | --- |
| Backbone | Pretrained ConvNeXt V2-Large, fine-tuned end to end |
| Optimizer | AdamW |
| Learning rate | 0.00001 |
| Weight decay | 0.01 |
| Loss | Class-weighted Focal Loss, gamma = 2.0 |
| Dropout | 0.1 |
| Batch size | 4 |
| Gradient accumulation | 4 steps; effective batch size 16 |
| Maximum training duration | 60 epochs |
| Early stopping | 7 epochs without validation Macro-F1 improvement |

## Results reported in the thesis

### Vascular information

Some vascular measurements differed between disease groups. In the repeated Kruskal-Wallis analysis, 13 of the 42 measurements met the p < 0.05 threshold in at least 95 of 100 repetitions.

However, adding vascular information did **not consistently improve classification across folds**:

| Input configuration | Fold 1 Macro-F1 | Fold 2 Macro-F1 | Fold 3 Macro-F1 | Mean Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Fundus only | 0.81 | 0.79 | 0.81 | 0.80 |
| Fundus + vessel image | 0.84 | 0.78 | 0.82 | 0.81 |
| Fundus + vessel image + vascular measurements | 0.82 | 0.80 | 0.80 | 0.81 |

Source: thesis, Table 7. Values are rounded as reported in the manuscript. The vascular-fusion experiment series uses its own training settings, including dropout 0.2; its fundus-only reference should be distinguished from the final input-pipeline experiment below.

### Combined preprocessing and higher-resolution input

| Fundus-only input condition | Accuracy | Macro-F1 | MCC |
| --- | ---: | ---: | ---: |
| Baseline, 224 x 224 | 0.96 | 0.81 | 0.74 |
| Preprocessed, 896 x 896 | **0.98** | **0.85** | **0.81** |

Source: thesis, Table 8. These are the manuscript's rounded summary values for the patient-level 3-fold evaluation, not results from an external dataset or a new run of this repository.

The main finding is that group differences in vascular measurements do not necessarily translate into additional predictive value beyond the original fundus image. The combined preprocessing and higher-resolution pipeline improved the reported fundus-only classification results.

## Reproducibility and limitations

This release is incomplete: reproduction requires independently authorized BRSET access, the input manifests and patient-split procedure, the exact preprocessing provenance, third-party model weights, and a verified software environment. The included notebooks and scripts were not executed for this release. See the code notes below before attempting to run them.

Important limits of these results are:

- Evaluation is internal to BRSET; generalization to other populations, devices, and datasets has not been established.
- Vessel images and measurements depend on AutoMorph segmentation and optic-disc detection accuracy.
- Preprocessing and resolution were changed together, so their individual contributions are not separated.

This is a research project and has not been validated for clinical deployment.

## References and attribution

The study is described in the thesis named above. When using BRSET, AutoMorph, or ConvNeXt V2, cite the corresponding original work and the exact dataset release used:

1. Nakayama, L. F., et al. (2024). **BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos.** *PLOS Digital Health*, 3(7), e0000454. [BRSET paper](https://doi.org/10.1371/journal.pdig.0000454).
2. **A Brazilian Multilabel Ophthalmological Dataset (BRSET).** *PhysioNet*. [Dataset releases and version-specific citations](https://physionet.org/content/brazilian-ophthalmological/). The dataset release used for the thesis experiments is not specified in the manuscript.
3. Zhou, Y., et al. (2022). **AutoMorph: Automated Retinal Vascular Morphology Quantification Via a Deep Learning Pipeline.** *Translational Vision Science & Technology*, 11(7), 12. [AutoMorph paper](https://doi.org/10.1167/tvst.11.7.12).
4. Woo, S., et al. (2023). **ConvNeXt V2: Co-Designing and Scaling ConvNets With Masked Autoencoders.** *CVPR*, 16133-16142.

BRSET and third-party software retain their own licenses and terms. No repository-wide code license has been added in this initial release.

## 한국어 요약

이 저장소는 BRSET 안저이미지를 이용하여 정상, 비증식성 당뇨망막병증(NPDR), 증식성 당뇨망막병증(PDR)을 분류한 석사학위논문의 연구 내용을 소개합니다.

분석 대상은 환자 8,340명의 안저이미지 15,216장입니다. AutoMorph로 추출한 혈관이미지와 42개 혈관 정량지표를 원본 안저이미지에 추가했을 때의 효과를 비교하고, 망막의 크기·위치 정규화와 조명·색상 보정 및 고해상도 입력을 함께 적용한 분류 모델을 평가하였습니다.

일부 혈관 정량지표에서는 집단 간 차이가 관찰되었으나, 혈관 정보를 추가한 모델에서 fold에 따른 일관된 성능 향상은 확인되지 않았습니다. 반면 전처리와 896 x 896 입력을 함께 적용한 ConvNeXt V2-Large 모델은 논문에서 Accuracy 0.98, Macro-F1 0.85, MCC 0.81을 기록하였습니다. 평가는 BRSET 내부 환자 단위 3-fold 교차검증이며, 전처리와 해상도의 개별 효과를 분리한 결과는 아닙니다.

현재 세 연구 노트북과 일부 전처리·AutoMorph 수정 코드를 공개했으며, 논문의 모든 결과를 처음부터 재현하는 패키지는 아직 아닙니다. BRSET 원본 이미지와 환자 단위 자료는 제공하지 않으며, 데이터는 PhysioNet의 승인 절차를 통해 별도로 확보해야 합니다.

