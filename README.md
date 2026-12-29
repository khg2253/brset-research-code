# BRSET Research Code

**Vascular information and image preprocessing for three-class diabetic retinopathy classification.**

Research repository associated with the master's thesis:

> **Evaluating vascular information utility and image preprocessing for improving diabetic retinopathy classification in fundus images**  
> 안저이미지의 혈관 정보 활용성 검토 및 이미지 전처리를 통한 당뇨망막병증 분류 성능 개선

**Author:** Hyeong-Gyu Kim (김형규)  
**Affiliation:** Department of Statistics, Graduate School, Chungbuk National University, Republic of Korea  
**Thesis manuscript date:** February 2027

## What this release contains

This is a **partial release of research code related to the thesis**. It contains three experiment notebooks, seven Python scripts for input preparation and optic-disc remeasurement, dependency lists, and an example configuration. The uploaded notebooks include experiments whose architectures or input conditions differ from the final thesis experiments.

The source at [commit 35fc4ce](https://github.com/khg2253/brset-research-code/commit/35fc4ce09b4b3900c92cbea323b76ce9f4c5a614) was compared with the current thesis manuscript. This review checked source code, configuration, inputs, and evaluation logic. **Training was not rerun, and the thesis results have not been reproduced from this repository.**

BRSET images, patient-level tables, generated image arrays, prediction records, and model checkpoints are not included. Authorized dataset access is required separately.

## Research overview

The thesis investigates whether vascular information adds predictive value to fundus-image classification, and whether retinal normalization, illumination/color correction, and higher-resolution input improve fundus-only classification.

| Item | Thesis study |
| --- | --- |
| Dataset | Brazilian Multilabel Ophthalmological Dataset (BRSET) |
| Original dataset | 16,266 photographs from 8,524 patients |
| Analysis cohort | 15,216 photographs from 8,340 patients after 1,050 exclusions |
| Target | Normal, NPDR, and PDR |
| Main backbone | ConvNeXt V2-Large |
| Evaluation | Patient-level 3-fold cross-validation; validation Macro-F1 selects the model |
| Main metrics | Macro-F1, accuracy, and Matthews correlation coefficient (MCC) |

The ICDR grades are grouped as follows. The uploaded classifiers expect an existing `DR_3class` label; this table describes the intended mapping, rather than an included raw-label conversion script.

| ICDR grade(s) | `DR_3class` | Study class |
| --- | --- | --- |
| 0 | 0 | Normal: no diabetic retinopathy |
| 1, 2, 3 | 1 | Non-proliferative diabetic retinopathy (NPDR) |
| 4 | 2 | Proliferative diabetic retinopathy (PDR) |

Normal refers to the diabetic retinopathy label and does not imply the absence of other ocular conditions.

## How the published code corresponds to the thesis

| Thesis component | Related published files | Correspondence established by source review |
| --- | --- | --- |
| Vascular extraction and the 42 selected measurements | [ODfix](Code/etc/Extraction_Preprocessing/ODfix/) and [common.py](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/common.py) | Remeasurement and selection utilities are included. The initial AutoMorph segmentation is external. The exact historical cohort and measurement outputs are not verified. |
| Repeated Kruskal-Wallis analysis, Table 6 and appendices | No corresponding statistical-analysis notebook in this release | The thesis procedure selects one image per patient, samples 100 patients per class, and repeats the analysis 100 times. This procedure is not implemented by the three uploaded training notebooks. |
| Three ConvNeXt V2 vascular-fusion conditions, Table 7 | [896 optic-disc/probability experiment](Code/2.%20abligation/ConvNeXtV2_Fundus_OD_Probability_Features_3Fold_896.ipynb) | Related experiment, with four different conditions, optic-disc crops, a probability-map branch, and a different feature embedding. It is not the Table 7 implementation. |
| Retinal normalization and Gaussian color/illumination correction | [preprocessing.py](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/preprocessing.py) | The algorithm follows the described approach: retinal circle estimation, target radius 400, mask-aware local mean, Gaussian sigma about 13.3, contrast factor 4, and offset 127.5. This structural match does not establish that it generated the exact thesis images. |
| Raw 224 versus preprocessed 896, Table 8 and Figure 16 | [896 preprocessing comparison](Code/3.%20preprocessing_comparison/ConvNeXtV2_Raw_Preprocessed_PreprocessedOD_3Fold_896.ipynb) | Related experiment: raw 896, preprocessed 896, and preprocessed 896 plus an optic-disc crop. The thesis's raw 224 ConvNeXt V2 baseline is absent. |
| Additional Swin-L experiment | [Swin-L 224 notebook](Code/4.%20swinl_224/SwinL_224_Fundus_Vessel_Features_3Fold.ipynb) | Uses the same three broad input categories, but a Swin-L backbone and cross-attention fusion. It is separate from the final ConvNeXt V2 experiments. |

### Important experimental differences

- **Vascular fusion:** the thesis describes three conditions with 256-dimensional image and measurement branches, concatenation, and dropout 0.2. The uploaded 896 experiment uses `fundus_only`, `fundus_od`, `fundus_od_vessel`, and `fundus_od_vessel_features`. Its quantitative branch maps 42 measurements to **32 dimensions**, its image branches use 256 dimensions, and dropout is 0.1. The last condition consequently combines 800 dimensions, rather than the thesis's 768-dimensional three-branch configuration.
- **Input comparison:** the published preprocessing notebook resizes raw images to **896 x 896**, and its protocol checks require 896. Changing the configuration alone does not supply the missing raw 224 baseline. The additional optic-disc branch uses a 512 x 512 crop and is not part of the thesis's two-condition final comparison.
- **Batch settings:** the thesis final comparison specifies batch size 4 with accumulation 4. The uploaded ConvNeXt notebooks start at batch size 2 with accumulation 8; both have an effective batch size of 16. The optic-disc experiment also enables GPU tuning that can change the physical batch and accumulation settings. Equal effective batch size does not establish an identical historical run.
- **Swin-L training:** the execution cell requests 60 epochs, batch size 16, and dropout 0.1 through the function default. It selects the best validation Macro-F1 checkpoint but has **no early-stopping condition**. Its image fusion uses cross-attention and its image augmentations are sampled separately for the fundus and vessel views.

## Order of the research in the thesis

The methods describe the following logical sequence:

1. Obtain BRSET and the labels; define the Normal/NPDR/PDR classification task.
2. Extract AutoMorph vessel and optic-disc information, apply quality control, and define the common analysis cohort.
3. Compare the 42 vascular measurements between disease groups using repeated patient-level sampling and Kruskal-Wallis tests.
4. Compare fundus-only, fundus + vessel, and fundus + vessel + measurements using matched patient-level folds (Table 7).
5. Normalize retinal size and position, apply mask-aware Gaussian illumination/color correction, and prepare the higher-resolution fundus inputs.
6. Compare raw 224 and preprocessed 896 ConvNeXt V2 models on matched patient-level folds, then summarize metrics and confusion matrices (Table 8 and Figure 16).

The folder numbers `2.`, `3.`, and `4.` identify experiment groups. They do **not** mean that all three notebooks must be trained in that order.

## Order for the currently published utilities

The diagram shows data dependencies, not a complete executable pipeline. Dotted connections require input files or conversion code that is not included.

```mermaid
flowchart TD
    A["Authorized BRSET images and labels"] --> B["External AutoMorph: existing M0 and M2 outputs"]
    B --> C["ODfix: optic-disc selection and feature remeasurement"]
    C --> D["export_probabilities.py: vessel probability maps"]
    D --> E["prepare.py: aligned multiview NPZ inputs"]
    D -. "Missing manifests and crop-geometry preparation" .-> F["896 optic-disc / probability experiment"]
    E -. "Missing manifest and split adapters" .-> G["896 preprocessing comparison"]
    B -. "Separate cleaned labels and binary vessel inputs" .-> H["Swin-L 224 experiment"]
```

### 1. Prepare the external inputs

Keep the authorized BRSET images and label tables locally. The utilities expect an existing AutoMorphalyzer checkout, model weights where needed, and chunk outputs including `M0/images`, `M0/crop_info.csv`, and the M2 binary-vessel, artery/vein, and optic-disc masks. The initial segmentation runner and raw-label preparation are not included here.

### 2. Remeasure optic-disc and vascular features

Use [run_chunks_odfix.py](Code/etc/Extraction_Preprocessing/ODfix/Breset/run_chunks_odfix.py). It calls the included `measure_odfix.py` and `od_select.py` while importing additional measurement/preprocessing modules from the external AutoMorphalyzer checkout.

Configure `--project-root`, `--automorph-dir`, and a separate `--output-root`. Without `--execute`, the runner inventories existing inputs. With `--execute`, it remeasures existing segmentations and writes feature tables, corrected labels, and quality-control summaries. It does not perform the initial segmentation. The output table is broader than the selected 42 features; downstream code chooses the 42 columns.

### 3. Configure the cohort and export probabilities

Copy [config.example.json](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/config.example.json) to a local configuration, set `project_root`, and review all input paths and exclusion rules. The example's `split_mode` is `baseline` and expects a historical `baseline_split` CSV that is not supplied. Its `known_bad_ids` list is empty. Using `split_mode="patient"` instead creates a new single train/validation/test split; it does not recover the thesis's historical folds.

[export_probabilities.py](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/export_probabilities.py) reads this configuration and existing M0 images, and requires ten local AutoMorph binary-segmentation weight files. It averages their sigmoid probabilities and writes per-image 912 x 912 probability NPZ files and provenance metadata. It does not reconstruct probabilities from binary vessel PNGs.

Both this script and `prepare.py` accept `--config`; omitting `--execute` selects their inspection mode, which still requires the input files and dependencies.

### 4. Prepare aligned multiview inputs

[prepare.py](Code/etc/Extraction_Preprocessing/Multiview_Input_Generation/prepare.py) consumes the probability files, raw fundus images, crop information, and optic-disc measurements. It calls `preprocessing.py` and writes NPZ files containing `fundus`, `od`, and `vessel`, plus a manifest and preprocessing quality-control records.

The example configuration produces global 896 inputs, OD 384 crops with a radius multiple of 5, and vessel 448 inputs. The 896 training notebooks use OD 512 crops with a radius multiple of 3 and different input-manifest schemas. **These prepared outputs are not automatically interchangeable with all notebook inputs.**

### 5. Supply the missing manifests, geometry, and folds

This is the unresolved connection between the utilities and the training notebooks:

| Experiment | Files and fields expected by the source |
| --- | --- |
| 896 optic-disc/probability experiment | Repository-root `Data/BRSET_Splits/manifest.csv` with IDs, labels, 42 feature columns, raw image paths, source chunk, and corrected OD geometry; `Data/BRSET_Extracted_Features/feature_columns_42.csv` with `order` and `feature`; a vessel-probability directory; and notebook-local `Data/vessel_crop_geometry.csv`. |
| Same experiment: folds | Notebook-local `Data/cv_splits_3fold.csv` is loaded or generated by `make_or_load_splits`. Generation stratifies patients by their maximum DR class, uses seed 42, and reserves 15% of the remaining patients for validation. Generated folds are not proof of the historical thesis folds. |
| 896 preprocessing comparison | Notebook-local `Data/input_manifest.csv`, `Data/cv_splits_3fold.csv`, and `Data/source_geometry.json`; raw and preprocessed image paths relative to the repository root; and OD coordinates in the 896 preprocessed-image coordinate system. This notebook loads existing folds rather than generating them. |
| Swin-L 224 | A separate cleaned feature CSV, original fundus images, and AutoMorph binary-vessel images. Configure `BRSET_PROJECT_ROOT` or edit its path configuration. It generates its own patient-level folds after filtering the supplied data. |

`prepare.py` writes a manifest with `input_path` and a single `split` column. It does not create the preprocessing notebook's `input_manifest.csv`, `source_geometry.json`, or its three fold-role columns. No complete adapter for these formats is published. The scripts also use different directory names, including `Data/Brset` and `Data/BRSET_Splits`; paths must be configured explicitly on case-sensitive systems.

The preprocessing notebook checks for 15,216 images and 8,340 patients. The optic-disc experiment checks for 15,216 images, and Swin-L derives its cohort from the supplied files. Passing a count check alone does not establish that the same images or patients were selected as in the thesis.

### 6. Run the chosen experiment, then inspect its outputs

Once its required inputs exist, run the chosen notebook from top to bottom. For the optic-disc/probability notebook, start with its own directory as the working directory. The preprocessing notebook locates its experiment directory from its notebook filename. Swin-L uses its configured project root. These are separate experiments; one notebook's checkpoints are not prerequisites for the others.

The ConvNeXt notebooks save fold-level metrics, a mean/standard-deviation summary, selected checkpoints, and pooled out-of-fold (OOF) metrics. Swin-L saves its fold metrics, summary, split records, and OOF outputs. **Fold-mean metrics and metrics recomputed from pooled OOF predictions are different summaries** and should not be substituted for each other when matching a thesis table. Figure 16 in the thesis uses Fold 1, not the pooled OOF confusion matrix.

## Evaluation logic checked in the source

All three notebooks implement patient-level outer folds and inner validation, select checkpoints using validation Macro-F1, and evaluate the selected checkpoint on the held-out test partition. The feature-using experiments compute imputation and scaling statistics from the training partition. The notebooks include patient-overlap checks; the ConvNeXt notebooks also validate stored split membership.

These checks support the intended evaluation design. Without the historical manifests, folds, and run artifacts, they do not establish that the uploaded programs produced the reported thesis numbers or that different experiment directories use identical folds.

## Environment and verification scope

- Dependencies are listed beside the two ConvNeXt notebooks and input-generation utilities. `ODfix/verified_requirements.txt` records a separate environment snapshot; there is no single verified environment for the entire repository, and Swin-L has no dedicated requirements file.
- ODfix and the input-generation scripts use POSIX features such as `fcntl` and process-group handling. They are not portable to native Windows as written; use a compatible POSIX environment, such as Linux/WSL, or adapt those parts before running.
- Static review successfully parsed **all seven Python files and 27 code cells across three notebooks**. The example configuration is valid JSON, and all saved notebook outputs are empty. The explicit 42 feature names in Swin-L match the ordered selection in `common.py`.
- No dependency installation, dataset processing, GPU training, inference, or numerical reproduction was performed as part of this source review. Syntax validation does not establish runtime compatibility or model performance.

## Reference results from the thesis

The following tables retain the manuscript's reported results. They are **reference results from the thesis, not benchmarks reproduced using the uploaded notebooks**.

### Vascular information: thesis Table 7

| Thesis input configuration | Fold 1 Macro-F1 | Fold 2 Macro-F1 | Fold 3 Macro-F1 | Mean Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Fundus only | 0.81 | 0.79 | 0.81 | 0.80 |
| Fundus + vessel image | 0.84 | 0.78 | 0.82 | 0.81 |
| Fundus + vessel image + vascular measurements | 0.82 | 0.80 | 0.80 | 0.81 |

The thesis uses ConvNeXt V2-Large, 256-dimensional branches, and dropout 0.2 for this comparison. Neither the four-condition 896 notebook nor the Swin-L cross-attention notebook exactly implements this protocol. The exploratory vascular analysis reports that 13 of 42 measurements met p < 0.05 in at least 95 of 100 balanced subsamples; that statistical-analysis code is not included in this release.

### Combined preprocessing and resolution: thesis Table 8

| Thesis fundus-only input | Accuracy | Macro-F1 | MCC |
| --- | ---: | ---: | ---: |
| Raw, 224 x 224 | 0.96 | 0.81 | 0.74 |
| Preprocessed, 896 x 896 | **0.98** | **0.85** | **0.81** |

Values are rounded as reported in the manuscript. Its final comparison uses AdamW, learning rate 0.00001, weight decay 0.01, dropout 0.1, class-weighted Focal Loss with gamma 2, batch size 4 with accumulation 4, a maximum of 60 epochs, and early stopping after seven epochs without validation Macro-F1 improvement.

Both preprocessing and resolution change in this thesis comparison, so their individual effects are not isolated. The raw 896 condition in the uploaded notebook should not be labeled as the raw 224 row above.

## What remains for exact reproduction

The missing public procedures include raw-label preparation, the exact cohort/exclusion rules, adapters for the notebook-specific manifests, the repeated statistical analysis, the thesis's exact ConvNeXt three-condition fusion model, and its raw 224 baseline. A fold generator is included in the optic-disc experiment, but whether its generated splits match the historical thesis splits remains unverified. The provenance of the exact preprocessed 896 inputs and the correspondence between run summaries and each thesis table also remain to be established.

The useful next additions are the relevant generation and experiment code, version information, and aggregate result summaries. Restricted images or patient-level records should continue to be obtained through the authorized dataset workflow rather than distributed in this repository.

## Data access, references, and licensing

Obtain BRSET from the [official PhysioNet project](https://physionet.org/content/brazilian-ophthalmological/) and follow its credentialing, training, and data use agreement requirements. This repository does not grant data access. The [PhysioNet agreement](https://physionet.org/content/brazilian-ophthalmological/view-dua/1.0.1/) addresses sharing research code when results are openly disseminated; this README does not establish that every result's code has been released.

When using the underlying resources, cite their original work and the exact dataset version used. The thesis manuscript does not specify the PhysioNet release version.

1. Nakayama, L. F., et al. (2024). **BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos.** *PLOS Digital Health*, 3(7), e0000454. [Paper](https://doi.org/10.1371/journal.pdig.0000454).
2. **A Brazilian Multilabel Ophthalmological Dataset (BRSET).** *PhysioNet*. [Dataset releases and version-specific citations](https://physionet.org/content/brazilian-ophthalmological/).
3. Zhou, Y., et al. (2022). **AutoMorph: Automated Retinal Vascular Morphology Quantification Via a Deep Learning Pipeline.** *Translational Vision Science & Technology*, 11(7), 12. [Paper](https://doi.org/10.1167/tvst.11.7.12).
4. Woo, S., et al. (2023). **ConvNeXt V2: Co-Designing and Scaling ConvNets With Masked Autoencoders.** *CVPR*, 16133-16142.

The ODfix directory includes an Apache 2.0 license file associated with its upstream code. Project provenance notes identify the external checkout as [AutoMorphalyzer](https://github.com/jaburke166/AutoMorphalyzer) at commit `e68843e2d3bc7f8585b6db34e29e2dfae68c7545`, with possible local modifications. That external checkout and its weights were not compared or executed in this review; their provenance and terms still need to be checked. No repository-wide code license has been added.

This study evaluates internal BRSET test folds; generalization to other populations and imaging systems has not been established. Vascular measurements depend on segmentation quality. The project has not been validated for clinical deployment.

## 한국어 안내: 논문과 공개 코드의 순서

논문의 연구 순서는 **BRSET 확보 → AutoMorph 추출·품질검토 → 42개 혈관지표 집단 차이 분석 → 혈관정보 결합 효과 비교 → 이미지 전처리 → 원본 224와 전처리 896의 최종 분류 성능 비교**입니다.

현재 공개 코드에서는 공통 준비 작업 후 각 실험으로 나뉩니다. 외부 AutoMorph 결과를 준비하고, `ODfix`로 혈관지표를 재측정한 뒤, 확률맵 생성과 다중 입력 전처리를 수행합니다. 그다음 각 노트북이 요구하는 입력 목록·좌표·환자 분할 형식을 맞춰야 합니다. **이 연결 작업을 모두 수행하는 코드가 아직 포함되어 있지 않아, 폴더 숫자대로 실행하는 것만으로 전체 논문을 재현할 수는 없습니다.**

- `2. abligation`: 시신경유두 확대와 혈관 확률맵을 포함한 ConvNeXt V2의 4조건 추가 실험입니다. 논문 표 7의 3조건 모델과 입력·특징 차원·dropout이 다릅니다.
- `3. preprocessing_comparison`: 원본 896, 전처리 896, 전처리+시신경유두 확대를 비교합니다. 논문 표 8의 원본 224 기준 모델은 포함되어 있지 않습니다.
- `4. swinl_224`: Swin-L과 cross-attention을 사용하는 별도 실험입니다. 논문의 최종 ConvNeXt V2 기준 모델을 대신하지 않습니다.

따라서 현재 저장소는 논문 관련 코드의 **부분 공개본**입니다. README의 성능 수치는 논문 보고값이며, 이번 검토에서 학습을 다시 실행하거나 해당 수치를 재현한 것은 아닙니다.
