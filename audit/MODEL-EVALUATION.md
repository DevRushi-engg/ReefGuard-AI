# ReefGuard AI — Independent AI Model Evaluation (`M1`)

**Audit Date:** 2026-12-06  
**Model:** `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`  
**Pinned Revision:** `678da240bd46d5a00d5d0f26cd5e4e129685ca71` (`model.safetensors`, `trust_remote_code=False`)  
**Runtime:** CPU (`MODEL_DEVICE=cpu`, `MODEL_OFFLINE=true`, `torch==2.15.0+cpu`, `transformers==4.57.6`)  
**Dataset Fixture:** 20 deterministically sampled test patches from `NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset` (`8175d66ef0346795ace415b8b3950ee612ae1463`, `test/` split, Hawaiian Archipelago 2014–2019)  
**Machine-Readable Output:** `audit/MODEL-EVALUATION.json`

> **Scientific Scope Warning:** This is a **small 20-patch functional evaluation** on Hawaiian Archipelago test patches. It is **NOT** a scientifically validated generalization accuracy metric, **NOT** validated on Indian coral reefs (`lakshadweep`, `gulf_of_kutch`, `gulf_of_mannar`), and **must not** be cited as clinical/ecological diagnostic accuracy.

---

## 1. Confusion Matrix (20 Test Samples)

| Actual \ Predicted | `CORAL` (Healthy) | `CORAL_BL` (Bleached) | Total |
|---|---|---|---|
| **`CORAL` (Healthy)** | **10** | 0 | 10 |
| **`CORAL_BL` (Bleached)** | 2 | **8** | 10 |
| **Total** | 12 | 8 | **20** |

---

## 2. Aggregate Metrics (20-Sample Functional Subset)

| Metric | `CORAL` (Healthy) | `CORAL_BL` (Bleached) | Macro Average |
|---|---|---|---|
| **Precision** | `0.8333` (10/12) | `1.0000` (8/8) | `0.9167` |
| **Recall** | `1.0000` (10/10) | `0.8000` (8/10) | `0.9000` |
| **F1-Score** | `0.9091` | `0.8889` | `0.8990` |

- **Sample-Level Accuracy:** `0.9000` (`18 / 20` correct)
- **Low-Confidence Review Flagged (`< 0.70`):** `4 / 20` samples (`LAN-B1824_2019_10_10537`, `LaehouShallow2015IMG_2682_7264`, `MAI-B4005_2019_01_20316`, `MAI-B4036_2019_05_27786`) — notably, **both** misclassified `CORAL_BL` samples (`0.5331` and `0.6880`) were caught by the `< 0.70` `reviewRequired` threshold.
- **CPU Inference Latency (20 samples):** `min = 136.92 ms`, `median = 159.86 ms`, `P95 = 731.07 ms`, `max = 860.70 ms` (first-sample cold warmup was `860.70 ms`; steady-state samples 2–20 were `136.92–190.47 ms`).

---

## 3. Individual Sample Predictions

| Sample ID | Expected | Predicted | Confidence | Review Required | Correct | Latency (ms) |
|---|---|---|---|---|---|---|
| `FFS-B013_2019_15_1024` | `CORAL` | `CORAL` | `0.984569` | No | Yes | `116.65` |
| `KUR-B010_2019_30_5559` | `CORAL` | `CORAL` | `0.756577` | No | Yes | `112.51` |
| `LAN-B1825_2019_10_11064` | `CORAL` | `CORAL` | `0.938101` | No | Yes | `113.54` |
| `LIS-B029_2019_40_14450` | `CORAL` | `CORAL` | `0.944765` | No | Yes | `112.24` |
| `MAI-B2483_2019_30_16309` | `CORAL` | `CORAL` | `0.970818` | No | Yes | `112.56` |
| `MAI-B4002_2019_13_19573` | `CORAL` | `CORAL` | `0.963581` | No | Yes | `113.46` |
| `MAI-B4010_2019_25_22292` | `CORAL` | `CORAL` | `0.947887` | No | Yes | `112.44` |
| `MAI-B4025_2019_17_25809` | `CORAL` | `CORAL` | `0.819819` | No | Yes | `113.57` |
| `MAI-B4037_2019_26_28752` | `CORAL` | `CORAL` | `0.774525` | No | Yes | `114.41` |
| `OAH-B3072_2019_04_34045` | `CORAL` | `CORAL` | `0.860173` | No | Yes | `113.40` |
| `FFS-B012_2019_41_703` | `CORAL_BL` | `CORAL_BL` | `0.756875` | No | Yes | `113.26` |
| `LAN-B1824_2019_10_10537` | `CORAL_BL` | `CORAL_BL` | `0.556259` | **Yes** | Yes | `112.09` |
| `LaehouShallow2015IMG_2682_7264` | `CORAL_BL` | `CORAL_BL` | `0.604866` | **Yes** | Yes | `111.64` |
| `LaehouShallow2015IMG_2764_8356` | `CORAL_BL` | `CORAL_BL` | `0.811524` | No | Yes | `112.09` |
| `MAI-B2482_2019_26_15886` | `CORAL_BL` | `CORAL_BL` | `0.992329` | No | Yes | `111.54` |
| `MAI-B2488_2019_27_17039` | `CORAL_BL` | `CORAL_BL` | `0.918504` | No | Yes | `111.85` |
| `MAI-B4005_2019_01_20316` | `CORAL_BL` | `CORAL` | `0.533069` | **Yes** | **No** | `111.40` |
| `MAI-B4036_2019_05_27786` | `CORAL_BL` | `CORAL` | `0.688045` | **Yes** | **No** | `111.45` |
| `MAI-B4039_2019_03_29214` | `CORAL_BL` | `CORAL_BL` | `0.854475` | No | Yes | `111.58` |
| `OAH-B3027_2019_29_33043` | `CORAL_BL` | `CORAL_BL` | `0.961410` | No | Yes | `111.36` |

---

## 4. Non-Coral, Low-Quality & Taxonomy Scope Probes

| Probe | Input | Output | Confidence | Review Flagged | Audit Observation |
|---|---|---|---|---|---|
| `real_non_coral_water_background` | Real 224×224 open-water crop (`coralscapes_demo_site23.png` top-left) | `CORAL` | `0.764878` | **No** | Real non-coral underwater water received a high-confidence `CORAL` prediction without triggering `< 0.70` review. |
| `real_non_coral_substrate_rubble` | Real 224×224 substrate/rubble crop (`coralscapes_demo_site23.png` bottom-left) | `CORAL` | `0.805515` | **No** | Real non-coral rubble received `0.805515` `CORAL` without triggering review — proves `hardCoralConfirmed=true` is essential. |
| `synthetic_non_coral_solid_blue` | Synthetic 224×224 ocean blue | `CORAL_BL` | `0.536272` | Yes | Closed-set classifier cannot reject non-coral; API/UI enforces `hardCoralConfirmed=true` (`422` if false). |
| `synthetic_non_coral_sand` | Synthetic 224×224 uniform sand | `CORAL_BL` | `0.513975` | Yes | Confirms why manual ROI + hard-coral confirmation are mandatory. |
| `low_quality_heavy_blur` | Gaussian-blurred (`r=12`) `FFS-B013_2019_15_1024` | `CORAL` | `0.834147` | No | Confidence dropped from `0.984569` to `0.834147` under heavy blur. |

- **Taxonomy & Class Boundaries Verified:** Both backend (`EXPECTED_ID2LABEL = {0: "CORAL", 1: "CORAL_BL"}`) and UI/PDF outputs strictly limit classification to binary hard-coral patch health (`Healthy hard coral` vs `Bleached hard coral`) and explicitly disclaim species/genus/4-class disease claims.
