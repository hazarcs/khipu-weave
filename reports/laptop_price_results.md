# LLM Feature Generation — Laptop Price Prediction Results

**Dataset:** `laptop_price.csv`  
**Task:** Regression — predict laptop price in euros  
**Split:** 75 / 25 train-test (977 train, 326 test, `random_state=42`)  
**Model:** Random Forest with imputation + ordinal encoding  
**Metric:** MAE (Mean Absolute Error, €) and R²

---

## Dataset Overview

Each row represents a laptop model. Original columns: Company, Product, TypeName, Inches,
ScreenResolution, Cpu, Ram, Memory, Gpu, OpSys, Weight. Target: `Price_euros`.

No cleaning step was applied — the dataset was already in usable shape.

---

## Step 1 — Baseline

No LLM steps. Random Forest trained directly on the original 11 columns.

| Variant  | MAE (€) | R²     |
|----------|---------|--------|
| Baseline | 205.43  | 0.7169 |

---

## Experiment 1 — Interactive Feature Discovery

The LLM was asked to suggest 5 candidate features. The user reviewed the suggestions
and selected which ones to add. All 5 were accepted.

### Features suggested and added

| # | Feature name            | Why the LLM proposed it |
|---|-------------------------|-------------------------|
| 1 | `Battery_Capacity_Wh`   | Battery capacity (Wh) directly affects mobility and price — larger batteries increase cost, especially in ultrabooks and gaming laptops |
| 2 | `Release_Year`          | Release year is a strong depreciation signal — newer models command a premium, older hardware loses value |
| 3 | `Has_Backlit_Keyboard`  | Backlit keyboards are common in mid-to-high-end laptops; helps distinguish budget machines from premium notebooks |
| 4 | `Refresh_Rate_Hz`       | Gaming laptops feature 120 Hz / 144 Hz screens; standard laptops have 60 Hz — a strong price differentiator |
| 5 | `Optical_Drive_Present` | Optical drive indicates older/bulkier chassis — helps distinguish legacy budget notebooks from modern ultrabooks |

### Cumulative prediction results

| Variant          | Added feature         | MAE (€) | R²     | Delta R² |
|------------------|-----------------------|---------|--------|----------|
| Baseline         | —                     | 205.43  | 0.7169 | —        |
| 1 added feature  | Battery_Capacity_Wh   | 205.82  | 0.7183 | +0.0014  |
| 2 added features | Release_Year          | 205.82  | 0.7156 | -0.0027  |
| 3 added features | Has_Backlit_Keyboard  | 207.35  | 0.7145 | -0.0011  |
| 4 added features | Refresh_Rate_Hz       | 205.11  | 0.7191 | +0.0046  |
| 5 added features | Optical_Drive_Present | 206.30  | 0.7176 | -0.0015  |

> Best variant: **4 added features** — MAE = 205.11 €, R² = 0.7191 (+0.0022 vs baseline)

---

## Experiment 2 — Automatic Feature Discovery (3 features)

No user input. The LLM automatically generated 3 features based on the existing columns.

### Features generated

| # | Feature name       | Type                        |
|---|--------------------|-----------------------------|
| 1 | `BatteryLifeHours` | Numerical (estimated hours) |
| 2 | `HasDedicatedGPU`  | Boolean                     |
| 3 | `ReleaseYear`      | Numerical (year)            |

### Cumulative prediction results

| Variant          | Added feature    | MAE (€) | R²     | Delta R² |
|------------------|------------------|---------|--------|----------|
| Baseline         | —                | 205.43  | 0.7169 | —        |
| 1 added feature  | BatteryLifeHours | 205.12  | 0.7194 | +0.0025  |
| 2 added features | HasDedicatedGPU  | 206.05  | 0.7143 | -0.0051  |
| 3 added features | ReleaseYear      | 205.18  | 0.7204 | +0.0061  |

> Best variant: **3 added features** — MAE = 205.18 €, R² = 0.7204 (+0.0035 vs baseline)

---

## Experiment 3 — Description-Informed Feature Discovery (7 features)

The user provided a dataset description before discovery. The LLM used this context
to generate more targeted features.

**Description provided:**
> "Laptop specifications dataset with brand, screen size, CPU, RAM, storage, GPU and OS.
> Target is price in euros."

### Features generated

| # | Feature name                | Type                        |
|---|-----------------------------|-----------------------------|
| 1 | `Battery_Life_Hours`        | Numerical (estimated hours) |
| 2 | `Release_Year`              | Numerical (year)            |
| 3 | `Has_Backlit_Keyboard`      | Boolean                     |
| 4 | `Total_Storage_Capacity_GB` | Numerical (GB)              |
| 5 | `Ports_Count_USB_TypeC`     | Numerical (count)           |
| 6 | `Is_Touchscreen`            | Boolean                     |
| 7 | `Pixel_Density_PPI`         | Numerical (PPI)             |

### Cumulative prediction results

| Variant          | Added feature               | MAE (€) | R²     | Delta R² |
|------------------|-----------------------------|---------|--------|----------|
| Baseline         | —                           | 205.43  | 0.7169 | —        |
| 1 added feature  | Battery_Life_Hours          | 200.96  | 0.7242 | +0.0073  |
| 2 added features | Release_Year                | 200.87  | 0.7256 | +0.0087  |
| 3 added features | Has_Backlit_Keyboard        | 201.89  | 0.7238 | +0.0069  |
| 4 added features | Total_Storage_Capacity_GB   | 202.10  | 0.7172 | +0.0003  |
| 5 added features | Ports_Count_USB_TypeC       | 198.27  | 0.7321 | +0.0152  |
| 6 added features | Is_Touchscreen              | 201.66  | 0.7245 | +0.0076  |
| 7 added features | Pixel_Density_PPI           | 201.80  | 0.7284 | +0.0115  |

> Best variant: **5 added features** — MAE = 198.27 €, R² = 0.7321 (+0.0152 vs baseline)

---

## Final Step — Exp 3 Features + Synthetic Augmentation

All 7 Exp 3 features were reused. 20 synthetic training rows were generated by the LLM
and appended to the training set before fitting.

### Cumulative prediction results

| Variant                 | Added feature / step        | MAE (€) | R²     | Delta R² |
|-------------------------|-----------------------------|---------|--------|----------|
| Baseline                | —                           | 205.43  | 0.7169 | —        |
| 1 added feature         | Battery_Life_Hours          | 200.96  | 0.7242 | +0.0073  |
| 2 added features        | Release_Year                | 200.87  | 0.7256 | +0.0087  |
| 3 added features        | Has_Backlit_Keyboard        | 201.89  | 0.7238 | +0.0069  |
| 4 added features        | Total_Storage_Capacity_GB   | 202.10  | 0.7172 | +0.0003  |
| 5 added features        | Ports_Count_USB_TypeC       | 198.27  | 0.7321 | +0.0152  |
| 6 added features        | Is_Touchscreen              | 201.66  | 0.7245 | +0.0076  |
| 7 added features        | Pixel_Density_PPI           | 201.80  | 0.7284 | +0.0115  |
| With synthetic examples | + 20 synthetic rows         | 200.46  | 0.7224 | +0.0055  |

> Augmentation improved over baseline but did not reach the best 5-feature result.
> Adding 20 synthetic rows introduced variance that slightly reduced R² from 0.7284 to 0.7224.

---

## Summary Comparison

| Experiment                       | Method               | Features | Best MAE (€) | Best R² | Delta R² |
|----------------------------------|----------------------|----------|--------------|---------|----------|
| Baseline                         | No LLM               | 0        | 205.43       | 0.7169  | —        |
| Exp 1 — Interactive              | User selects         | 5        | 205.11       | 0.7191  | +0.0022  |
| Exp 2 — Auto                     | LLM auto             | 3        | 205.18       | 0.7204  | +0.0035  |
| Exp 3 — Description-informed     | User describes       | 7        | 198.27       | 0.7321  | +0.0152  |
| Final — Exp 3 + Augmentation     | Features + synthetic | 7 + 20   | 200.46       | 0.7224  | +0.0055  |

> Winner: **Exp 3 (description-informed)** — largest gain in both MAE and R²

---

## Consistency Analysis (Exp 1 and Exp 2)

A consistency check was run on 100 training rows to detect label drift across batches.
Since the LLM processes rows in independent batches, the same feature can receive
different labels in different calls.

### Experiment 1

| Feature                 | Filled   | Errors | Unique values | Consistent?                            |
|-------------------------|----------|--------|---------------|----------------------------------------|
| `Battery_Capacity_Wh`   | 100/100  | 0      | 29            | No — Acer, Apple, Asus, Dell, HP       |
| `Release_Year`          | 100/100  | 0      | 4             | No — Acer, Apple, Asus, Dell, HP       |
| `Has_Backlit_Keyboard`  | 100/100  | 0      | 2             | No — Acer, Apple, Asus, Dell, HP       |
| `Refresh_Rate_Hz`       | 100/100  | 0      | 1             | Yes                                    |
| `Optical_Drive_Present` | 99/100   | 0      | 2             | No — Acer, Asus, Dell, HP, Lenovo      |

`Refresh_Rate_Hz` was consistent because the LLM returned a single value (60 Hz) for
all standard laptops, leaving no room for label variation.

### Experiment 2

| Feature            | Filled  | Errors | Unique values | Consistent?                       |
|--------------------|---------|--------|---------------|-----------------------------------|
| `BatteryLifeHours` | 90/100  | 10     | 20            | No — Acer, Apple, Asus, Dell, HP  |
| `HasDedicatedGPU`  | 90/100  | 10     | 2             | No — Acer, Apple, Asus, Dell, HP  |
| `ReleaseYear`      | 90/100  | 10     | 4             | No — Acer, Apple, Asus, Dell, HP  |

Exp 2 also had a 10% error rate (10/100 rows) where the LLM failed to return a value —
these were filled with `None` and handled by the imputer.

> Note: Exp 3 consistency analysis could not be completed due to API quota exhaustion
> during the analysis run. The main Exp 3 prediction results are unaffected.

---

## Key Findings

1. **Exp 3 (description-informed) produced the best results** — R² improved from
   0.7169 to 0.7321 (+2.1%), MAE dropped from 205.43 € to 198.27 € (−7.16 €).
   Providing a dataset description helped the LLM propose more relevant features.

2. **More features does not always mean better performance** — the best point in Exp 3
   was at 5 features. Adding features 6 and 7 degraded R² slightly, indicating overfitting
   or noise from less informative features.

3. **Augmentation did not improve over the best feature set** — 7 features + 20 synthetic
   rows (R²=0.7224) was worse than 5 features alone (R²=0.7321). For regression tasks
   with continuous targets, LLM-generated synthetic rows may add noise rather than
   useful signal.

4. **Label inconsistency is present in Exp 1 and Exp 2.** The same manufacturer
   received different values for the same feature across batches. This reduces
   feature quality for categorical outputs.

5. **Exp 2 had a 10% error rate** — 10 out of 100 rows failed to receive feature
   values in the consistency check, suggesting the auto-generated features (e.g.
   `BatteryLifeHours`) required knowledge the LLM could not reliably infer from
   the available columns alone.
