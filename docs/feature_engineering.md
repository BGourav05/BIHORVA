# BIHORVA — Feature Engineering Documentation

## Overview
Phase 3 translates Phase 2 Exploratory Data Analysis (EDA) insights into reusable, physics-informed industrial features implemented in `src/features/build_features.py`.

All engineered features are derived **exclusively** from the five operational sensor parameters:
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

Identifiers (`UDI`, `Product ID`) and failure subtype flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are **never** used to compute features or passed as model input features. `Machine failure` is preserved if present in the DataFrame.

---

## Engineered Features: Formulas, Units & Rationale

### 1. `temp_diff`
- **Formula:**
  $$\text{temp\_diff} = \text{Process temperature [K]} - \text{Air temperature [K]}$$
- **Units:** Kelvin ($\text{K}$), numerically equivalent to Celsius temperature difference ($^\circ\text{C}$).
- **Industrial Rationale:** Phase 2 EDA showed strong thermal coupling between air and process temperatures ($r = +0.8761$), while failure records showed air temperature rising faster ($+0.91\text{ K}$) than process temperature ($+0.29\text{ K}$). A shrinking thermal gradient reduces cooling efficiency and signals heat-dissipation stress.

### 2. `mechanical_power_kw`
- **Formula:**
  $$\text{mechanical\_power\_kw} = \frac{\text{Torque [Nm]} \times \text{Rotational speed [rpm]} \times 2\pi}{60000}$$
- **Derivation:** Angular velocity $\omega = \frac{2\pi \times \text{RPM}}{60}\text{ rad/s}$, mechanical power in Watts $P_{\text{W}} = \tau \cdot \omega$, and $P_{\text{kW}} = P_{\text{W}} / 1000$.
- **Units:** Kilowatts ($\text{kW}$).
- **Industrial Rationale:** Rotational speed and torque exhibit strong inverse correlation ($r = -0.8750$). Multiplying them captures true mechanical power load, helping separate safe high-speed/low-torque or low-speed/high-torque regimes from power-overload regimes.

### 3. `torque_wear_interaction`
- **Formula:**
  $$\text{torque\_wear\_interaction} = \text{Torque [Nm]} \times \text{Tool wear [min]}$$
- **Units:** Newton-meter minutes ($\text{Nm} \cdot \text{min}$).
- **Industrial Rationale:** Phase 2 EDA revealed that failed machines had $+26.59\%$ higher mean torque and $+34.76\%$ higher mean tool wear. High cutting torque applied to a heavily worn tool creates compounding mechanical overstrain.

### 4. `wear_per_torque`
- **Formula:**
  $$\text{wear\_per\_torque} = \begin{cases} \dfrac{\text{Tool wear [min]}}{\text{Torque [Nm]}}, & |\text{Torque [Nm]}| > 10^{-12} \\ 0.0, & |\text{Torque [Nm]}| \le 10^{-12} \end{cases}$$
- **Units:** Minutes per Newton-meter ($\text{min}/\text{Nm}$).
- **Industrial Rationale:** Normalizes accumulated tool wear against instantaneous torque load, highlighting high-wear conditions occurring under light or abnormal torque regimes.

---

## Assumptions & Limitations

1. **Zero / Near-Zero Torque Guard:** When `|Torque [Nm]| <= 1e-12`, `wear_per_torque` is assigned `0.0` instead of dividing by zero. This prevents `inf`, `-inf`, and `NaN` values, though it assumes zero-torque readings represent unloaded/idle states where wear-per-load is non-informative.
2. **Strict Input Validation:** `build_features(df)` rejects empty DataFrames, missing required sensor columns, boolean or non-numeric sensor columns, `NaN` values, and `inf` values. Upstream pipelines must impute or filter corrupted sensor rows before calling `build_features`.
3. **Instantaneous Row-Wise Computation:** All four features operate row-by-row without rolling time windows, because the AI4I 2020 dataset logs independent product cycles rather than fixed-interval continuous telemetry.
4. **Leakage Prevention:** Although `build_features(df)` preserves all original columns in the returned DataFrame (and in `data/processed/engineered_features.parquet`), `select_model_features(df)` restricts model inputs strictly to `MODEL_FEATURE_COLUMNS` (the 5 operational sensors + 4 engineered features).
