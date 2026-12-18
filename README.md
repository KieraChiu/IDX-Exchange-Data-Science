# California Single-Family Home Sale Price Prediction

**IDX Exchange Data Science Internship**

## Project Overview

This project develops and evaluates automated valuation models (AVMs) for predicting the final sale price (`ClosePrice`) of California single-family residences using property characteristics, location, and engineered geographic and temporal features.

The workflow includes exploratory data analysis, data cleaning, feature selection, leakage-aware preprocessing, rolling-origin validation, baseline modeling, feature engineering, and hyperparameter tuning.

**Best-performing model:** Tuned XGBoost achieved a held-out R² of **0.8952**, median absolute percentage error (MdAPE) of **7.70%**, and **60.39%** of predictions within 10% of actual sale prices.

## Dataset Source and Scope

- **Data provider:** California Regional Multiple Listing Service (CRMLS), supplied through IDX Exchange.
- **Source files:** Monthly `CRMLSSoldYYYYMM*.csv` files.
- **Data coverage:** January 2024 – April 2026 (28 months).
- **Initial dataset:** 615,707 records.
- **Single-family residential properties:** 309,735 records before cleaning.
- **Cleaned dataset:** 308,903 transactions and 89 columns.
- **Prediction target:** `ClosePrice` in US dollars.
- **Property type:** Residential.
- **Property subtype:** SingleFamilyResidence.
- **Additional geographic data:** [California School District Areas 2024–25](https://data.ca.gov/dataset/california-school-district-areas-2024-25/resource/7dfaf005-58eb-45db-93b1-7aff091b2172).

The project evaluates historically closed transactions. Its results do not establish production accuracy for off-market properties.

## Repository Workflow

| **Notebook**                  | **Purpose**                                                                                         |
| ----------------------------- | --------------------------------------------------------------------------------------------------- |
| 01_exploration.ipynb          | Exploratory data analysis, data quality assessment, and property market trends.                     |
| 02a_preprocessing.ipynb       | Data cleaning, feature selection, and chronological partitioning.                                   |
| 02b_preprocessing.ipynb       | Preprocessing pipeline development and training window selection through rolling-origin validation. |
| 03_baseline_model.ipynb       | Development and evaluation of a log-transformed Linear Regression baseline.                         |
| 04a_feature_engineering.ipynb | Property, temporal, and geographic feature engineering.                                             |
| 04b_model_comparison.ipynb    | Decision Tree and Random Forest hyperparameter tuning and model comparison.                         |
| 05_advanced_models.ipynb      | XGBoost and LightGBM hyperparameter tuning and advanced model comparison.                           |
| 06_evaluation.ipynb           | Final model evaluation and prediction error analysis across property segments.                      |

## Data Preprocessing

The preprocessing workflow prepares the property transaction dataset for consistent and leakage-aware model development.

- Filter the dataset to single-family residential properties.
- Remove duplicate transactions and invalid target values.
- Handle invalid numerical feature values.
- Restore appropriate numerical, categorical, and chronological data types.
- Select relevant property characteristics and geographic predictors.
- Establish chronological training, validation, and testing partitions.
- Apply training-derived outlier thresholds.
- Perform numerical and categorical missing-value imputation.
- Apply numerical transformations and categorical encoding.
- Evaluate candidate historical training windows through rolling-origin validation.

### Original Features

A total of **18 features** were selected for baseline model development.

| **Numerical Features** | **Categorical Features** |
| ---------------------- | ------------------------ |
| Latitude               | ViewYN                   |
| Longitude              | PoolPrivateYN            |
| LivingArea             | CountyOrParish           |
| ParkingTotal           | AttachedGarageYN         |
| YearBuilt              | City                     |
| BathroomsTotalInteger  | FireplaceYN              |
| BedroomsTotal          | NewConstructionYN        |
| GarageSpaces           | PostalCode               |
| LotSizeSquareFeet      | Levels_clean             |

The Linear Regression pipeline incorporates numerical imputation, standardization, transformations for skewed numerical features, categorical imputation, and one-hot encoding.

Tree-based and gradient boosting models utilize model-specific preprocessing pipelines.

## Feature Engineering

Five additional features were introduced to improve the representation of property characteristics, seasonality, and geographic location.

| **Feature**     | **Description**                                                                                       |
| --------------- | ----------------------------------------------------------------------------------------------------- |
| Property_Age    | Property age derived from the closing year and construction year.                                     |
| Bed_Bath_Ratio  | Ratio of bedrooms to bathrooms.                                                                       |
| Month_Sin       | Sine transformation of closing month.                                                                 |
| Month_Cos       | Cosine transformation of closing month.                                                               |
| School_District | School district identified through spatial matching of property coordinates with district boundaries. |

The expanded feature set consists of:

- 13 numerical features.
- 10 categorical features.
- 23 total predictors.

The engineered dataset contains 308,903 rows and 94 columns.

For production applications, property age and seasonal features should be calculated using the known valuation date rather than a future closing date.

## Chronological Validation and Testing

### Training Window Selection

Seven candidate historical training windows were evaluated through rolling-origin validation using Linear Regression:

- 1 month
- 3 months
- 6 months
- 9 months
- 12 months
- 15 months
- 18 months

Validation was conducted across January, February, and March 2026, resulting in 21 model fits.

The **18-month training window** was selected based on its highest mean validation R². The 12-month window achieved the lowest validation MdAPE, although the difference was marginal.

### Selected Training Window Performance

| **Metric** | **Mean Validation Performance** |
| ---------- | ------------------------------- |
| R²         | 0.8493                          |
| MAE        | $137,018.11                     |
| RMSE       | $225,081.52                     |
| MAPE       | 12.23%                          |
| MdAPE      | 8.80%                           |
| Within 10% | 55.38%                          |

### Final Dataset Partitions

| **Partition** | **Period**                | **Before Filtering** | **After Filtering** |
| ------------- | ------------------------- | -------------------- | ------------------- |
| Training      | October 2024 – March 2026 | 191,342              | 189,434             |
| Testing       | April 2026                | 12,467               | 12,330              |

The final training-derived price thresholds were $190,000 and $8,500,000, corresponding to the 0.5th and 99.5th percentiles of training sale prices.

These thresholds were applied to both training and testing partitions to maintain a consistent evaluation population.

### Leakage Prevention

- Chronological training and validation splits.
- April 2026 reserved for final testing.
- Training-derived outlier thresholds.
- Preprocessing parameters learned exclusively from training data within each modeling fold.
- Exclusion of `ClosePrice` and listing prices from the predictor set.
- Hyperparameter selection based on validation performance rather than final test performance.

## Models Evaluated

The following regression models were developed and evaluated:

- Linear Regression
- Decision Tree
- Random Forest
- Default XGBoost
- Tuned XGBoost
- Default LightGBM
- Tuned LightGBM

Linear Regression serves as the baseline model, while subsequent experiments investigate nonlinear relationships, ensemble learning, feature engineering, and gradient boosting.

## Model Performance

All models were evaluated on 12,330 held-out April 2026 property transactions.

| **Model**         | **R² ↑**   | **MAE ($) ↓**  | **RMSE ($) ↓** | **MAPE ↓** | **MdAPE ↓** | **Within 10% ↑** |
| ----------------- | ---------- | -------------- | -------------- | ---------- | ----------- | ---------------- |
| **Tuned XGBoost** | **0.8952** | **157,003.82** | **319,267.95** | **11.56%** | **7.70%**   | **60.39%**       |
| Tuned LightGBM    | 0.8910     | 160,242.53     | 325,626.48     | 11.80%     | 7.92%       | 58.74%           |
| Random Forest     | 0.8754     | 166,629.89     | 348,115.09     | 12.03%     | 7.93%       | 58.73%           |
| Linear Regression | 0.8464     | 184,931.09     | 386,465.57     | 13.36%     | 9.32%       | 52.69%           |
| Decision Tree     | 0.8263     | 202,442.15     | 411,007.15     | 14.79%     | 9.81%       | 50.79%           |
| Default XGBoost   | 0.8540     | 196,282.11     | 376,810.68     | 14.64%     | 10.29%      | 48.83%           |
| Default LightGBM  | 0.8476     | 200,552.19     | 384,927.38     | 14.93%     | 10.58%      | 47.76%           |

### Key Findings

- **Best-performing model:** Tuned XGBoost achieved the strongest predictive performance across all six reported evaluation metrics.
- **Explained variance:** Tuned XGBoost explains approximately 89.52% of the variation in held-out property sale prices.
- **Typical prediction error:** Tuned XGBoost achieved a MdAPE of 7.70%.
- **Prediction accuracy:** 60.39% of test properties were predicted within 10% of their actual sale price.
- **Improvement over Linear Regression:** Tuned XGBoost reduced MdAPE by 17.32%.
- **Improvement over Random Forest:** Tuned XGBoost reduced MdAPE by 2.83%, MAE by 5.78%, and RMSE by 8.29%.
- **LightGBM performance:** Tuned LightGBM marginally outperformed Random Forest in MdAPE while improving the remaining predictive performance metrics.
- **Hyperparameter tuning:** Tuning reduced MdAPE by 25.16% for XGBoost and 25.10% for LightGBM relative to their default configurations.
- **Overfitting:** Tuned XGBoost exhibited a larger training-to-testing performance gap than Tuned LightGBM but achieved superior held-out predictive performance.

Relative improvements are based on the saved model metrics before rounding.

The Linear Regression baseline uses 18 features, while the subsequent models use 23 features. Therefore, performance improvements cannot be attributed exclusively to model architecture.

## Hyperparameter Tuning

XGBoost and LightGBM configurations were evaluated through rolling-origin validation across February and March 2026.

A total of 10 configurations were evaluated, resulting in 20 model fits.

The hyperparameter tuning process investigated:

- Tree depth
- Learning rate
- Number of estimators
- Regularization
- Subsampling
- Target transformation

Configurations were selected using mean validation MdAPE as the primary evaluation metric, with MAE as a tie-breaker.

### Rolling-Origin Validation Results

| **Model**        | **Mean Validation MdAPE** | **Mean Validation R²** |
| ---------------- | ------------------------- | ---------------------- |
| Tuned XGBoost    | **7.7981%**               | **0.8885**             |
| Tuned LightGBM   | 7.9894%                   | 0.8857                 |
| Default XGBoost  | 10.4304%                  | 0.8487                 |
| Default LightGBM | 10.6113%                  | 0.8442                 |

## Evaluation Metrics

| **Metric** | **Description**                                                          |
| ---------- | ------------------------------------------------------------------------ |
| R²         | Proportion of variation in sale prices explained by the model.           |
| MAE        | Mean absolute prediction error in dollars.                               |
| RMSE       | Root mean squared prediction error in dollars, penalizing larger errors. |
| MAPE       | Mean absolute percentage prediction error.                               |
| MdAPE      | Median absolute percentage prediction error.                             |
| Within 10% | Percentage of predictions within 10% of the actual sale price.           |

**MdAPE** serves as the primary downstream model selection metric because it measures typical relative valuation error and is less sensitive to extreme prediction errors than MAPE.

### Prediction Error Analysis

Additional evaluation investigates model performance across different property price bands and geographic segments.

The baseline results indicate higher typical relative prediction errors for higher-priced properties. Updated price-band and geographic evaluation results should be generated using the latest prediction exports in Notebook 06.

## Execution Instructions

Run all notebooks sequentially from the project root.

1. `01_exploration.ipynb` — Explore the source dataset and identify relevant property characteristics.
2. `02a_preprocessing.ipynb` — Clean the dataset and select model features.
3. `02b_preprocessing.ipynb` — Develop preprocessing pipelines and select the historical training window.
4. `03_baseline_model.ipynb` — Train and evaluate the Linear Regression baseline.
5. `04a_feature_engineering.ipynb` — Generate additional property, temporal, and geographic features.
6. `04b_model_comparison.ipynb` — Train, tune, and compare Decision Tree and Random Forest.
7. `05_advanced_models.ipynb` — Train, tune, and compare XGBoost and LightGBM.
8. `06_evaluation.ipynb` — Conduct final model evaluation and segment-level prediction error analysis.

Verify that input and output paths are consistent across all notebooks before execution.

## Limitations

- Model performance is evaluated on a single held-out testing month.
- Reported metrics apply to a price-filtered subset of April 2026 transactions.
- Higher-priced properties may exhibit larger prediction errors.
- Geographic coverage is limited to the supplied CRMLS dataset.
- School district accuracy depends on property coordinate quality and geographic boundary coverage.
- Property age and seasonal features require adaptation to the known valuation date for production deployment.
- Differences in feature sets limit direct attribution of performance improvements to model architecture.
- Additional temporal validation is necessary to assess long-term generalization.

## Conclusion

This project demonstrates the effectiveness of machine learning techniques for automated residential property valuation. Through chronological validation, feature engineering, ensemble learning, and hyperparameter tuning, predictive performance improved relative to the Linear Regression baseline.

Tuned XGBoost achieved the strongest overall predictive performance, with an R² of 0.8952, MdAPE of 7.70%, and 60.39% of predictions within 10% of actual property sale prices.

These results establish a foundation for further development of automated valuation models, with additional opportunities to improve geographic generalization, prediction consistency, and performance across property price segments.



---



**Data Confidentiality:** Use of CRMLS and IDX Exchange data is subject to applicable access, licensing, and confidentiality restrictions. Restricted source datasets and transaction-level exports should not be committed to public repositories.

**Disclaimer:** This project was developed as part of a data science internship and does not constitute a certified property appraisal or guarantee of market value.
