# Wine Quality Estimation

This project predicts wine quality using machine learning regression algorithms based on the physicochemical properties of red and white wines.

The objective is to compare multiple regression models, identify the most influential features and estimate wine quality on a scale of 0–10.

## Dataset

Dataset source: [UCI Wine Quality Dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)

- Original samples: 6,497
- Duplicate records removed: 1,177
- Final samples: 5,320
- Input features: 12
- Target variable: Quality

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## Project Workflow

### 1. Data Preprocessing

- Combined red and white wine datasets.
- Created a new feature to identify wine color.
- Checked for missing values.
- Identified and removed duplicate records.
- Detected potential outliers using the IQR method.
- Performed categorical encoding.

### 2. Exploratory Data Analysis

- Descriptive statistics
- Boxplots
- Histograms
- Countplots
- Correlation analysis
- Correlation heatmaps

### 3. Model Training

Three regression algorithms were implemented:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

The dataset was divided into 80% training data and 20% testing data.

Five-fold cross-validation was performed to compare model performance.

### 4. Hyperparameter Tuning

GridSearchCV was used to optimize Random Forest parameters.

The following hyperparameters were evaluated:

- n_estimators
- max_depth
- min_samples_leaf

A total of 18 different parameter combinations were evaluated using five-fold cross-validation.

## Model Performance

| Model | MAE | RMSE | R² Score | Mean CV R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.5602 | 0.7208 | 0.3090 | 0.3011 |
| Decision Tree | 0.5720 | 0.7339 | 0.2836 | 0.2568 |
| **Random Forest** | **0.5082** | **0.6639** | **0.4138** | **0.3701** |

Random Forest achieved the best overall performance.

The tuned Random Forest achieved a mean cross-validation R² score of 0.3646. Therefore, the original Random Forest was selected as the final model.

## Feature Importance

The five most influential features identified by the Random Forest model were:

| Feature | Importance |
|---|---:|
| Alcohol | 26.4% |
| Volatile Acidity | 11.5% |
| Free Sulfur Dioxide | 9.4% |
| Sulphates | 8.3% |
| Total Sulfur Dioxide | 7.4% |

## Key Findings

- Alcohol had the strongest positive correlation with wine quality.
- Density had the strongest negative correlation with wine quality.
- Most wine samples had quality scores of 5 or 6.
- Random Forest outperformed Linear Regression and Decision Tree Regression.
- The model experienced difficulty predicting extreme quality scores due to limited observations.
- Feature importance describes model behaviour and does not establish causation.

## Repository Structure

| File | Description |
|---|---|
| Wine_Quality_GitHub.ipynb | Complete machine learning notebook |
| wine_quality_model.pkl | Trained Random Forest model |
| requirements.txt | Required Python libraries |
| README.md | Project documentation |

## Installation

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## How to Run

1. Download the dataset from the UCI Machine Learning Repository.
2. Open the notebook in Google Colab.
3. Upload `winequality-red.csv` and `winequality-white.csv` to the `/content/` directory.
4. Run all cells sequentially.

## Model Saving and Loading

The trained model was saved using Joblib for future predictions.

```python
import joblib

model = joblib.load("wine_quality_model.pkl")
```

The model expects 12 input features with wine color encoded as:

- Red wine: 0
- White wine: 1

## Limitations

- Unequal distribution of wine quality scores.
- Limited samples representing extremely high and low quality wines.
- Wine quality ratings involve subjective human evaluation.
- Test results were inspected during development, so independent validation would strengthen the evaluation.

## Future Improvements

- Advanced feature engineering.
- Experimenting with XGBoost and LightGBM.
- Further hyperparameter optimization.
- Model deployment using FastAPI.
- Development of an interactive prediction interface using Streamlit.

## Conclusion

The Random Forest Regressor achieved the best performance with an MAE of 0.5082, RMSE of 0.6639 and R² score of 0.4138.

The project demonstrates the complete machine learning workflow, including data preprocessing, exploratory data analysis, model training, cross-validation, hyperparameter tuning, evaluation, feature importance analysis and model persistence.

## Dataset Reference

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009).

[Wine Quality Dataset — UCI Machine Learning Repository](https://doi.org/10.24432/C56S3T)
