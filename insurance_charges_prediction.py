# Predicting Insurance Charges - source code (same as the notebook)


#  Predicting Insurance Charges
# **Machine Learning Project – Supervised Learning (Regression)**
# 
# **Goal:** Build a model that predicts the yearly medical insurance charges of a person from personal attributes (age, sex, BMI, number of children, smoking status and region).
# 
# **Dataset:** *Medical Cost Personal Dataset* (Kaggle) – 1,338 records, 7 columns.
# 
# **Workflow:** 1) Load data → 2) Data quality check → 3) Exploratory Data Analysis → 4) Preprocessing → 5) Model training & comparison → 6) Feature engineering → 7) Hyperparameter tuning → 8) Final evaluation → 9) Conclusions


#  1. Import Libraries

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


#  2. Load the Data

DATA_PATH = "../Dataset/insurance.csv"
if not os.path.exists(DATA_PATH):      # fallback if the notebook is run from another folder
    DATA_PATH = "insurance.csv"

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.head()


# **Columns description**
# 
# | Column | Meaning | Type |
# |---|---|---|
# | age | Age of the primary beneficiary | numeric |
# | sex | Gender (male / female) | categorical |
# | bmi | Body Mass Index | numeric |
# | children | Number of dependents covered | numeric |
# | smoker | Smoking status (yes / no) | categorical |
# | region | Residential area in the US (northeast, northwest, southeast, southwest) | categorical |
# | **charges** | **Yearly medical costs billed by insurance (TARGET)** | numeric |


#  3. Data Quality Check

df.info()

print("Missing values per column:")
print(df.isnull().sum())
print("\nDuplicated rows:", df.duplicated().sum())

# Remove the duplicated row
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)
df.describe().T.round(2)


# **Observations:** there are no missing values and only one duplicated row, which was removed. The dataset is clean and ready for analysis.


#  4. Exploratory Data Analysis (EDA)


#  4.1 Distribution of the target (charges)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["charges"], bins=40, kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Distribution of Insurance Charges")
sns.histplot(np.log1p(df["charges"]), bins=40, kde=True, ax=axes[1], color="darkorange")
axes[1].set_title("Distribution of log(Charges)")
plt.tight_layout()
plt.show()
print("Skewness of charges:", round(df["charges"].skew(), 2))


# The charges are **right-skewed**: most people pay a low amount, while a small group pays very high charges.


#  4.2 Categorical features

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, col in zip(axes, ["sex", "smoker", "region", "children"]):
    sns.countplot(x=col, data=df, ax=ax, hue=col, legend=False)
    ax.set_title(f"Count of {col}")
plt.tight_layout()
plt.show()


#  4.3 Effect of smoking

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(x="smoker", y="charges", data=df, ax=axes[0], hue="smoker", legend=False)
axes[0].set_title("Charges by Smoking Status")
sns.scatterplot(x="age", y="charges", hue="smoker", data=df, ax=axes[1], alpha=0.7)
axes[1].set_title("Age vs Charges (colored by smoker)")
plt.tight_layout()
plt.show()
df.groupby("smoker")["charges"].agg(["count", "mean", "median"]).round(0)


# Smokers pay **much more** than non-smokers, and the gap grows with age. Smoking is expected to be the strongest feature.


#  4.4 BMI and other features vs charges

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.scatterplot(x="bmi", y="charges", hue="smoker", data=df, ax=axes[0], alpha=0.7)
axes[0].set_title("BMI vs Charges")
sns.boxplot(x="children", y="charges", data=df, ax=axes[1], hue="children", legend=False)
axes[1].set_title("Charges by Number of Children")
sns.boxplot(x="region", y="charges", data=df, ax=axes[2], hue="region", legend=False)
axes[2].set_title("Charges by Region")
plt.tight_layout()
plt.show()


# Among **smokers**, charges jump clearly when BMI is above about 30 (obesity). For non-smokers, BMI has a weak effect. Region and number of children have a small effect.


#  4.5 Correlation matrix

df_encoded = pd.get_dummies(df, drop_first=True, dtype=int)
plt.figure(figsize=(9, 6.5))
sns.heatmap(df_encoded.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()
df_encoded.corr()["charges"].sort_values(ascending=False).round(3)


#  5. Preprocessing


# Categorical columns are converted to numbers with **one-hot encoding** (`drop_first=True`), then the data is split into **80% training / 20% testing**.

X = pd.get_dummies(df.drop(columns="charges"), drop_first=True, dtype=int)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Features:", list(X.columns))
print("Train size:", X_train.shape, "| Test size:", X_test.shape)


#  6. Model Training and Comparison


# Five regression models are trained and compared using **R²**, **MAE**, **RMSE** on the test set, plus **5-fold cross-validated R²** on the training set.

def evaluate(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    cv = cross_val_score(model, Xtr, ytr, cv=5, scoring="r2")
    return {
        "Model": name,
        "R2 (test)": r2_score(yte, pred),
        "MAE": mean_absolute_error(yte, pred),
        "RMSE": np.sqrt(mean_squared_error(yte, pred)),
        "CV R2 (mean)": cv.mean(),
    }

models = {
    "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
    "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

results = pd.DataFrame(
    [evaluate(n, m, X_train, X_test, y_train, y_test) for n, m in models.items()]
).sort_values("R2 (test)", ascending=False).reset_index(drop=True)
results.round(3)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.barplot(x="R2 (test)", y="Model", data=results, ax=axes[0], hue="Model", legend=False)
axes[0].set_title("R² on Test Set (higher is better)")
axes[0].set_xlim(0, 1)
sns.barplot(x="RMSE", y="Model", data=results, ax=axes[1], hue="Model", legend=False)
axes[1].set_title("RMSE on Test Set (lower is better)")
plt.tight_layout()
plt.show()


# The **tree-based models** (Gradient Boosting, Decision Tree, Random Forest) beat the two linear models by roughly 8–10 points of R². This is because the relationship between the features and charges is **non-linear** and contains **interactions** (e.g., smoker × BMI), which a plain linear model cannot capture.


#  7. Feature Engineering (improving the linear model)


# From the EDA we saw that obesity (BMI ≥ 30) matters mainly for smokers. We add an `obese` flag and an interaction feature `smoker_obese` and check if even the simple Linear Regression improves.

X_fe = X.copy()
X_fe["obese"] = (df["bmi"] >= 30).astype(int)
X_fe["smoker_obese"] = X_fe["smoker_yes"] * X_fe["obese"]

Xtr_fe, Xte_fe, _, _ = train_test_split(X_fe, y, test_size=0.2, random_state=RANDOM_STATE)

lin = lambda: Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
fe_results = pd.DataFrame([
    evaluate("Linear Regression (original features)", lin(), X_train, X_test, y_train, y_test),
    evaluate("Linear Regression (+ engineered features)", lin(), Xtr_fe, Xte_fe, y_train, y_test),
    evaluate("Gradient Boosting (+ engineered features)", GradientBoostingRegressor(random_state=RANDOM_STATE), Xtr_fe, Xte_fe, y_train, y_test),
])
fe_results.round(3)


# The engineered features **greatly improve** the Linear Regression (R² goes from about 0.81 to about 0.91), which confirms the smoker × obesity interaction found in the EDA. The simple, easy-to-explain linear model now performs as well as the best tree-based model.


#  8. Hyperparameter Tuning (Gradient Boosting)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.05, 0.1],
    "min_samples_leaf": [5, 10],
}
grid = GridSearchCV(
    GradientBoostingRegressor(random_state=RANDOM_STATE),
    param_grid, cv=5, scoring="r2", n_jobs=-1
)
grid.fit(X_train, y_train)
print("Best parameters:", grid.best_params_)
print("Best CV R2:", round(grid.best_score_, 4))


#  9. Final Evaluation on the Test Set

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

final_metrics = {
    "R2": r2_score(y_test, y_pred),
    "MAE": mean_absolute_error(y_test, y_pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
}
for k, v in final_metrics.items():
    print(f"{k}: {v:,.4f}" if k == "R2" else f"{k}: {v:,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].scatter(y_test, y_pred, alpha=0.6, color="steelblue")
lims = [y_test.min(), y_test.max()]
axes[0].plot(lims, lims, "r--", label="Perfect prediction")
axes[0].set_xlabel("Actual charges")
axes[0].set_ylabel("Predicted charges")
axes[0].set_title("Actual vs Predicted")
axes[0].legend()

residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.6, color="darkorange")
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_xlabel("Predicted charges")
axes[1].set_ylabel("Residual (actual - predicted)")
axes[1].set_title("Residual Plot")
plt.tight_layout()
plt.show()

importance = pd.Series(best_model.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 4.5))
importance.plot(kind="barh", color="seagreen")
plt.title("Feature Importance (Tuned Gradient Boosting)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
importance.sort_values(ascending=False).round(3)


# **Smoking status, BMI and age** are by far the most important features (together about 99% of the importance). Sex, region and number of children contribute very little.


#  10. Save the Model and Make a Prediction

joblib.dump(best_model, "insurance_model.joblib")

# Example: 35-year-old male, BMI 28, 2 children, smoker, southeast
new_person = pd.DataFrame([{
    "age": 35, "bmi": 28.0, "children": 2,
    "sex_male": 1, "smoker_yes": 1,
    "region_northwest": 0, "region_southeast": 1, "region_southwest": 0,
}])[X.columns]
print(f"Predicted yearly charges: ${best_model.predict(new_person)[0]:,.2f}")


#  11. Conclusions
# 
# - The dataset is clean (no missing values, 1 duplicate removed) and the target is right-skewed.
# - **Smoking** is the dominant factor behind high insurance charges; **BMI** (especially obesity among smokers) and **age** come next.
# - Tree-based models (R² ≈ 0.88–0.90) outperform the plain linear models (R² ≈ 0.81). The tuned **Gradient Boosting** model reaches R² ≈ 0.90 on the test set; tuning improved it only slightly over the default settings.
# - Feature engineering (obese flag × smoker) lifts the simple Linear Regression to R² ≈ 0.91, i.e. as good as the tuned ensemble but easier to interpret.
# - **Limitations:** small dataset (about 1,300 rows), and the model under-predicts a small group of people whose charges are unusually high (see the residual plot) – the available features cannot explain them. 
# - **Future work:** try XGBoost/LightGBM, collect more features (medical history, income), and deploy the model as a web app.
