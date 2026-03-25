"""
Auto MPG Dataset Analysis
Methods: Linear Regression, Decision Tree, Random Forest
CSCI 48900/59000 - Miniproject 2
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────

col_names = ["mpg", "cylinders", "displacement", "horsepower",
             "weight", "acceleration", "model_year", "origin", "car_name"]

df = pd.read_csv(
    "auto-mpg.data",
    sep=r"\s+",
    names=col_names,
    na_values="?"
)

print("=== Dataset Info ===")
print(f"Shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# Drop rows with missing values (only 6 rows affected)
df.dropna(inplace=True)
df.drop(columns=["car_name"], inplace=True)

print(f"\nShape after cleaning: {df.shape}")
print(f"\nFeature summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 2. FEATURES & TARGET
# ─────────────────────────────────────────────

X = df.drop(columns=["mpg"])
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────

# --- Linear Regression ---
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# --- Decision Tree ---
dt = DecisionTreeRegressor(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# --- Random Forest ---
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# ─────────────────────────────────────────────
# 4. EVALUATE
# ─────────────────────────────────────────────

def evaluate(name, y_true, y_pred, model, X_tr, y_tr, X_te, scaled=False):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    # 5-fold CV on training set
    cv_X = X_tr if not scaled else scaler.transform(X_tr)
    cv_scores = cross_val_score(model, cv_X, y_tr, cv=5,
                                scoring="neg_root_mean_squared_error")
    cv_rmse = -cv_scores.mean()
    return {"Model": name, "RMSE": rmse, "MAE": mae,
            "R²": r2, "CV RMSE (5-fold)": cv_rmse}

results = [
    evaluate("Linear Regression", y_test, y_pred_lr, lr,
             X_train, y_train, X_test, scaled=True),
    evaluate("Decision Tree",     y_test, y_pred_dt, dt,
             X_train, y_train, X_test),
    evaluate("Random Forest",     y_test, y_pred_rf, rf,
             X_train, y_train, X_test),
]

results_df = pd.DataFrame(results).set_index("Model")
print("\n=== Model Comparison ===")
print(results_df.round(4).to_string())

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────

feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n=== Random Forest Feature Importances ===")
print(feat_imp.round(4).to_string())

# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

models_info = [
    ("Linear Regression", y_pred_lr, "#4C72B0"),
    ("Decision Tree",     y_pred_dt, "#55A868"),
    ("Random Forest",     y_pred_rf, "#C44E52"),
]

# Row 1: Actual vs Predicted scatter plots
for i, (name, y_pred, color) in enumerate(models_info):
    ax = fig.add_subplot(gs[0, i])
    ax.scatter(y_test, y_pred, alpha=0.6, color=color, edgecolors="white",
               linewidth=0.4, s=50)
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1.2, label="Perfect fit")
    r2 = r2_score(y_test, y_pred)
    ax.set_title(f"{name}\nR² = {r2:.3f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Actual MPG", fontsize=9)
    ax.set_ylabel("Predicted MPG", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Row 2, col 0-1: Metrics bar chart
ax_bar = fig.add_subplot(gs[1, :2])
metrics = ["RMSE", "MAE", "CV RMSE (5-fold)"]
x = np.arange(len(metrics))
width = 0.25
colors = ["#4C72B0", "#55A868", "#C44E52"]
for j, (idx, color) in enumerate(zip(results_df.index, colors)):
    vals = [results_df.loc[idx, m] for m in metrics]
    ax_bar.bar(x + j*width, vals, width, label=idx, color=color, alpha=0.85)
ax_bar.set_xticks(x + width)
ax_bar.set_xticklabels(metrics, fontsize=10)
ax_bar.set_ylabel("Error (MPG)", fontsize=10)
ax_bar.set_title("Error Metrics Comparison", fontsize=11, fontweight="bold")
ax_bar.legend(fontsize=9)
ax_bar.grid(True, axis="y", alpha=0.3)

# Row 2, col 2: Feature importances
ax_fi = fig.add_subplot(gs[1, 2])
feat_imp.plot(kind="barh", ax=ax_fi, color="#C44E52", alpha=0.85)
ax_fi.invert_yaxis()
ax_fi.set_title("Feature Importances\n(Random Forest)", fontsize=11, fontweight="bold")
ax_fi.set_xlabel("Importance", fontsize=9)
ax_fi.grid(True, axis="x", alpha=0.3)

fig.suptitle("Auto MPG Dataset — Model Comparison", fontsize=14, fontweight="bold", y=1.01)
plt.savefig("auto_mpg_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved to auto_mpg_results.png")

# ─────────────────────────────────────────────
# 7. PRINT LINEAR REGRESSION COEFFICIENTS
# ─────────────────────────────────────────────

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": lr.coef_
}).sort_values("Coefficient", key=abs, ascending=False)

print("\n=== Linear Regression Coefficients ===")
print(coef_df.round(4).to_string(index=False))
print(f"Intercept: {lr.intercept_:.4f}")