import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Carica il dataset
df = pd.read_csv('heart.csv')
X = df.drop('target', axis=1)
y = df['target']

# ========== RANDOM FOREST ==========
print("=== CROSS VALIDATION - RANDOM FOREST ===\n")

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

rf_cv_results = cross_validate(
    rf_pipeline, X, y, cv=10,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    return_train_score=True
)

print("Random Forest - 10-Fold Cross Validation:")
print(f"  Accuracy:  {rf_cv_results['test_accuracy'].mean():.4f} (+/- {rf_cv_results['test_accuracy'].std():.4f})")
print(f"  Precision: {rf_cv_results['test_precision'].mean():.4f} (+/- {rf_cv_results['test_precision'].std():.4f})")
print(f"  Recall:    {rf_cv_results['test_recall'].mean():.4f} (+/- {rf_cv_results['test_recall'].std():.4f})")
print(f"  F1-Score:  {rf_cv_results['test_f1'].mean():.4f} (+/- {rf_cv_results['test_f1'].std():.4f})")
print(f"\nOverfitting Gap: {rf_cv_results['train_accuracy'].mean() - rf_cv_results['test_accuracy'].mean():.4f}")

# ========== ADABOOST ==========
print("\n=== CROSS VALIDATION - ADABOOST ===\n")

ada_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ada', AdaBoostClassifier(
        n_estimators=50,
        learning_rate=1.0,
        random_state=42
    ))
])

ada_cv_results = cross_validate(
    ada_pipeline, X, y, cv=10,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    return_train_score=True
)

print("AdaBoost - 10-Fold Cross Validation:")
print(f"  Accuracy:  {ada_cv_results['test_accuracy'].mean():.4f} (+/- {ada_cv_results['test_accuracy'].std():.4f})")
print(f"  Precision: {ada_cv_results['test_precision'].mean():.4f} (+/- {ada_cv_results['test_precision'].std():.4f})")
print(f"  Recall:    {ada_cv_results['test_recall'].mean():.4f} (+/- {ada_cv_results['test_recall'].std():.4f})")
print(f"  F1-Score:  {ada_cv_results['test_f1'].mean():.4f} (+/- {ada_cv_results['test_f1'].std():.4f})")
print(f"\nOverfitting Gap: {ada_cv_results['train_accuracy'].mean() - ada_cv_results['test_accuracy'].mean():.4f}")
