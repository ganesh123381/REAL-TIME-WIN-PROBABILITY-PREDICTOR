import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('dataset.csv')
df = df.dropna()

categorical_features = ['batting_team', 'bowling_team', 'city']
numerical_features = ['runs_left', 'balls_left', 'wickets_remaining', 
                     'total_run_x', 'crr', 'rrr']

col_names = df.columns.tolist()
categorical_features = col_names[:3] 
numerical_features = col_names[3:9]   
X = df[categorical_features + numerical_features]
print("Dataset columns:", df.columns.tolist())  
y = (df.iloc[:, -2] <= df.iloc[:, -1]).astype(int)  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=100)

trf = ColumnTransformer([
    ('trf', OneHotEncoder(sparse_output=False, drop='first'), categorical_features)
], remainder='passthrough')
trf.fit(X_train)

print(f"📊 Dataset: {X_train.shape[0]} train samples")

models = {
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=100, n_jobs=-1),
    'ExtraTrees': ExtraTreesClassifier(n_estimators=100, random_state=100, n_jobs=-1),
    'LogisticRegression': LogisticRegression(random_state=100, max_iter=1000),
    'SVC': SVC(probability=True, random_state=100),
    'CalibratedRF': CalibratedClassifierCV(RandomForestClassifier(n_estimators=100, random_state=100), 
                                          method='isotonic', cv=3)
}

results = []
best_model = None
best_pipeline = None
best_score = 0

for name, estimator in models.items():
    print(f"Training {name}...")
    
    pipe = Pipeline([
        ('step1', trf),
        ('step2', estimator)
    ])
    
    pipe.fit(X_train, y_train)
    
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    
    metrics = {
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba)
    }
    
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='roc_auc')
    metrics['CV-5Fold'] = cv_scores.mean()
    
    results.append(metrics)
    
    if metrics['ROC-AUC'] > best_score:
        best_score = metrics['ROC-AUC']
        best_model = name
        best_pipeline = pipe
    
    print(f"   {name}: {metrics['Accuracy']:.1%} acc | {metrics['ROC-AUC']:.3f} AUC")

results_df = pd.DataFrame(results).round(4).sort_values('ROC-AUC', ascending=False)
results_df.to_csv('model_metrics.csv', index=False)

print("\n🏆 RESULTS:")
print(results_df.to_string(index=False))
print(f"\n⭐ BEST: {best_model} (AUC: {best_score:.4f})")

os.makedirs('models', exist_ok=True)
joblib.dump(best_pipeline, 'models/ra_pipe.pkl')
joblib.dump(trf.get_feature_names_out(), 'models/feature_names.pkl')
joblib.dump(trf, 'models/trf.pkl')

step2 = best_pipeline.named_steps['step2']
if hasattr(step2, 'feature_importances_'):
    feature_importances = step2.feature_importances_
    feature_names = best_pipeline.named_steps['step1'].get_feature_names_out()
    plt.figure(figsize=(12,6))
    plt.bar(range(len(feature_importances)), feature_importances)
    plt.xticks(range(0, len(feature_names), 5), feature_names[::5], rotation=90)
    plt.title(f'Feature Importances - {best_model}')
    plt.tight_layout()
    plt.savefig("FEATURE_IMPORTANCE.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("📈 Feature plot saved")
else:
    print(f"⚠️ No feature importances for {best_model} (e.g., LogisticRegression/SVC)")

    plt.figure(figsize=(12,6))
    plt.bar(range(len(feature_importances)), feature_importances)
    plt.xticks(range(0, len(feature_names), 5), feature_names[::5], rotation=90)
    plt.title(f'Feature Importances - {best_model} (Best Model)')
    plt.tight_layout()
    plt.savefig("FEATURE_IMPORTANCE.png", dpi=300, bbox_inches='tight')
    plt.close()

print("   models/ra_pipe.pkl (BEST model)")
print("   models/feature_names.pkl")
print("   models/trf.pkl")
print("   model_metrics.csv")
