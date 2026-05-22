import os
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay

PROCESSED_DATA_DIR = os.path.join("data", "processed")
OUTPUT_DIR = "outputs"

# Financial simulation assumptions
COST_PER_LATE_DELIVERY = 15.0  # Assumed penalty/loss of LTV for late delivery
INTERVENTION_COST = 3.0        # Cost to proactively intervene (e.g., expedited shipping)

def load_processed_data():
    filepath = os.path.join(PROCESSED_DATA_DIR, 'model_data.csv')
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data not found at {filepath}. Please run data_pipeline.py first.")
    print("Loading processed data...")
    return pd.read_csv(filepath)

def build_pipeline(num_features, cat_features):
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ])

    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'))
    ])
    
    return clf

def evaluate_model(y_true, y_pred, y_proba):
    print("\n--- Model Evaluation ---")
    roc_auc = roc_auc_score(y_true, y_proba)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred)
    print(report)
    
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist()
    }
    
    return metrics, cm

def simulate_financial_impact(cm):
    """
    Simulates the financial impact of deploying the model.
    True Positives (TP): Late deliveries correctly identified. We intervene, save penalty, but pay intervention cost. -> Savings: TP * (COST_PER_LATE_DELIVERY - INTERVENTION_COST)
    False Positives (FP): On-time deliveries incorrectly flagged. We intervene unnecessarily. -> Loss: FP * INTERVENTION_COST
    True Negatives (TN): On-time deliveries correctly identified. No action. -> 0
    False Negatives (FN): Late deliveries missed. We pay penalty. -> Loss compared to perfect model, but compared to baseline (doing nothing), it's 0 net change since we'd pay it anyway.
    
    Net Savings = (TP * (COST_PER_LATE_DELIVERY - INTERVENTION_COST)) - (FP * INTERVENTION_COST)
    """
    print("\n--- Financial Impact Simulation ---")
    tn, fp, fn, tp = cm.ravel()
    
    total_late = tp + fn
    baseline_cost = total_late * COST_PER_LATE_DELIVERY
    print(f"Baseline Cost (No Model): ${baseline_cost:,.2f}")
    
    savings_from_tp = tp * (COST_PER_LATE_DELIVERY - INTERVENTION_COST)
    cost_from_fp = fp * INTERVENTION_COST
    
    net_savings = savings_from_tp - cost_from_fp
    print(f"Intervention Cost Spent: ${ (tp + fp) * INTERVENTION_COST:,.2f}")
    print(f"Late Penalties Avoided: ${tp * COST_PER_LATE_DELIVERY:,.2f}")
    print(f"Net Logistics Costs Saved: ${net_savings:,.2f}")
    
    return {
        'baseline_cost': baseline_cost,
        'net_savings': net_savings,
        'intervention_spend': (tp + fp) * INTERVENTION_COST
    }

def plot_feature_importance(clf, num_features, cat_features):
    # Extract feature names from preprocessor
    onehot_columns = clf.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot'].get_feature_names_out(cat_features)
    feature_names = np.concatenate([num_features, onehot_columns])
    
    importances = clf.named_steps['classifier'].feature_importances_
    
    feat_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feat_imp = feat_imp.sort_values(by='importance', ascending=False).head(20)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feat_imp)
    plt.title('Top 20 Feature Importances')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'))
    plt.close()
    print("Saved feature importance plot to outputs/")

def plot_additional_visuals(clf, X_test, y_test, y_pred, y_proba, cm, fin_metrics):
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['On Time', 'Late'])
    disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
    plt.title('Confusion Matrix: Predictive Logistics Risk')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plt.close('all')
    
    # 2. ROC Curve
    plt.figure(figsize=(8, 6))
    RocCurveDisplay.from_estimator(clf, X_test, y_test, ax=plt.gca())
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'roc_curve.png'))
    plt.close('all')
    
    # 3. Financial Impact Bar Chart
    plt.figure(figsize=(10, 6))
    metrics_names = ['Baseline Cost\n(Do Nothing)', 'Intervention Spend\n(Model Driven)', 'Net Savings\n(ROI)']
    metrics_values = [fin_metrics['baseline_cost'], fin_metrics['intervention_spend'], fin_metrics['net_savings']]
    
    df_plot = pd.DataFrame({'Metric': metrics_names, 'Value': metrics_values})
    sns.barplot(x='Metric', y='Value', data=df_plot, palette=['#e74c3c', '#f39c12', '#2ecc71'])
    plt.title('Financial Operations Simulation: Model vs Baseline')
    plt.ylabel('Dollars ($)')
    for i, v in enumerate(metrics_values):
        plt.text(i, v + (max(metrics_values)*0.02), f"${v:,.2f}", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'financial_impact.png'))
    plt.close('all')
    
    print("Saved additional visualizations to outputs/")

def train_and_evaluate():
    try:
        df = load_processed_data()
        
        # Split Data
        # We exclude order_id
        target = 'is_late'
        features = [c for c in df.columns if c not in [target, 'order_id']]
        
        X = df[features]
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        numeric_features = ['price', 'freight_value', 'purchase_hour', 'purchase_day_of_week', 
                            'purchase_month', 'estimated_delivery_days', 'product_weight_g', 'product_volume_cm3']
        categorical_features = ['customer_state', 'seller_state', 'product_category_name']
        
        # 'is_interstate' is already 0/1 numeric, we can treat it as numeric or cat, let's treat as numeric for simplicity
        numeric_features.append('is_interstate')
        
        clf = build_pipeline(numeric_features, categorical_features)
        
        print("Training Random Forest Model...")
        clf.fit(X_train, y_train)
        
        print("Evaluating Model...")
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
        
        metrics, cm = evaluate_model(y_test, y_pred, y_proba)
        fin_metrics = simulate_financial_impact(cm)
        
        metrics.update(fin_metrics)
        
        # Save metrics
        with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)
            
        # Plot Feature Importance
        plot_feature_importance(clf, numeric_features, categorical_features)
        
        # Plot Additional Visuals
        plot_additional_visuals(clf, X_test, y_test, y_pred, y_proba, cm, fin_metrics)
        
        print("Modeling pipeline completed successfully!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    train_and_evaluate()
