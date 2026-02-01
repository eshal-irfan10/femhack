"""
Student Dropout Early Warning System - Training Script
This script trains a machine learning model to predict student dropout risk.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath):
    """Load the dataset from CSV file."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    return df

def clean_data(df):
    """Clean and preprocess the data."""
    print("\n=== Data Cleaning ===")
    print(f"Initial shape: {df.shape}")
    
    # Remove duplicates
    df = df.drop_duplicates()
    print(f"After removing duplicates: {df.shape}")
    
    # Handle missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\nMissing values:\n{missing[missing > 0]}")
        # Fill numeric columns with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)
    
    print(f"Final shape after cleaning: {df.shape}")
    return df

def encode_categorical_features(df):
    """Encode categorical features using Label Encoding."""
    print("\n=== Encoding Categorical Features ===")
    label_encoders = {}
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"Encoded: {col} ({len(le.classes_)} unique values)")
    
    return df, label_encoders

def prepare_features_and_target(df, target_column='Class'):
    """Prepare features and target variable."""
    print(f"\n=== Preparing Features and Target ===")
    
    # Use 'Class' column as target (L, M, H)
    target_col = 'Class'
    
    if target_col not in df.columns:
        # If no Class column, try to find target column
        for col in df.columns:
            if col.lower() in ['class', 'dropout', 'target', 'label', 'status']:
                target_col = col
                break
        
        if target_col not in df.columns:
            target_col = df.columns[-1]
            print(f"Warning: No 'Class' column found. Using '{target_col}' as target.")
    
    print(f"Target column: {target_col}")
    print(f"Target distribution:\n{df[target_col].value_counts()}")
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    
    # Map Class values to dropout risk (binary classification)
    # L (Low) = High dropout risk (1)
    # M (Middle) = Medium risk, but we'll treat as continue (0) for binary
    # H (High) = Low risk, continue (0)
    print("\nMapping Class to dropout risk:")
    print("  L (Low) → Dropout Risk = 1")
    print("  M (Middle) → Dropout Risk = 0")
    print("  H (High) → Dropout Risk = 0")
    
    # Create binary target: L = 1 (dropout risk), M/H = 0 (continue)
    y_binary = (y == 'L').astype(int)
    
    # Also keep original mapping for reference
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    print(f"Original classes: {le_target.classes_}")
    print(f"Binary target distribution:\n{pd.Series(y_binary).value_counts().sort_index()}")
    
    return X, y_binary, target_col, le_target

def create_risk_features(df):
    """Create additional risk features based on the xAPI-Edu-Data structure."""
    print("\n=== Creating Risk Features ===")
    
    # Activity-based features (from the dataset)
    activity_cols = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
    available_activity_cols = [col for col in activity_cols if col in df.columns]
    
    if available_activity_cols:
        print(f"Found activity columns: {available_activity_cols}")
        # Create total engagement score
        df['total_engagement'] = df[available_activity_cols].sum(axis=1)
        # Create average engagement
        df['avg_engagement'] = df[available_activity_cols].mean(axis=1)
        # Create engagement consistency (lower std = more consistent)
        df['engagement_consistency'] = df[available_activity_cols].std(axis=1)
        print("Created: total_engagement, avg_engagement, engagement_consistency")
    
    # Encode StudentAbsenceDays as numeric (Above-7 = more absences = higher risk)
    if 'StudentAbsenceDays' in df.columns:
        df['absence_days_numeric'] = (df['StudentAbsenceDays'] == 'Above-7').astype(int)
        print("Created: absence_days_numeric (1 if Above-7, 0 if Under-7)")
    
    # Encode ParentschoolSatisfaction as numeric (Bad = higher risk)
    if 'ParentschoolSatisfaction' in df.columns:
        df['parent_satisfaction_numeric'] = (df['ParentschoolSatisfaction'] == 'Bad').astype(int)
        print("Created: parent_satisfaction_numeric (1 if Bad, 0 if Good)")
    
    # Encode ParentAnsweringSurvey (No = might indicate less engagement)
    if 'ParentAnsweringSurvey' in df.columns:
        df['parent_survey_numeric'] = (df['ParentAnsweringSurvey'] == 'No').astype(int)
        print("Created: parent_survey_numeric (1 if No, 0 if Yes)")
    
    return df

def train_model(X_train, y_train, X_val, y_val):
    """Train the machine learning model."""
    print("\n=== Training Model ===")
    
    # Try XGBoost first (usually better performance)
    print("Training XGBoost model...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train, y_train)
    
    # Evaluate XGBoost
    xgb_pred = xgb_model.predict(X_val)
    xgb_f1 = f1_score(y_val, xgb_pred, average='weighted')
    xgb_auc = roc_auc_score(y_val, xgb_model.predict_proba(X_val)[:, 1])
    
    print(f"XGBoost - F1 Score: {xgb_f1:.4f}, AUC: {xgb_auc:.4f}")
    
    # Also train Random Forest (more interpretable)
    print("Training Random Forest model...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    # Evaluate Random Forest
    rf_pred = rf_model.predict(X_val)
    rf_f1 = f1_score(y_val, rf_pred, average='weighted')
    rf_auc = roc_auc_score(y_val, rf_model.predict_proba(X_val)[:, 1])
    
    print(f"Random Forest - F1 Score: {rf_f1:.4f}, AUC: {rf_auc:.4f}")
    
    # Choose the better model
    if xgb_f1 > rf_f1:
        print("Selected XGBoost model (better F1 score)")
        return xgb_model, 'xgb'
    else:
        print("Selected Random Forest model (better F1 score)")
        return rf_model, 'rf'

def evaluate_model(model, X_test, y_test, model_type='rf'):
    """Evaluate the trained model."""
    print("\n=== Model Evaluation ===")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    f1 = f1_score(y_test, y_pred, average='weighted')
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\nF1 Score (weighted): {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    
    return f1, auc

def generate_predictions(model, X, df_original, le_target=None):
    """Generate predictions and risk scores for all students."""
    print("\n=== Generating Predictions ===")
    
    # Get predictions and probabilities
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]  # Probability of dropout (Class = L)
    
    # Create risk scores (0-100 scale)
    risk_scores = probabilities * 100
    
    # Define risk thresholds
    low_threshold = 30
    high_threshold = 70
    
    risk_labels = []
    for score in risk_scores:
        if score < low_threshold:
            risk_labels.append('Low')
        elif score < high_threshold:
            risk_labels.append('Medium')
        else:
            risk_labels.append('High')
    
    # Create student IDs (use index if no explicit ID column)
    if 'student_id' in df_original.columns:
        student_ids = df_original['student_id'].values
    else:
        # Use index + 1 for readable IDs (1, 2, 3, ...)
        student_ids = df_original.index + 1
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'student_id': student_ids,
        'risk_score': risk_scores.round(2),
        'risk_label': risk_labels,
        'predicted_dropout': predictions
    })
    
    print(f"\nRisk distribution:")
    print(predictions_df['risk_label'].value_counts())
    print(f"\nPredicted dropouts: {predictions_df['predicted_dropout'].sum()} out of {len(predictions_df)}")
    
    return predictions_df

def get_feature_importance(model, feature_names, model_type='rf'):
    """Extract feature importance from the model."""
    if model_type == 'rf':
        importances = model.feature_importances_
    else:  # xgb
        importances = model.feature_importances_
    
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return feature_importance_df

def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Student Dropout Early Warning System - Training")
    print("=" * 60)
    
    # Load data
    data_file = 'xAPI-Edu-Data.csv'
    try:
        df = load_data(data_file)
    except FileNotFoundError:
        print(f"\nError: File '{data_file}' not found!")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data")
        print("\nPlace the CSV file in the same directory as this script.")
        return
    
    # Display dataset info
    print("\nDataset Info:")
    print(f"Total records: {len(df)}")
    print(f"Features: {len(df.columns) - 1}")  # Excluding target
    print(f"\nFeature columns: {[col for col in df.columns if col != 'Class']}")
    
    # Clean data
    df = clean_data(df)
    
    # Create risk features
    df = create_risk_features(df)
    
    # Prepare features and target
    X, y, target_col, le_target = prepare_features_and_target(df)
    
    # Encode categorical features
    X, label_encoders = encode_categorical_features(X.copy())
    
    # Split data
    print("\n=== Splitting Data ===")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    model, model_type = train_model(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    f1, auc = evaluate_model(model, X_test, y_test, model_type)
    
    # Generate predictions for all data
    predictions_df = generate_predictions(model, X, df, le_target)
    
    # Save predictions
    predictions_df.to_csv('predictions.csv', index=False)
    print("\nPredictions saved to 'predictions.csv'")
    
    # Get feature importance
    feature_importance = get_feature_importance(model, X.columns, model_type)
    feature_importance.to_csv('feature_importance.csv', index=False)
    print("Feature importance saved to 'feature_importance.csv'")
    
    # Save model and preprocessing objects
    joblib.dump(model, 'model.joblib')
    joblib.dump(label_encoders, 'label_encoders.joblib')
    joblib.dump(le_target, 'target_encoder.joblib')
    joblib.dump(X.columns.tolist(), 'feature_names.joblib')
    
    print("\nModel saved to 'model.joblib'")
    print("Preprocessing objects saved")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nFinal Model Performance:")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  AUC-ROC: {auc:.4f}")
    print(f"\nHigh-risk students: {len(predictions_df[predictions_df['risk_label'] == 'High'])}")
    print(f"Medium-risk students: {len(predictions_df[predictions_df['risk_label'] == 'Medium'])}")
    print(f"Low-risk students: {len(predictions_df[predictions_df['risk_label'] == 'Low'])}")

if __name__ == "__main__":
    main()

