import pandas as pd
import numpy as np
import regex as re
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Scikit-learn Imports
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import SelectFromModel # For Feature Selection

# Model Imports
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
import lightgbm as lgb

# Suppress warnings
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
warnings.filterwarnings('ignore', message="Skipping features without any observed values")
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', category=FutureWarning)

# --- Configuration ---
TRAINING_DATA_FILE = "dataset.csv"
TITLE_MAP_FILE = "title_map.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- Artifact Filenames ---
# These will be saved in the same folder you run this script from
PREPROCESSOR_FILE = 'preprocessor_combined.joblib'
SCALER_FILE = 'scaler_combined.joblib'
NUMERIC_IMPUTER_FILE = 'numeric_imputer.joblib'
SELECTOR_FILE = 'feature_selector.joblib' # New file
BEST_MODEL_FILE = 'best_model.joblib'

# --- 1. Load Training Data ---
print(f"Loading training data from {TRAINING_DATA_FILE}...")
try:
    df_train_raw = pd.read_csv(TRAINING_DATA_FILE)
    print(f"Loaded {len(df_train_raw)} rows.")
except FileNotFoundError:
    print(f"ERROR: Training data file not found at {TRAINING_DATA_FILE}")
    exit()

# --- 2. Preprocessing & Feature Engineering ---
print("Preprocessing training data...")
df_processed = df_train_raw.copy()

# a. Date Features (Expanded)
print("  - Processing dates (Month, Year, DayOfWeek, Quarter)...")
if 'Customer_Init_Date' in df_processed.columns:
    df_processed['Customer_Init_Date'] = pd.to_datetime(df_processed['Customer_Init_Date'], errors='coerce')
    df_processed['Month'] = df_processed['Customer_Init_Date'].dt.month
    df_processed['Year'] = df_processed['Customer_Init_Date'].dt.year
    df_processed['DayOfWeek'] = df_processed['Customer_Init_Date'].dt.dayofweek
    df_processed['Quarter'] = df_processed['Customer_Init_Date'].dt.quarter
else:
    print("    WARNING: 'Customer_Init_Date' column not found. Setting date features to 0.")
    df_processed['Month'] = 0
    df_processed['Year'] = 0
    df_processed['DayOfWeek'] = 0
    df_processed['Quarter'] = 0

df_processed['Month'] = df_processed['Month'].fillna(0).astype(int)
df_processed['Year'] = df_processed['Year'].fillna(0).astype(int)
df_processed['DayOfWeek'] = df_processed['DayOfWeek'].fillna(0).astype(int)
df_processed['Quarter'] = df_processed['Quarter'].fillna(0).astype(int)

# b. Target Variable ('status')
print("  - Processing target variable 'status'...")
if 'status' not in df_processed.columns: raise KeyError("'status' column not found.")
df_processed['status'] = df_processed['status'].isin(['Won', 'Qualified']).astype(int)

# c. Title Categorization ('Cat')
print(f"  - Mapping 'Title' to 'Cat' using {TITLE_MAP_FILE}...")
try:
    mapping_df = pd.read_csv(TITLE_MAP_FILE)
    if 'Title' not in df_processed.columns or 'Title' not in mapping_df.columns or 'Cat' not in mapping_df.columns:
        print("    WARNING: Missing 'Title' or 'Cat' columns for mapping. Assigning 'Others'.")
        df_processed['Cat'] = 'Others'
    else:
        df_processed = pd.merge(df_processed, mapping_df[['Title', 'Cat']], on='Title', how='left')
        df_processed['Cat'] = df_processed['Cat'].fillna('Others')
except FileNotFoundError:
    print(f"    WARNING: {TITLE_MAP_FILE} not found. Assigning 'Others'.")
    df_processed['Cat'] = 'Others'
except Exception as e:
    print(f"    WARNING: Error merging for 'Cat': {e}. Assigning 'Others'.")
    df_processed['Cat'] = 'Others'

# d. Feature Engineering: Vertical and LeadSourceInfo
print("  - Extracting 'Vertical' and 'LeadSourceInfo'...")
df_processed['Vertical'] = ''
df_processed['LeadSourceInfo'] = ''
comments_col = 'Comments' if 'Comments' in df_processed.columns else None
lead_source_col = 'Lead Source' if 'Lead Source' in df_processed.columns else None
vertical_pattern = r'(Consumer_Elec_Leads|Electronics_Leads|Telecom_Leads|Semiconductor_Leads|Electrical_Leads|Pvt_A&D_Leads|Chem&FMCG_Leads|Automotive_Leads|Other_Leads|Startup_Leads|Startup_Automotive_Leads|Startup_Energy_Leads|Startup_Semiconductor_Leads|Startup_ESO_Leads|Startup_Telecom_Leads|Startup_Electrical_Leads|Startup_Electronics_Leads|Startup_Consumer_Elec_Leads|Startup_Pharma&Health_Leads|Startup_GE_Leads|Startup_Rail_Pvt_Leads|Startup_Metal_Leads|Startup_Chem&FMCG_Leads|Startup_O&G_Pvt_Leads|Startup_D&M_Leads|Startup_Pvt_A&D_Leads|Incubation_Leads|Rail_Pvt_Leads|Automotive_Tier2_Leads|O&G_Pvt_Leads|GE_Energy_Leads|GE_Pharma&Health_Leads|GE_A&D_Leads|Metal_Leads|Pharma&Health_Leads|D&M_Leads|Energy_Leads|ESO_Leads|Sales_Partners_Leads|Outside_India_leads)'
lead_source_pattern = r'(conf|WS|WWS|Int-WB|CD|Course|Conf|I&D|Web|Int-Exb|IN-Exb|CV|Others|CM-WB|Del-Exb|CSR-Act|Partners)'
for index, row in df_processed.iterrows():
    if comments_col and pd.notna(row[comments_col]):
        matches = re.findall(vertical_pattern, str(row[comments_col]))
        if matches: df_processed.at[index, 'Vertical'] = matches[0]
    if lead_source_col and pd.notna(row[lead_source_col]):
        cleaned = str(row[lead_source_col]).replace('&amp;', '&').replace('&#1', '').replace('#10;', '').replace('&amp;#1', '')
        matches = re.findall(lead_source_pattern, cleaned)
        if matches:
            match = matches[0]
            df_processed.at[index, 'LeadSourceInfo'] = 'Conf' if match.lower() == 'conf' else match
df_processed['Vertical'] = df_processed['Vertical'].replace('', 'Other_Leads').fillna('Other_Leads')
df_processed['LeadSourceInfo'] = df_processed['LeadSourceInfo'].replace('', 'Others').fillna('Others')
df_processed['LeadSourceInfo'] = df_processed['LeadSourceInfo'].replace('conf', 'Conf')

# e. NEW FEATURE ENGINEERING (KEYWORDS)
print("  - Engineering features from 'Comments' column...")
if comments_col:
    df_processed['Comments_str'] = df_processed[comments_col].fillna('').astype(str).str.lower()
    df_processed['has_demo'] = df_processed['Comments_str'].str.contains('demo', case=False).astype(int)
    df_processed['has_quote'] = df_processed['Comments_str'].str.contains('quote', case=False).astype(int)
    df_processed['has_discussion'] = df_processed['Comments_str'].str.contains('discussion', case=False).astype(int)
    df_processed['has_contact'] = df_processed['Comments_str'].str.contains('contact', case=False).astype(int)
    df_processed = df_processed.drop(columns=['Comments_str'])
    print("    Created keyword features: has_demo, has_quote, has_discussion, has_contact")
else:
    print("    WARNING: 'Comments' column not found. Skipping keyword features.")
    df_processed['has_demo'] = 0
    df_processed['has_quote'] = 0
    df_processed['has_discussion'] = 0
    df_processed['has_contact'] = 0

# f. Feature Selection List (Updated)
print("  - Selecting final features...")
numeric_like_features = [
    'Number_of_EUs', 'Month', 'Year', 'Unsubscribe', 'AccessMember',
    'DayOfWeek', 'Quarter', # Added
    'has_demo', 'has_quote', 'has_discussion', 'has_contact' # Added
]
categorical_features_ohe = ['City', 'State', 'Customer', 'Vertical', 'LeadSourceInfo', 'Cat']
feature_columns = numeric_like_features + categorical_features_ohe
target_column = 'status'

missing_cols = [col for col in feature_columns if col not in df_processed.columns]
if missing_cols: raise KeyError(f"Missing required columns: {missing_cols}")
df = df_processed[feature_columns + [target_column]].copy()

# g. Preprocessing Pipeline
print("  - Setting up preprocessing pipeline...")
for col in categorical_features_ohe:
    if df[col].isnull().any(): df[col] = df[col].fillna('missing')
    if col == 'Customer': df[col] = df[col].astype(str)
bool_cols = ['Unsubscribe', 'AccessMember']
for col in bool_cols: df[col] = df[col].astype(int)

one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
preprocessor_ohe = ColumnTransformer(
    transformers=[
        ('cat', one_hot_encoder, categorical_features_ohe),
        ('num_pass', 'passthrough', numeric_like_features)
    ], remainder='drop')

print("  - Fitting OneHotEncoder...")
preprocessor_ohe.fit(df[feature_columns])
joblib.dump(preprocessor_ohe, PREPROCESSOR_FILE)
print(f"    Preprocessor saved to {PREPROCESSOR_FILE}")

print("  - Applying OneHotEncoder...")
X_transformed = preprocessor_ohe.transform(df[feature_columns])
ohe_feature_names = preprocessor_ohe.named_transformers_['cat'].get_feature_names_out(categorical_features_ohe)
all_feature_names = np.concatenate([ohe_feature_names, numeric_like_features])
X_processed = pd.DataFrame(X_transformed, columns=all_feature_names, index=df.index)

print("  - Imputing remaining numeric NaNs (if any)...")
numeric_cols_final = X_processed.select_dtypes(include=np.number).columns
cols_with_nan_numeric = X_processed[numeric_cols_final].columns[X_processed[numeric_cols_final].isnull().any()].tolist()
numeric_imputer_final = None
if cols_with_nan_numeric:
    print(f"    Numeric columns with NaNs: {cols_with_nan_numeric}")
    numeric_imputer_final = SimpleImputer(strategy='mean')
    X_processed[numeric_cols_final] = numeric_imputer_final.fit_transform(X_processed[numeric_cols_final])
    joblib.dump(numeric_imputer_final, NUMERIC_IMPUTER_FILE)
    print(f"    Imputed and saved numeric imputer to {NUMERIC_IMPUTER_FILE}")
else:
    print("    No numeric NaNs found.")

print("Preprocessing training data complete.")
print(f"Shape after OHE: {X_processed.shape}") # Should be ~63 features now

# --- 3. Train/Test Split ---
print("\nSplitting data...")
y = df[target_column]
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# --- 4. Feature Scaling ---
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, SCALER_FILE)
print(f"Scaler saved to {SCALER_FILE}")

# --- 5. NEW: Feature Selection ---
print("\n--- Feature Selection ---")
# Using a simple Random Forest to find important features
# We use the unscaled data here as tree models are not sensitive to scale
# and it's simpler.
fs_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
fs_model.fit(X_train, y_train) # Fit on unscaled data

selector = SelectFromModel(fs_model, threshold='median', prefit=True)
X_train_selected = selector.transform(X_train_scaled)
X_test_selected = selector.transform(X_test_scaled)

selected_features_mask = selector.get_support()
selected_feature_names = X_processed.columns[selected_features_mask]

print(f"Selected {len(selected_feature_names)} features out of {len(X_processed.columns)}:")
print(selected_feature_names.tolist())
joblib.dump(selector, SELECTOR_FILE)
print(f"Feature selector saved to {SELECTOR_FILE}")

# --- 6. Model Training, Tuning & Evaluation (on SELECTED features) ---
print("\n--- Model Training, Tuning and Evaluation (on Selected Features) ---")
results = {}

# a) Baseline Models
base_models = {
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Gaussian Naive Bayes": GaussianNB()
}
for name, model in base_models.items():
    print(f"  Training {name}...")
    # Note: GaussianNB might perform better on unscaled data, but we'll use scaled for consistency
    model.fit(X_train_selected, y_train)
    y_pred = model.predict(X_test_selected)
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "accuracy": accuracy}
    print(f"    ✅ {name} Accuracy: {accuracy:.4f}")

# b) Tuning Random Forest (More Iterations)
print("  Tuning Random Forest...")
rf = RandomForestClassifier(random_state=RANDOM_STATE)
param_dist_rf = {
    'n_estimators': [100, 200, 300, 500, 1000],
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}
random_search_rf = RandomizedSearchCV(estimator=rf, param_distributions=param_dist_rf,
                                      n_iter=50, cv=3, verbose=1, random_state=RANDOM_STATE, n_jobs=-1, scoring='accuracy') # n_iter=50
random_search_rf.fit(X_train_selected, y_train)
best_rf = random_search_rf.best_estimator_
print(f"    Best Random Forest Parameters: {random_search_rf.best_params_}")
y_pred_rf = best_rf.predict(X_test_selected)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
results["Random Forest (Tuned)"] = {"model": best_rf, "accuracy": accuracy_rf}
print(f"    ✅ Random Forest (Tuned) Accuracy: {accuracy_rf:.4f}")

# c) Tuning XGBoost (More Iterations)
print("  Tuning XGBoost...")
xgb_model = xgb.XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss')
param_dist_xgb = {
    'n_estimators': [100, 200, 300, 500, 1000],
    'max_depth': [3, 5, 7, 9, 11],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.1, 0.2, 0.3]
}
random_search_xgb = RandomizedSearchCV(estimator=xgb_model, param_distributions=param_dist_xgb,
                                       n_iter=50, cv=3, verbose=1, random_state=RANDOM_STATE, n_jobs=-1, scoring='accuracy') # n_iter=50
random_search_xgb.fit(X_train_selected, y_train)
best_xgb = random_search_xgb.best_estimator_
print(f"    Best XGBoost Parameters: {random_search_xgb.best_params_}")
y_pred_xgb = best_xgb.predict(X_test_selected)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
results["XGBoost (Tuned)"] = {"model": best_xgb, "accuracy": accuracy_xgb}
print(f"    ✅ XGBoost (Tuned) Accuracy: {accuracy_xgb:.4f}")

# d) Tuning LightGBM (More Iterations)
print("  Tuning LightGBM...")
lgb_model = lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)
param_dist_lgb = {
    'n_estimators': [100, 200, 300, 500, 1000],
    'max_depth': [-1, 10, 20, 30],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'num_leaves': [31, 50, 70, 100]
}
random_search_lgb = RandomizedSearchCV(estimator=lgb_model, param_distributions=param_dist_lgb,
                                       n_iter=50, cv=3, verbose=1, random_state=RANDOM_STATE, n_jobs=-1, scoring='accuracy') # n_iter=50
random_search_lgb.fit(X_train_selected, y_train)
best_lgb = random_search_lgb.best_estimator_
print(f"    Best LightGBM Parameters: {random_search_lgb.best_params_}")
y_pred_lgb = best_lgb.predict(X_test_selected)
accuracy_lgb = accuracy_score(y_test, y_pred_lgb)
results["LightGBM (Tuned)"] = {"model": best_lgb, "accuracy": accuracy_lgb}
print(f"    ✅ LightGBM (Tuned) Accuracy: {accuracy_lgb:.4f}")

# e) NEW: Ensemble with VotingClassifier
print("  Training Voting Classifier (Ensemble)...")
# Create the ensemble using the *best tuned* models
clf1 = results["Logistic Regression"]["model"]
clf2 = best_rf
clf3 = best_lgb # Using LightGBM as it's often fast and accurate

# 'soft' voting uses probabilities and is often better
voting_model = VotingClassifier(
    estimators=[('lr', clf1), ('rf', clf2), ('lgbm', clf3)],
    voting='soft'
)

voting_model.fit(X_train_selected, y_train)
y_pred_voting = voting_model.predict(X_test_selected)
accuracy_voting = accuracy_score(y_test, y_pred_voting)
results["Voting Classifier"] = {"model": voting_model, "accuracy": accuracy_voting}
print(f"    ✅ Voting Classifier Accuracy: {accuracy_voting:.4f}")


# --- 7. Select Overall Best Model ---
best_model_name = max(results, key=lambda name: results[name]["accuracy"])
best_model = results[best_model_name]["model"]
best_accuracy = results[best_model_name]["accuracy"]

print(f"\n🏆 Overall Best Performing Model: **{best_model_name}** with Accuracy: {best_accuracy:.4f}")
joblib.dump(best_model, BEST_MODEL_FILE)
print(f"--- Best model ({best_model_name}) saved to {BEST_MODEL_FILE} ---")

# --- 8. Feature Importance (from best model if tree-based) ---
if isinstance(best_model, (RandomForestClassifier, xgb.XGBClassifier, lgb.LGBMClassifier)):
    print("\n--- Feature Importances ---")
    importances = best_model.feature_importances_
    # Get the names of the *selected* features
    feature_names = X_processed.columns[selector.get_support()]
    
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
    
    print(f"Top 15 features for {best_model_name}:")
    print(feature_importance_df.head(15))
    
    # Plotting
    try:
        plt.figure(figsize=(10, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance_df.head(15))
        plt.title(f'Top 15 Feature Importances ({best_model_name})')
        plt.tight_layout()
        importance_plot_filename = "feature_importances.png"
        plt.savefig(importance_plot_filename)
        print(f"\nFeature importance plot saved as '{importance_plot_filename}'")
    except Exception as e:
        print(f"Could not generate feature importance plot: {e}")

elif isinstance(best_model, VotingClassifier):
     print("\nFeature importances are not directly available for VotingClassifier.")
     # You can, however, print importances for its sub-models (e.g., best_rf)
     if 'rf' in best_model.named_estimators_:
         try:
            print("--- Feature Importances for Random Forest (sub-model) ---")
            importances = best_model.named_estimators_['rf'].feature_importances_
            feature_names = X_processed.columns[selector.get_support()]
            rf_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
            rf_importance_df = rf_importance_df.sort_values(by='importance', ascending=False)
            print(rf_importance_df.head(15))
         except:
             print("Could not retrieve RF importances.")

else:
    print(f"\nFeature importance analysis not available for {best_model_name}.")


print("\n--- Training Script Finished ---")
print("You can now move all .joblib files to your 'flask_api' folder and run app.py")