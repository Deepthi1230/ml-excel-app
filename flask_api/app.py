import pandas as pd
import numpy as np
import regex as re
import joblib
import os
import zipfile
import xlrd
from flask import Flask, request, jsonify

# Import sklearn classes needed for loading the .joblib files
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
import xgboost as xgb
import lightgbm as lgb

# --- Configuration & Artifact Loading ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'preprocessor_combined.joblib')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler_combined.joblib')
MODEL_PATH = os.path.join(BASE_DIR, 'best_model.joblib')
TITLE_MAP_PATH = os.path.join(BASE_DIR, 'title_map.csv')
NUMERIC_IMPUTER_PATH = os.path.join(BASE_DIR, 'numeric_imputer.joblib')
SELECTOR_PATH = os.path.join(BASE_DIR, 'feature_selector.joblib') # <--- THIS WAS LIKELY MISSING

print("Loading ML artifacts...")
try:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    scaler = joblib.load(SCALER_PATH)
    best_model = joblib.load(MODEL_PATH)
    selector = joblib.load(SELECTOR_PATH)  # <--- LOAD THE SELECTOR
    mapping_df = pd.read_csv(TITLE_MAP_PATH)
except FileNotFoundError as e:
    print(f"Error loading artifacts: {e}")
    print("Make sure all .joblib files (including feature_selector.joblib) are in the flask_api folder.")
    exit()

try:
    numeric_imputer = joblib.load(NUMERIC_IMPUTER_PATH)
    print("Numeric imputer loaded.")
except FileNotFoundError:
    numeric_imputer = None

print(f"Model loaded: {type(best_model)}")
print("All artifacts loaded successfully.")

# --- Define Feature Lists ---
numeric_like_features = [
    'Number_of_EUs', 'Month', 'Year', 'Unsubscribe', 'AccessMember',
    'DayOfWeek', 'Quarter', 'has_demo', 'has_quote', 'has_discussion', 'has_contact'
]
categorical_features_ohe = ['City', 'State', 'Customer', 'Vertical', 'LeadSourceInfo', 'Cat']
feature_columns = numeric_like_features + categorical_features_ohe
bool_cols = ['Unsubscribe', 'AccessMember']

# --- Regex Patterns ---
vertical_pattern = r'(Consumer_Elec_Leads|Electronics_Leads|Telecom_Leads|Semiconductor_Leads|Electrical_Leads|Pvt_A&D_Leads|Chem&FMCG_Leads|Automotive_Leads|Other_Leads|Startup_Leads|Startup_Automotive_Leads|Startup_Energy_Leads|Startup_Semiconductor_Leads|Startup_ESO_Leads|Startup_Telecom_Leads|Startup_Electrical_Leads|Startup_Electronics_Leads|Startup_Consumer_Elec_Leads|Startup_Pharma&Health_Leads|Startup_GE_Leads|Startup_Rail_Pvt_Leads|Startup_Metal_Leads|Startup_Chem&FMCG_Leads|Startup_O&G_Pvt_Leads|Startup_D&M_Leads|Startup_Pvt_A&D_Leads|Incubation_Leads|Rail_Pvt_Leads|Automotive_Tier2_Leads|O&G_Pvt_Leads|GE_Energy_Leads|GE_Pharma&Health_Leads|GE_A&D_Leads|Metal_Leads|Pharma&Health_Leads|D&M_Leads|Energy_Leads|ESO_Leads|Sales_Partners_Leads|Outside_India_leads)'
lead_source_pattern = r'(conf|WS|WWS|Int-WB|CD|Course|Conf|I&D|Web|Int-Exb|IN-Exb|CV|Others|CM-WB|Del-Exb|CSR-Act|Partners)'

# --- Helper Function ---
def preprocess_inference_data(df_raw):
    print("Starting inference preprocessing...")
    df_inf_processed = df_raw.copy()
    
    # 1. Date Features
    if 'Customer_Init_Date' in df_inf_processed.columns:
        df_inf_processed['Customer_Init_Date'] = pd.to_datetime(df_inf_processed['Customer_Init_Date'], errors='coerce', format='%m/%d/%y', dayfirst=False)
        primary_date = df_inf_processed['Customer_Init_Date']
    else:
        date_cols_inf = ['End user Init_Date2']
        date_col_to_use = next((c for c in date_cols_inf if c in df_inf_processed.columns), None)
        if date_col_to_use:
            primary_date = pd.to_datetime(df_inf_processed[date_col_to_use], errors='coerce', format='%m/%d/%y', dayfirst=False)
        else:
            primary_date = pd.Series(pd.NaT, index=df_inf_processed.index)
    
    df_inf_processed['Month'] = primary_date.dt.month
    df_inf_processed['Year'] = primary_date.dt.year
    df_inf_processed['DayOfWeek'] = primary_date.dt.dayofweek
    df_inf_processed['Quarter'] = primary_date.dt.quarter
    for col in ['Month', 'Year', 'DayOfWeek', 'Quarter']:
        df_inf_processed[col] = df_inf_processed[col].fillna(0).astype(int)

    # 2. Cat Mapping
    if 'Cat' not in df_inf_processed.columns:
        if 'Title' not in df_inf_processed.columns:
            df_inf_processed['Cat'] = 'Others'
        else:
            df_inf_processed = pd.merge(df_inf_processed, mapping_df[['Title', 'Cat']], on='Title', how='left')
    df_inf_processed['Cat'] = df_inf_processed['Cat'].fillna('Others')

    # 3. Feature Engineering
    df_inf_processed['Vertical'] = ''
    df_inf_processed['LeadSourceInfo'] = ''
    for col in ['has_demo', 'has_quote', 'has_discussion', 'has_contact']:
        df_inf_processed[col] = 0

    comments_col = 'Comments' if 'Comments' in df_inf_processed.columns else None
    lead_src_col = 'Lead Source' if 'Lead Source' in df_inf_processed.columns else None
    
    for index, row in df_inf_processed.iterrows():
        if comments_col and pd.notna(row[comments_col]):
            txt = str(row[comments_col]).lower()
            if 'demo' in txt: df_inf_processed.at[index, 'has_demo'] = 1
            if 'quote' in txt: df_inf_processed.at[index, 'has_quote'] = 1
            if 'discussion' in txt: df_inf_processed.at[index, 'has_discussion'] = 1
            if 'contact' in txt: df_inf_processed.at[index, 'has_contact'] = 1
            
            matches = re.findall(vertical_pattern, str(row[comments_col]))
            if matches: df_inf_processed.at[index, 'Vertical'] = matches[0]

        if lead_src_col and pd.notna(row[lead_src_col]):
            cleaned = str(row[lead_src_col]).replace('&amp;', '&').replace('&#1', '').replace('#10;', '').replace('&amp;#1', '')
            matches = re.findall(lead_source_pattern, cleaned)
            if matches:
                 match = matches[0]
                 df_inf_processed.at[index, 'LeadSourceInfo'] = 'Conf' if match.lower() == 'conf' else match

    df_inf_processed['Vertical'] = df_inf_processed['Vertical'].replace('', 'Other_Leads').fillna('Other_Leads')
    df_inf_processed['LeadSourceInfo'] = df_inf_processed['LeadSourceInfo'].replace('', 'Others').fillna('Others')
    df_inf_processed['LeadSourceInfo'] = df_inf_processed['LeadSourceInfo'].replace('conf', 'Conf')

    # 4. Align
    for col in feature_columns:
        if col not in df_inf_processed.columns: df_inf_processed[col] = 0
    df_features = df_inf_processed[feature_columns].copy()

    for col in categorical_features_ohe:
        if df_features[col].isnull().any(): df_features[col] = df_features[col].fillna('missing')
        if col == 'Customer': df_features[col] = df_features[col].astype(str)
    for col in bool_cols: df_features[col] = df_features[col].astype(int)

    # 5. Transform (OHE + Impute + Scale)
    X_ohe = preprocessor.transform(df_features)
    
    ohe_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features_ohe)
    all_names = np.concatenate([ohe_names, numeric_like_features])
    X_df = pd.DataFrame(X_ohe, columns=all_names, index=df_features.index)

    if numeric_imputer:
        num_cols = X_df.select_dtypes(include=np.number).columns
        if X_df[num_cols].isnull().any().any():
            X_df[num_cols] = numeric_imputer.transform(X_df[num_cols])
    X_df = X_df.fillna(0)
    
    # Match scaler columns
    X_df = X_df[scaler.feature_names_in_]
    X_scaled = scaler.transform(X_df)
    
    # 6. SELECT FEATURES (The Critical Fix)
    print("  - Applying feature selection...")
    X_final = selector.transform(X_scaled) # <--- THIS REDUCES 63 COLUMNS TO 32
    
    print(f"Preprocessing complete. Input shape: {X_final.shape}")
    return X_final

# --- API Route ---
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files: return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '': return jsonify({'error': 'No selected file'}), 400

    if file:
        try:
            ext = os.path.splitext(file.filename)[1].lower()
            df_raw = None
            
            if ext in ['.xls', '.xlsx']:
                try:
                    file.seek(0)
                    df_raw = pd.read_excel(file, engine=None)
                except Exception:
                    file.seek(0)
                    try: df_raw = pd.read_csv(file)
                    except Exception as e: return jsonify({'error': str(e)}), 400
            else:
                file.seek(0)
                try: df_raw = pd.read_csv(file)
                except Exception as e: return jsonify({'error': str(e)}), 400

            if df_raw is None: return jsonify({'error': 'Could not read file'}), 500

            if 'End_User_ID' not in df_raw.columns or 'Customer_ID' not in df_raw.columns:
                 return jsonify({'error': "File missing End_User_ID or Customer_ID"}), 400
                 
            df_ids = df_raw[['End_User_ID', 'Customer_ID']].copy()

            # Preprocess
            X_final = preprocess_inference_data(df_raw)
            
            # Predict
            preds = best_model.predict(X_final)
            probs = best_model.predict_proba(X_final)[:, 1]
            
            df_ids['Predicted_Status_Code'] = preds
            df_ids['Prediction_Probability_Won_Qualified'] = probs
            
            return jsonify(df_ids.to_dict(orient='records'))
    
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)}), 500

@app.route('/')
def home():
    return jsonify({
        "message": "ML Excel Prediction API is running!",
        "usage": "Send a POST request with an Excel file to /predict",
        "status": "online"
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
