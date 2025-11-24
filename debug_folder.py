import pandas as pd
import os

print("--- FOLDER DIAGNOSTIC ---")
print(f"Current Working Directory: {os.getcwd()}")

target_file = "dataset.csv"

if os.path.exists(target_file):
    print(f"\n✅ Found '{target_file}'")
    
    # Try reading normally
    try:
        df = pd.read_csv(target_file)
        print(f"Rows: {len(df)}")
        print(f"Columns detected: {len(df.columns)}")
        print("\nFirst 5 Columns Found:")
        print(df.columns.tolist()[:5])
        
        print("\nChecking for critical columns:")
        if 'status' in df.columns:
            print("  ✅ 'status' column exists.")
        else:
            print("  ❌ 'status' column MISSING.")
            
        if 'Customer_Init_Date' in df.columns:
            print("  ✅ 'Customer_Init_Date' column exists.")
        else:
            print("  ❌ 'Customer_Init_Date' column MISSING.")
            
        # Check if it loaded as 1 big column (delimiter issue)
        if len(df.columns) == 1:
            print("\n⚠️ WARNING: Only 1 column detected!")
            print("This looks like a delimiter issue. The file might be using semicolons (;).")
            print("First row data:", df.iloc[0,0])
            
    except Exception as e:
        print(f"Error reading CSV: {e}")

else:
    print(f"\n❌ ERROR: '{target_file}' does NOT exist in this folder.")
    print("Files found here:")
    for f in os.listdir():
        if f.endswith(".csv"):
            print(f" - {f}")

print("\n-------------------------")