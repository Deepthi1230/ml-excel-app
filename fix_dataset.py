import pandas as pd
import os
import shutil

# Configuration
INPUT_FILE = "dataset.csv"
BACKUP_FILE = "dataset_backup.csv"
TEMP_FILE = "dataset_fixed_temp.csv"

# The correct headers for your data (determined from your previous outputs)
HEADERS = [
    'End_User_ID', 'Customer_ID', 'Customer_Init_Date', 'Department', 
    'Address', 'City', 'Zip_Code', 'Customer', 'Comments', 'State', 
    'Number_of_EUs', 'Title', 'Unsubscribe', 'AccessMember', 'Lead Source', 'status'
]

def fix_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found.")
        return

    print(f"Reading {INPUT_FILE} as raw text...")
    
    with open(INPUT_FILE, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    print(f"Read {len(lines)} lines.")

    if not lines:
        print("File is empty!")
        return

    # Check if first line is already headers
    first_line = lines[0].strip().replace('"', '') # Remove quotes for checking
    if first_line.startswith("End_User_ID"):
        print("✅ Headers already appear to be present.")
        clean_lines = lines
    else:
        print("⚠️ Headers missing. Adding headers...")
        # Add headers to the start of the list
        header_line = ",".join(HEADERS) + "\n"
        clean_lines = [header_line] + lines

    # Process lines to fix "1 column" issue (remove outer quotes if present)
    final_lines = []
    for line in clean_lines:
        line = line.strip()
        # If the entire line is wrapped in double quotes, remove them
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        final_lines.append(line + "\n")

    # Save to a temporary file first
    print(f"Saving fixed data to {TEMP_FILE}...")
    with open(TEMP_FILE, 'w', encoding='utf-8') as f:
        f.writelines(final_lines)

    # Verify the fix
    try:
        df = pd.read_csv(TEMP_FILE)
        print(f"✅ Verification successful!")
        print(f"   - Columns detected: {len(df.columns)}")
        print(f"   - Rows detected: {len(df)}")
        
        if 'status' in df.columns:
            print("   - 'status' column found: YES")
        else:
            print("   - 'status' column found: NO (Something is still wrong)")
            return

        # If successful, backup original and rename new one
        print(f"Backing up original to {BACKUP_FILE}...")
        shutil.copy(INPUT_FILE, BACKUP_FILE)
        
        print(f"Overwriting {INPUT_FILE} with fixed version...")
        shutil.move(TEMP_FILE, INPUT_FILE)
        print("Done! You can now run train_model.py")

    except Exception as e:
        print(f"❌ Verification failed: {e}")
        print("The fixed file might still have issues. Check dataset_fixed_temp.csv")

if __name__ == "__main__":
    fix_dataset()