import pandas as pd
import numpy as np

# ==============================================================================
#  CONTROL SWITCH: CHOOSE WHICH DATASET TO GENERATE
# ==============================================================================
# Set to FALSE for Paper 1 (Advanced Dynamic Fleet Model)
# Set to TRUE for Paper 2 (Physics-Based Fleet Model)
include_physics_proxies = False 

# ==============================================================================
#  STAGE 1: THE PREPROCESSING FUNCTION
# ==============================================================================
def create_gold_standard_dataset(infile_path):
    """
    This function takes a raw data file for a single ship and engineers the
    most advanced and complete feature set possible, with robust data cleaning.
    """
    print(f"\n--- Processing Raw Data From: {infile_path} ---")
    df = pd.read_csv(infile_path)

    # --- 1. DATETIME AND SORTING ---
    df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce')
    df = df.dropna(subset=['DateTime'])
    df = df.sort_values(by='DateTime').reset_index(drop=True)

    # --- 2. ADVANCED TEMPORAL FEATURES ---
    df['DayOfYear'] = df['DateTime'].dt.dayofyear
    df['Month'] = df['DateTime'].dt.month

    # --- 3. TARGET VARIABLE (Corrected Naming) ---
    if {'FuelCon','Hours'}.issubset(df.columns):
        df['FuelRate_mt_hr'] = df['FuelCon'] / df['Hours'].replace(0, np.nan)
    else:
        df['FuelRate_mt_hr'] = np.nan

    # --- 4. DYNAMIC, PERFORMANCE & ENGINE FEATURES ---
    df['RPM'] = df['RPM'] if 'RPM' in df.columns else np.nan
    df['Perf.Speed'] = df['Perf.Speed'] if 'Perf.Speed' in df.columns else np.nan
    df['SpeedDeviation'] = (df['Perf.Speed'] - df['Speed']) if {'Perf.Speed', 'Speed'}.issubset(df.columns) else np.nan
    df['Speed_delta'] = df['Speed'].diff()
    df['RPM_delta'] = df['RPM'].diff()

    # --- 5. COMPLETE ENVIRONMENTAL & RELATIVE DIRECTION FEATURES ---
    # Wind
    df['WindSpeed'] = (df['u10_ms']**2 + df['v10_ms']**2)**0.5 * 1.94384 if {'u10_ms','v10_ms'}.issubset(df.columns) else np.nan
    df['WindDir']   = (np.degrees(np.arctan2(df['u10_ms'], df['v10_ms'])) + 360) % 360 if {'u10_ms','v10_ms'}.issubset(df.columns) else np.nan
    # Current
    df['CurrentSpeed'] = df['cmems_current_speed_ms'] * 1.94384 if 'cmems_current_speed_ms' in df.columns else np.nan
    df['CurrentDir'] = df['cmems_current_dir_deg'] if 'cmems_current_dir_deg' in df.columns else np.nan
    # Waves (Complete)
    df['SwellHeight'] = df['shts_m'] if 'shts_m' in df.columns else np.nan
    df['SwellDir'] = df['mdts_deg'] if 'mdts_deg' in df.columns else np.nan
    df['SwellPeriod'] = df['mpts_s'] if 'mpts_s' in df.columns else np.nan
    df['WindWaveHeight'] = df['shww_m'] if 'shww_m' in df.columns else np.nan
    # Sea State
    df['SST'] = df['cmems_sea_temp_c'] if 'cmems_sea_temp_c' in df.columns else (df['sst_k'] - 273.15 if 'sst_k' in df.columns else np.nan)
    df['Salinity'] = df['cmems_salinity'] if 'cmems_salinity' in df.columns else np.nan
    df['SSH'] = df['cmems_ssh_m'] if 'cmems_ssh_m' in df.columns else np.nan
    
    # Relative Directions
    if {'Course', 'WindDir', 'SwellDir'}.issubset(df.columns):
        df['RelativeWindDir'] = (df['WindDir'] - df['Course'] + 180) % 360 - 180
        df['RelativeSwellDir'] = (df['SwellDir'] - df['Course'] + 180) % 360 - 180
    else:
        df['RelativeWindDir'], df['RelativeSwellDir'] = np.nan, np.nan

    # --- 6. CONDITIONAL PHYSICS-BASED PROXIES (FOR PAPER 2) ---
    if include_physics_proxies:
        df['Power_Proxy_Speed_Cubed'] = df['Speed']**3 if 'Speed' in df.columns else np.nan
        df['WindResistance_Proxy'] = df['WindSpeed']**2 * np.cos(np.radians(df['RelativeWindDir'])) if {'WindSpeed', 'RelativeWindDir'}.issubset(df.columns) else np.nan
        df['SwellResistance_Proxy'] = df['SwellHeight']**2 * np.cos(np.radians(df['RelativeSwellDir'])) if {'SwellHeight', 'RelativeSwellDir'}.issubset(df.columns) else np.nan
        df['WindSideForce_Proxy'] = df['WindSpeed']**2 * np.abs(np.sin(np.radians(df['RelativeWindDir']))) if {'WindSpeed', 'RelativeWindDir'}.issubset(df.columns) else np.nan
        df['CurrentResistance_Proxy'] = df['CurrentSpeed'] * np.cos(np.radians(df['RelativeCurrentDir'])) if {'CurrentSpeed', 'RelativeCurrentDir'}.issubset(df.columns) else np.nan

    # --- 7. FINAL COLUMN SELECTION ---
    final_cols = [
        'FuelRate_mt_hr', 'Speed', 'RPM', 'Perf.Speed', 'SpeedDeviation',
        'Speed_delta', 'RPM_delta', 'DayOfYear', 'Month', 'WindSpeed', 'CurrentSpeed',
        'SwellHeight', 'SwellPeriod', 'WindWaveHeight', 'RelativeWindDir', 
        'RelativeSwellDir', 'SST', 'Salinity', 'SSH'
    ]
    if include_physics_proxies:
        final_cols.extend(['Power_Proxy_Speed_Cubed', 'WindResistance_Proxy', 'SwellResistance_Proxy', 
                           'WindSideForce_Proxy', 'CurrentResistance_Proxy'])
        
    model_df = df[[col for col in final_cols if col in df.columns]].copy()
    
    # --- 8. ROBUST DATA CLEANING ---
    initial_rows = len(model_df)
    model_df = model_df[model_df['FuelRate_mt_hr'] > 0.1]
    model_df = model_df[model_df['Speed'] > 1.0]
    model_df = model_df[model_df['RPM'] > 30.0]
    model_df.dropna(inplace=True)
    final_rows = len(model_df)
    
    print(f"  - Cleaned data from {initial_rows} to {final_rows} valid 'underway' rows.")
    return model_df

# ==============================================================================
#  STAGE 2: THE COMBINING SCRIPT
# ==============================================================================
# --- Step 1: Define your fleet's data ---
fleet_data = {
    "ship1": {"raw_path": r"C:\Users\Dell\OneDrive - Noida Institute of Engineering and Technology\DataSet\RawDataFileForPreprocessing\Ship1(Aarti).csv", "particulars": {"Built": 2006, "GT": 40086, "DWT": 77250, "Length": 225, "Breadth": 32}},
    "ship2": {"raw_path": r"C:\Users\Dell\OneDrive - Noida Institute of Engineering and Technology\DataSet\RawDataFileForPreprocessing\Ship2(Anosha).csv", "particulars": {"Built": 2009, "GT": 888397, "DWT": 169056, "Length": 288, "Breadth": 45}},
    "ship3": {"raw_path": r"C:\Users\Dell\OneDrive - Noida Institute of Engineering and Technology\DataSet\RawDataFileForPreprocessing\Ship3(Tanaya).csv", "particulars": {"Built": 2013, "GT": 45967, "DWT": 83987, "Length": 235, "Breadth": 32}}
}
list_of_ship_dfs = []

# --- Step 2: Process each ship and add its particulars ---
for ship_name, data in fleet_data.items():
    processed_df = create_gold_standard_dataset(data["raw_path"])
    for key, value in data["particulars"].items():
        processed_df[key] = value
    list_of_ship_dfs.append(processed_df)

# --- Step 3: Concatenate into one master fleet dataframe ---
df_fleet = pd.concat(list_of_ship_dfs, ignore_index=True)

# --- Step 4: Save the final, unified fleet dataset ---
if include_physics_proxies:
    outfile_fleet_csv = "fleet_dataset_paper2_physics_gold_standard.csv"
    print(f"\n✅ Final Physics-Based Fleet Dataset (for Paper 2) saved to: {outfile_fleet_csv}")
else:
    outfile_fleet_csv = "fleet_dataset_paper1_dynamic_gold_standard.csv"
    print(f"\n✅ Final Dynamic Fleet Dataset (for Paper 1) saved to: {outfile_fleet_csv}")

df_fleet.to_csv(outfile_fleet_csv, index=False)
print(f"Total shape of combined fleet data: {df_fleet.shape}")