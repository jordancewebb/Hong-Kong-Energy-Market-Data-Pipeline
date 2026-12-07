
import io
import os
import tempfile
import time
from functools import reduce

import boto3
import numpy as np
import pandas as pd
import requests
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from sklearn.metrics import mean_squared_error as mse
from sklearn.model_selection import train_test_split

load_dotenv()
# Alternate direct usage:
storage_options = {
    "key": os.getenv('AWS_ACCESS_KEY_ID'),
    "secret": os.getenv('AWS_SECRET_ACCESS_KEY'),
}

#Step 1. Extract
base_url = "https://webb-database.com/dbpub/chart.asp?c="

chart_list = {
    1:"GAS_CONS_BY_USER_TYPE",
    2:"ELEC_CONS_BY_USER_TYPE",
    3:"NET_IMPORTS_OIL",
    4:"NET_IMPORTS_GAS",
    5: "NET_IMPORTS_COAL",
    6: "IMPORT_PRICES_OIL",
    7: "IMPORT_PRICES_GAS",
    8: "IMPORT_PRICES_COAL",
    13: "LPG_INTERNATIONAL_PRICE",
    14: "ELEC_GAS_CONS"}

dataframes = []
def fetch_chart_dataframe(id, name):
    url = base_url + str(id)
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    
    try:
        df = pd.read_html(io.StringIO(response.text))[0]
    except ValueError as err:
        raise RuntimeError(
            f"Chart {id} ({name}) returned no table; "
            f"status={response.status_code}, "
            f"content-type={response.headers.get('Content-Type')!r}, "
            f"body={response.text[:300]!r}"
        ) from err

    # Convert the date values from strings to datetime now for ease of use later.
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

    # Prefix the name to avoid collision, keep the dates the same because we merge on those
    date_col = df.columns[0]
    # Create a dictionary mapping for renaming columns
    rename_dict = {col: name + "_" + str(col) for col in df.columns if col != date_col}
    df = df.rename(columns=rename_dict)
    return df

for id, name in chart_list.items():
    #print(f"Fetching {name}")
    try:
        dataframe = fetch_chart_dataframe(id, name)
    except RuntimeError as err:
        print(err)
        continue
    #print(dataframe.head())
    dataframes.append(dataframe)
    #site gets angry if you scrape too fast
    time.sleep(10)

#Step 2. Merge
# Merge using the first column of each dataframe (e.g., 'Month' vs 'Quarter')
wide_dataframe = reduce(
    lambda left, right: pd.merge(
        left,
        right,
        left_on=left.columns[0],
        right_on=right.columns[0],
        how="outer"
    ).drop(columns=[right.columns[0]] if left.columns[0] != right.columns[0] else []),
    dataframes
)
wide_dataframe.melt(id_vars='Month')
print(wide_dataframe.head())
wide_dataframe.to_parquet('s3://honk-kong-energy-datalake-bucket-730335296039-us-east-2-an/dataframes/dataframe.parquet')

#Step 3. Train
features = wide_dataframe.drop('Month',axis=1)
target = pd.DatetimeIndex(
    pd.to_datetime(wide_dataframe['Month'], errors='coerce')
).to_julian_date()  # Convert datetime to Julian date for regression

X_train, x_val, Y_train, Y_val = train_test_split(
    features, target, random_state=2023, test_size=0.15
)

model = CatBoostRegressor(loss_function='RMSE')
model.fit(X_train, Y_train.to_numpy(), verbose=100)

# Generate predictions on the training and validation sets using the trained 'model'
y_train = model.predict(X_train)
y_val = model.predict(x_val)

# Calculate and print the Root Mean Squared Error (RMSE) for training and validation sets
print("Training RMSE: ", np.sqrt(mse(Y_train, y_train)))
print("Validation RMSE: ", np.sqrt(mse(Y_val, y_val)))
#Step 4. Save
with tempfile.TemporaryDirectory() as tmpdir:
    local_model_path = os.path.join(tmpdir, "model.cbm")
    model.save_model(local_model_path)
    boto3.client('s3').upload_file(local_model_path, 'honk-kong-energy-datalake-bucket-730335296039-us-east-2-an', 'models/model.cbm')
