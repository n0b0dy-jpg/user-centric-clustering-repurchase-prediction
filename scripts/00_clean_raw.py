"""
Member A - Step 0: clean the RAW public dataset into retail_clean.csv.
Source: UCI Online Retail II (Daqing Chen, 2012, DOI 10.24432/C5CG6D)
        https://archive.ics.uci.edu/dataset/502/online+retail+ii
Input : online_retail_II.xlsx  (two sheets: Year 2009-2010, Year 2010-2011)
Output: retail_clean.csv
Run this BEFORE 01_build_real_data.py if you want to reproduce from scratch.
"""
import pandas as pd

SRC = r"online_retail_II.xlsx"
OUT = r"retail_clean.csv"

# 1. read both year sheets and stack them
xls = pd.ExcelFile(SRC)
frames = []
for sheet in xls.sheet_names:
    frames.append(pd.read_excel(xls, sheet_name=sheet))
df = pd.concat(frames, ignore_index=True)

# 2. standardise column names (raw header uses "Customer ID" with a space)
df.columns = ["Invoice", "StockCode", "Description", "Quantity",
              "InvoiceDate", "Price", "CustomerID", "Country"]

# 3. cleaning rules
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df = df.dropna(subset=["CustomerID", "InvoiceDate"])
df = df[df["Quantity"] > 0]
df["Revenue"] = df["Quantity"] * df["Price"]
df = df[df["Revenue"] > 0]

df.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(df)} rows, {df.CustomerID.nunique()} customers")
