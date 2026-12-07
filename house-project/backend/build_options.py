"""Optional: build model/options.json (city -> its ZIPs) from the Kaggle data.csv.
Run once from the backend folder:  python build_options.py path/to/data.csv"""
import json, sys
import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data.csv")
zips_by_city = {c: sorted(z.unique()) for c, z in df.groupby("city")["statezip"]}
with open("model/options.json", "w") as f:
    json.dump({"zips_by_city": zips_by_city}, f, indent=2)
print(f"Saved {len(zips_by_city)} cities to model/options.json")
