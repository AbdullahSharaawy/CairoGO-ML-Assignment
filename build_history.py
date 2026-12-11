"""Build customer_history.csv (customer_id,completed_trips) for policy.py.

python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
pack = sys.argv[1]

frames = []
for name in ("trips.csv", "recent_labelled.csv"):
    frames.append(pd.read_csv(os.path.join(pack, name), usecols=["customer_id", "request_failed"]))
both = pd.concat(frames, ignore_index=True)

completed = both.loc[both["request_failed"] == 0, "customer_id"].value_counts()
hist = completed.rename_axis("customer_id").reset_index(name="completed_trips")
hist["completed_trips"] = hist["completed_trips"].astype(int)
hist = hist.sort_values("customer_id").reset_index(drop=True)
hist.to_csv(os.path.join(HERE, "customer_history.csv"), index=False)
print(f"wrote customer_history.csv with {len(hist)} customers")
