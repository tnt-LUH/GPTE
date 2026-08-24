import glob
import json
import pandas as pd

def load_results(pattern: str, mask_name: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(pattern):
        with open(f) as fh:
            r = json.load(fh)
        r["mask_type"] = mask_name
        rows.append(r)
    return pd.DataFrame(rows)

df_static = load_results("./experiments/grid_search/wessel/summaries_static/trial_*.json", "static")
df_dynamic = load_results("./experiments/grid_search/wessel/summaries_dynamic/trial_*.json", "dynamic")
df_none = load_results("./experiments/grid_search/wessel/summaries_none/trial_*.json", "none")
 
df_all = pd.concat([df_static, df_dynamic, df_none], ignore_index=True)
df_all = df_all[df_all["status"] == "ok"] 

top_per_mask = (
    df_all.sort_values("score", ascending=False)
    .groupby("mask_type")
    .head(3)
    .reset_index(drop=True)
)

print(top_per_mask[["mask_type", "edim", "heads", "layers", "score"]])
top_per_mask.to_csv("./experiments/grid_search/top_configs_wessel_stage2.csv", index=False)