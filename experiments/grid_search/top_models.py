import argparse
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--static_dir", type=str, default="./experiments/grid_search/wessel/summaries_static",
                         help="Directory containing trial_*.json for mask_type=static.")
    parser.add_argument("--dynamic_dir", type=str, default="./experiments/grid_search/wessel/summaries_dynamic",
                         help="Directory containing trial_*.json for mask_type=dynamic.")
    parser.add_argument("--none_dir", type=str, default="./experiments/grid_search/wessel/summaries_none",
                         help="Directory containing trial_*.json for mask_type=none.")
    parser.add_argument("--top_n", type=int, default=3,
                         help="Number of top configs to keep per mask type.")
    parser.add_argument("--output_csv", type=str, default="./experiments/grid_search/top_configs_wessel_stage2.csv",
                         help="Path to write the resulting stage-2 csv to.")
    args = parser.parse_args()

    df_static = load_results(f"{args.static_dir}/trial_*.json", "static")
    df_dynamic = load_results(f"{args.dynamic_dir}/trial_*.json", "dynamic")
    df_none = load_results(f"{args.none_dir}/trial_*.json", "none")

    df_all = pd.concat([df_static, df_dynamic, df_none], ignore_index=True)
    df_all = df_all[df_all["status"] == "ok"]

    top_per_mask = (
        df_all.sort_values("score", ascending=False)
        .groupby("mask_type")
        .head(args.top_n)
        .reset_index(drop=True)
    )
    print(top_per_mask[["mask_type", "edim", "heads", "layers", "score"]])

    top_per_mask.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(top_per_mask)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()