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
    parser.add_argument(
        "--summaries_base_dir",
        type=str,
        default="./experiments/grid_search/wessel",
        help="Directory containing summaries_<mask_type> subfolders "
             "(e.g. summaries_static/trial_*.json).",
    )
    parser.add_argument(
        "--mask_types",
        type=str,
        nargs="+",
        default=["static", "dynamic", "none"],
        help="Mask types to include. Each expects a "
             "summaries_<mask_type> subfolder under --summaries_base_dir.",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=3,
        help="Number of top configs to keep per mask type.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="wessel",
        help="Used to name the output csv: "
             "top_configs_<dataset_name>_stage2.csv (ignored if --output_csv is set).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Explicit output csv path. Overrides --dataset_name naming if set.",
    )
    args = parser.parse_args()

    dfs = []
    for mask_name in args.mask_types:
        pattern = f"{args.summaries_base_dir}/summaries_{mask_name}/trial_*.json"
        dfs.append(load_results(pattern, mask_name))

    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all[df_all["status"] == "ok"]

    top_per_mask = (
        df_all.sort_values("score", ascending=False)
        .groupby("mask_type")
        .head(args.top_n)
        .reset_index(drop=True)
    )
    print(top_per_mask[["mask_type", "edim", "heads", "layers", "score"]])

    output_csv = args.output_csv or f"./experiments/grid_search/top_configs_{args.dataset_name}_stage2.csv"
    top_per_mask.to_csv(output_csv, index=False)
    print(f"Wrote {len(top_per_mask)} rows to {output_csv}")


if __name__ == "__main__":
    main()
