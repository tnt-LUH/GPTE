import os

import pandas as pd
import scanpy as sc
import scipy.io


def load_lane(lane_num: int, data_dir: str) -> sc.AnnData:
    prefix = f"THP1-CaRPool-seq_and_HEK293FTstabRNA.GEXGDO{lane_num}"

    features = pd.read_csv(
        os.path.join(data_dir, f"{prefix}.features.tsv.gz"), header=None, sep="\t"
    )

    # Filter nur Gene Expression Features
    gene_mask = features[2] == "Gene Expression"
    features = features[gene_mask]

    matrix = scipy.io.mmread(
        os.path.join(data_dir, f"{prefix}.matrix.mtx.gz")
    ).T.tocsr()

    # Nur Gene Expression Spalten behalten
    matrix = matrix[:, gene_mask.values]

    barcodes = pd.read_csv(
        os.path.join(data_dir, f"{prefix}.barcodes.tsv.gz"), header=None
    )[0].values
    barcodes = [f"L{lane_num}_{bc}" for bc in barcodes]

    adata = sc.AnnData(X=matrix)
    adata.obs_names = barcodes
    adata.var_names = features[0].values
    adata.var["gene_name"] = features[1].values

    return adata


def main():
    data_dir = "data/wessel_dataset"

    # Load metadata first
    print("Loading metadata...")
    metadata = pd.read_csv(
        os.path.join(data_dir, "THP1_metadata.tsv"), sep="\t", index_col=0
    )

    # Load and filter lanes one by one
    print("Loading lanes...")
    lane_adatas = []
    for i in range(1, 5):
        adata_lane = load_lane(i, data_dir)
        # Filter zu THP1 Zellen sofort
        common = adata_lane.obs_names.intersection(metadata.index)
        adata_lane = adata_lane[common].copy()
        print(f"Lane {i}: {adata_lane.n_obs} THP1 cells")
        lane_adatas.append(adata_lane)

    # Merge gefilterte Lanes
    adata = sc.concat(lane_adatas)
    print(f"Total THP1 cells: {adata.n_obs}")

    # Add metadata
    adata.obs = metadata.loc[adata.obs_names]

    # Standard preprocessing
    print("Preprocessing...")

    # min_genes=200 per cell already is at 1003

    # min_cells=3 per gene
    sc.pp.filter_genes(adata, min_cells=3)

    # pct_counts_mt < 10-20% already done

    # normalize_total
    sc.pp.normalize_total(adata, target_sum=1e4)

    # log1p
    sc.pp.log1p(adata)

    # highly_variable_genes(n_top_genes=5000)
    sc.pp.highly_variable_genes(adata, n_top_genes=5000)
    adata = adata[:, adata.var["highly_variable"]]

    # Print cell counts per perturbation class
    print("\nCell counts per Guide.Class:")
    print(adata.obs["Guide.Class"].value_counts())

    # Save
    output_path = os.path.join(data_dir, "THP1_carpool_processed.h5ad")
    adata.write_h5ad(output_path)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()

# Cell counts per Guide.Class:
# Guide.Class
# Dual      28095
# Single     2188
# NT          424
# 5000 highly variable Gene


# wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq_and%5FGSE213957%5FHEX293FTstabRNA%2Etar%2Egz" -O THP1_CaRPool-seq.tar.gz

# wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq%2Emetadata%2Etsv%2Egz" -O THP1_metadata.tsv.gz
