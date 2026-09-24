### GPTE - Gene-Pathway Tranformer Encoder 

Implementation of **GPTE** and related variational autoencoder models for analyzing perturbation effects in single-cell RNA-seq data, as used in the paper **[Title]**.

## Containers

We are using different Docker containers:

- `gpte_devcontainer`

    A [Dev Container](https://code.visualstudio.com/docs/devcontainers/containers) for developing with [Visual Studio Code](https://code.visualstudio.com).
    It is configured by the files in the folder [`.devcontainer`](.devcontainer).

- `gpte_mlcontainer`:

    A container providing a PyTorch environment with CUDA support for training, validating, and testing models.
    It is configured by the files in the folder [`docker`](docker).

    Build the Docker image:

    ```shell
    docker build --tag gpte_pytorch docker
    ```

    Run the Docker container:

    ```shell
    docker run --detach --tty --volume .:/workspace --gpus all --name gpte_mlcontainer gpte_pytorch
    ```

    Access the Docker container:

    ```shell
    docker exec --interactive --tty gpte_mlcontainer bash
    ```

    You can also try to install the container's pip environment in your native operating system:

    ```shell
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --requirement docker/requirements_other.txt
    pip install --requirement docker/requirements_torch.txt
    ```
## Data

We use two large-scale Perturb-seq datasets:

1. A reduced version of the Norman et al. 2019 dataset (originally used in SENA)
```shell
cd data

wget https://raw.githubusercontent.com/ML4BM-Lab/SENA/refs/heads/master/data/Norman2019_reduced.zip
unzip Norman2019_reduced.zip
rm Norman2019_reduced.zip
```
2. A reduced version of the Wessel et al. 2023 dataset (standard preprocessing after Wolf et al. 2018)
```shell

cd data/wessel_dataset
wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq_and%5FGSE213957%5FHEX293FTstabRNA%2Etar%2Egz" -O THP1_CaRPool-seq.tar.gz
wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq%2Emetadata%2Etsv%2Egz" -O THP1_metadata.tsv.gz
tar -xvf THP1_CaRPool-seq.tar.gz
gunzip -vf THP1_metadata.tsv.gz 

cd ../..
python wessel_preprocessing.py

cd data/wessel_dataset
rm THP1-CaRPool-seq_and_HEK293FTstabRNA.*.gz
rm THP1-CaRPool-seq_and_HEK293FTstabRNA.*.tsv
rm THP1_metadata.tsv
rm THP1_CaRPool-seq.tar.gz

```

## Training

GPTE:

```shell
python -m src.gpte.main --model gpte [--edim] [--heads] [--layers] [--mask_type]
```

SENA:

```shell
python -m src.gpte.main --model sena [--sena_lambda]

```

dVAE:

```shell
python -m src.gpte.main --model original
```
| **Argument** | **Default** | **Description** |
|---|---|---|
|--train_only|False|By default training is followed by an aggrevated evaluation of all model runs done in that training. This can be deactivated using this arguments. Additionally the automatic evaluation can be altered by all arguments metioned under [Evaluation](https://github.com/tnt-LUH/GPTE#evaluation). |
|--savedir_base_train|"./results/trained_models"|Output directory for trained models.|
|--name_train|"example"|Name of the model trained in that execution.|
|‑‑dataset_name_train|"Norman2019_reduced"|To use the wessel dataset: "wessel_thp1"|
|--mxAlpha|0.1|Maximum value the MMD loss terms contribution to the total loss term is scaled by.|
|--alpha_schedule|1|0 - warm up 5 epoch; 1 - no warm up|
|--seed_train|42|-|
|--num_runs_train|1|A single integer signifying the number of training runs. Model runs > 1 are done on varying seeds by default. The first models seed is the one set by --seed_train, every following models seed will be set to seed_train + model run ID.| 


## Evaluation 
| **Argument** | **Default** | **Description** |
|---|---|---|
|--eval_only|False|This argument allows to individually run the evaluation. If activated 3 more arguments need to be spescified by the User: --name_eval, --runs_eval and ‑‑dataset_name_eval | 
|--name_eval|example|Name of folder contining trained model runs.| 
|--runs_eval|[]|A list of Run IDs to be evaluated, can but do not have to be all model runs contained in folder| 
|--savedir_base_eval|"./results/evaluation"|Output directory for evaluation results.| 
|--batch_size_eval|32|-| 
|‑‑dataset_name_eval|"Norman2019_reduced"|Has to be the dataset the models were trained on, alternatively "wessel_thp1". If training and evaluation are run in one execution the argument is set automatically.| 
|--seed_eval|13|-| 

By default models for evaulation are serached for in "./results/trained_models". In the case of training and evalutaion done in a single execution it is searched for in the folder spesified under --savedir_base_train for that execution.


**High-Performance Computing (HPC) usage**

For this work, all models were trained and evaluated on a high-performance
computing (HPC) cluster.
The Docker-based ML container described above was therefore converted into a
Singularity image for cluster execution.


## Additional Documentation

- HPC training → [apptainer_singularity/README.md](https://github.com/tnt-LUH/GPTE/blob/main/apptainer_singularity/README.md)
- Grid search reproducibility → [experiments/README.md](https://github.com/tnt-LUH/GPTE/blob/main/experiments/README.md)

