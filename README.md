### This Codebase 
This codebase contains implementations of GPTE (formerly sena2) and related
variational autoencoder models for analyzing perturbation effects in single-cell data used
in the thesis on **Interpretable Single-Cell RNA Sequencing Data Modeling**.


## Model Naming (GPTE / sena2)

The GPTE model was originally named sena2, which is still the case for all the scripts.
For clarity in the results section, the model is referred to as "GPTE".
Internally and in all scripts, the model name remains "sena2". 

### Training

SENA 2/GPTE:

```shell
python3 -m src.sena2.main --model sena2
```

SENA-discrepancy-VAE:

```shell
python3 -m src.sena2.main --model sena
```
discrepancy-VAE:

```shell
python3 -m src.sena2.main --model original
```

### Interaction Analysis 
The trained model must be saved in .results/trained_models (is the default output 
directory when training with main.py)

```shell
python3 -m src.sena2.non_additive_interaction --MODEL_FOLDER GPTE_dynamic_all1
```

## Containers

We are using different Docker containers:

- `sena2_devcontainer`

    A [Dev Container](https://code.visualstudio.com/docs/devcontainers/containers) for developing with [Visual Studio Code](https://code.visualstudio.com).
    It is configured by the files in the folder [`.devcontainer`](.devcontainer).

- `sena2_mlcontainer`:

    A container providing a PyTorch environment with CUDA support for training, validating, and testing models.
    It is configured by the files in the folder [`docker`](docker).

    Build the Docker image:

    ```shell
    docker build --tag sena2_pytorch docker
    ```

    Run the Docker container:

    ```shell
    docker run --detach --tty --volume .:/workspace --gpus all --name sena2_mlcontainer sena2_pytorch
    ```

    Access the Docker container:

    ```shell
    docker exec --interactive --tty sena2_mlcontainer bash
    ```

    You can also try to install the container's pip environment in your native operating system:

    ```shell
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --requirement docker/requirements_other.txt
    pip install --requirement docker/requirements_torch.txt
    ```

**High-Performance Computing (HPC) usage**

For this work, all models were trained and evaluated on a high-performance
computing (HPC) cluster.
The Docker-based ML container described above was therefore converted into a
Singularity image for cluster execution.

## Data

We use a reduced version of the large-scale Perturb-seq dataset from [SENA]:

```shell
wget https://raw.githubusercontent.com/ML4BM-Lab/SENA/refs/heads/master/data/Norman2019_reduced.zip
unzip Norman2019_reduced.zip
rm Norman2019_reduced.zip
```

## Additional Documentation

- Results and Thesis Structure → results/README.md
- HPC Training and Reproducibility → apptainer_singularity/README.md