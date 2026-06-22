### This Codebase 
This codebase contains implementations of GPTE (formerly sena2) and related
variational autoencoder models for analyzing perturbation effects in single-cell data used
in the paper **......**.


## Model Naming (GPTE / sena2)

The GPTE model was originally named sena2, which is still the case for all the scripts.
For clarity in the results section, the model is referred to as "GPTE".
Internally and in all scripts, the model name remains "sena2". 

### Training

SENA 2/GPTE:

```shell
python3 -m src.sena2.main --model sena2
```
Additional Arguments:

--edim  
--heads  
--layers  

SENA:

```shell
python3 -m src.sena2.main --model sena
```
Additional Arguments:

--sena_lambda

dVAE:

```shell
python3 -m src.sena2.main --model original
```
Additional general arguments: 

--train_only True (By default training is followed by an aggrevated evaluation of all model runs done in that training. This can be deactivated using this arguments. Additionally the automatic evaluation can be altered by all arguments metioned under "Evaluation")

--savedir_base_train "./results/trained_models"  
--name_train example    
--dataset_name_train Norman2019_reduced

The different loss scheudle settings tested to improve training stability of the GPTE on the Norman2019_reduced dataset can be altered as follows:   
--mxAlpha 1.0    
--alpha_schedule 0 or 1 (warm up 5 epochs| no warm up)  
--mxBeta 1.0  
--beta_schedule 0 or 1 (warm up 10 epochs | no warm up)  

--seed_train 42  
--num_runs_train 1 (Training of model runs > 1 are done on varying seeds by default. The first models seed is the one set by   
--seed_train, every following models seed will be set to seed_train + model runs ID)  


### Evaluation 

The evaluation is run over the main.py file via two options: 
1. By default training is followed by an aggrevated evaluation of all model runs done in that training.
2. Alternative the evaluation can be run individually using the argument ```--eval_only True``` . In this case 2 more arguments need to be spescified by the User:

    --name_eval example (Name of folder contining trained model runs)  
    --runs_eval 1 2 5 (Number of runs to be evaluated, can but do not have to be all model runs contained in folder)  

By default models for evaulation only are serached for in "./results/trained_models". 
In the case of training and evalutaion done in a single execution it is searched for in the folder spesified under --savedir_base_train for that execution.

Additional Arguments:   
    --savedir_base_eval (Output directory for evaluation results)  
    --dataset_name_eval Norman2019_reduced  
    --batch_size_eval 32   
    --seed_eval 13   
    --device_eval  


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

We use two large-scale Perturb-seq datasets:

1. A reduced version of the Norman et al. 2019 dataset (originally used in SENA)
```shell
wget https://raw.githubusercontent.com/ML4BM-Lab/SENA/refs/heads/master/data/Norman2019_reduced.zip
unzip Norman2019_reduced.zip
rm Norman2019_reduced.zip
```
2. A reduced version of the Wessel et al. 2023 dataset (Standard preprocessing after Wolf et al. 2018)
```shell

cd data/wessel_dataset

wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq_and%5FGSE213957%5FHEX293FTstabRNA%2Etar%2Egz" -O THP1_CaRPool-seq.tar.gz

wget "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE213957&format=file&file=GSE213957%5FTHP1%2DCaRPool%2Dseq%2Emetadata%2Etsv%2Egz" -O THP1_metadata.tsv.gz

tar -xvf THP1_CaRPool-seq.tar.gz

tar -xvf THP1_metadata.tsv.gz 

python data/wessel_dataset/wessel_preprocessing.py

rm THP1-CaRPool-seq_and_HEK293FTstabRNA.*.gz
rm THP1-CaRPool-seq_and_HEK293FTstabRNA.*.tsv
rm THP1_metadata.tsv
rm THP1_CaRPool-seq.tar.gz

```

## Additional Documentation

- Results and Thesis Structure → results/README.md
- HPC Training and Reproducibility → apptainer_singularity/README.md