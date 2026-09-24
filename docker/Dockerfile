#FROM ubuntu:22.04

#Base-Image mit Python 3.12
FROM mcr.microsoft.com/devcontainers/python:1-3.12-bullseye

WORKDIR /workspace/

ENV DEBIAN_FRONTEND=noninteractive

RUN rm -f /etc/apt/sources.list.d/yarn.list
RUN apt-get update && \
    apt-get install --yes --no-install-recommends \
        curl \
        git \
        wget && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements_other.txt requirements_torch.txt ./

RUN pip install --root-user-action ignore --upgrade pip && \
    pip install --root-user-action ignore --requirement requirements_other.txt && \
    pip install --root-user-action ignore --requirement requirements_torch.txt

RUN rm requirements_other.txt requirements_torch.txt
