FROM continuumio/miniconda3

WORKDIR /workspace

COPY environment.yml .

RUN conda config --add channels conda-forge && \
    conda config --set show_channel_urls yes

RUN conda env create -f environment.yml

SHELL ["conda", "run", "-n", "mmfs", "/bin/bash", "-c"]

RUN pip install --no-cache-dir \
    openmim && \
    mim install mmengine

ENV PATH /opt/conda/envs/mmfs/bin:$PATH

CMD ["bash"]