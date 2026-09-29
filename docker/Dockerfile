# GPU runtime for autopose. Official PyTorch image pinned by digest (PyTorch 2.14, CUDA 13.0,
# Python 3.12, Triton 3.8, gcc for Triton's launcher). numba comes from PyPI so the CPU
# reference modules import unchanged. Source and data are bind-mounted, never copied in.
FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime@sha256:9c99fafa01edfaa3d16da8c209b38b5970bb6fd6e72725ef60efc901489f70c6
# The image installs PyTorch into the system interpreter (PEP 668 marked); the container owns it.
RUN pip install --no-cache-dir --break-system-packages numba==0.67.0
ENV PYTHONPATH=/work \
    PYTHONDONTWRITEBYTECODE=1 \
    AUTOPOSE_OFFSET_MAKER=/offset_maker \
    AUTOPOSE_CATALOG=/catalog/catalog.json \
    TRITON_CACHE_DIR=/work/data/cache/triton \
    NUMBA_CACHE_DIR=/work/data/cache/numba
WORKDIR /work
