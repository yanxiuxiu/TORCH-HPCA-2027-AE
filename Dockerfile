FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MKL_NUM_THREADS=4 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsuperlu-dev \
    libblas-dev \
    ghostscript \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r /workspace/requirements.txt mkl

ENV PATH="/opt/venv/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/venv/lib:${LD_LIBRARY_PATH}"

COPY . /workspace

# Pre-build the shared HotSpot binaries (hotspot + export)
RUN make -C thermal_tools/simulation/solver -j4 SUPERLU=1 export

CMD ["make", "quick"]
