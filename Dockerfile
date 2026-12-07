FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MKL_NUM_THREADS=4 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libsuperlu-dev \
    libblas-dev \
    ghostscript \
    fonts-crosextra-carlito \
    python3 \
    python3-dev \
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

RUN bash scripts/build_solver.sh \
    && test -x third_party/hotspot/hotspot \
    && test -x third_party/hotspot/export \
    && python3 -c "import sys, yaml; sys.path.insert(0, 'src/thermal'); import pardiso; pardiso.load_mkl()"

CMD ["bash", "scripts/run_quick.sh"]
