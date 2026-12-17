# BrainChip MetaTF environment (Linux aarch64) for SNN-on-MNIST demo.
# MetaTF 2.19.3 supports Python 3.10-3.12 and Linux (manylinux 2.28).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libc6-dev \
        # required by akida_models' OpenCV dependency
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# metatf pulls the validated set: akida, quantizeml, cnn2snn, akida-models, TensorFlow 2.19
RUN pip install --no-cache-dir "metatf==2.19.3"

# The project package lives at the repo root; make it importable from the scripts.
ENV PYTHONPATH=/workspace

CMD ["bash"]
