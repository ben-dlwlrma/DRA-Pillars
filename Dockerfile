# The recorded historical base image ID was da6837f...; see README.
ARG BASE_IMAGE=paddlepaddle/paddle@sha256:da6837f897e91bfa4d11c021787266b3b4b5ed26bf403b79c1204cc418adf08d
FROM ${BASE_IMAGE}
WORKDIR /recovery
COPY requirements-release.txt /tmp/requirements-release.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-release.txt
COPY src /recovery/src
ENV PYTHONPATH=/recovery/src
WORKDIR /recovery/src
# The custom voxelization and NMS CUDA extensions compile on first use.
RUN python -c "import paddle; assert paddle.__version__ == '2.6.1'; assert paddle.is_compiled_with_cuda()" && nvcc --version
