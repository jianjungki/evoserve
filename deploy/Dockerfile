# Base is the vLLM build this cluster can actually run: vLLM 0.35.0rc1 with a
# torch 2.14/cu132 wheel, matching the node's CUDA 13.2 driver. It also carries
# the qwen3_5 (hybrid linear/full attention) model registration, which the
# stock v0.31 image does not ship.
FROM jianjungki/vllm:dsv41-flash-1017-b1517064a

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    VLLM_TARGET_DEVICE=cuda \
    PATH=/opt/vllm/bin:$PATH \
    PYTHONPATH=/opt/evoserve/src

# vLLM's fp8-KV attention path JIT-builds a kernel and shells out to `ninja`.
# `ninja` ships in /opt/vllm/bin but the harness sets a bare PATH, so engine
# init used to die with FileNotFoundError: 'ninja'. EXPOSE it on PATH for both
# the API process and the worker subprocesses it spawns.
RUN ln -sf /opt/vllm/bin/ninja /usr/local/bin/ninja \
    && command -v ninja && ninja --version

# scipy is the only runtime dependency EvoServe needs that the vLLM image
# lacks: it backs the Cholesky/Tobit models. The controller reads vLLM's own
# benchmark output, so it never imports vllm or torch itself.
# The venv ships without pip; the system pip can target it with --python.
RUN pip --python /opt/vllm/bin/python install --no-cache-dir \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        "scipy>=1.14" \
    && /opt/vllm/bin/python -c "import scipy, numpy; print('scipy', scipy.__version__, 'numpy', numpy.__version__)"

COPY src/ /opt/evoserve/src/
COPY pyproject.toml /opt/evoserve/pyproject.toml
COPY deploy/ /opt/evoserve/deploy/

RUN /opt/vllm/bin/python -c "import evoserve, evoserve.serving.evolution; print('evoserve', evoserve.__version__)"

# FlashInfer JIT-compiles its sampling kernels on first use and links them with
# `-L<cu13>/lib64 -lcudart`. The runtime wheel only ships `lib/libcudart.so.13`
# and no `lib64`, so both the directory and the unversioned soname are missing.
# Without this, `vllm serve` dies during engine init with
# `/usr/bin/ld: cannot find -lcudart`.
RUN cu=/opt/vllm/lib/python3.12/site-packages/nvidia/cu13 \
    && ln -sfn "$cu/lib" "$cu/lib64" \
    && ln -sf "$cu/lib/libcudart.so.13" "$cu/lib/libcudart.so" \
    && ls -ld "$cu/lib64" && ls -l "$cu/lib64/libcudart.so"*

WORKDIR /work
ENTRYPOINT ["/opt/vllm/bin/python", "-m", "evoserve.cli"]
CMD ["--help"]
