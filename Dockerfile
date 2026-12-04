# VoiceGuard: reproducible build.
# Every Python dependency, transitive ones included, is pinned by version AND sha256 hash
# (pip --require-hashes refuses anything else). The interpreter is pinned to the 3.13 line;
# for bit-for-bit base pinning set the digest:  docker build --build-arg BASE=python:3.13-slim@sha256:<digest> .
ARG BASE=python:3.13-slim
FROM ${BASE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp

WORKDIR /app

# 1) dependencies first (cached layer); --require-hashes refuses anything not in the lock
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

# 2) source, config, tests, sample data
COPY pyproject.toml README.md SUBMISSION.md ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY data ./data

# 3) train the L1 intent model at build time (deterministic seeds), so `docker run` only evaluates
RUN python -m voiceguard train

RUN useradd --create-home --uid 10001 vg && mkdir -p /app/out && chown -R vg /app
USER vg

ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["run", "--out", "/app/out"]
