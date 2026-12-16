ARG BASE_IMAGE=pennlinc/bdt-base:20261216.1

FROM ghcr.io/prefix-dev/pixi:0.58.0 AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    build-essential \
                    curl \
                    git && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
RUN pixi config set --global run-post-link-scripts insecure

RUN mkdir /app
COPY pixi.lock pyproject.toml /app
WORKDIR /app
# First install runs before COPY . so .git is missing.
# Use --skip bdt so pixi skips building the local package.
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e bdt -e test --frozen --skip bdt
RUN pixi shell-hook -e bdt --as-is | grep -v PATH > /shell-hook.sh
RUN pixi shell-hook -e test --as-is | grep -v PATH > /test-shell-hook.sh

COPY . /app
# Install test and production environments separately so production does not
# inherit editable-install behavior needed for test workflows.
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e test --frozen
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e bdt --frozen
# Ensure bdt is installed non-editably in the bdt env so the copied env is
# self-contained in the runtime image (lockfile may resolve to editable variant).
# Pixi envs do not include pip; use uv to install into the env's Python.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    /root/.local/bin/uv pip install --python /app/.pixi/envs/bdt/bin/python --no-deps --force-reinstall .

FROM ghcr.io/astral-sh/uv:python3.12-alpine AS templates
ENV TEMPLATEFLOW_HOME="/templateflow"
RUN uv pip install --system templateflow
COPY scripts/fetch_templates.py fetch_templates.py
RUN python fetch_templates.py

FROM ${BASE_IMAGE} AS base

RUN useradd -m -s /bin/bash -G users bdt
WORKDIR /home/bdt
ENV HOME="/home/bdt"

COPY --link --from=templates /templateflow /home/bdt/.cache/templateflow

RUN chmod -R go=u $HOME

ENV MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /tmp

FROM base AS test

COPY --link --from=build /app/.pixi/envs/test /app/.pixi/envs/test
# The test environment holds an editable install, which points at /app/src.
# CI overrides it with PYTHONPATH to test the mounted checkout instead.
COPY --link --from=build /app/src /app/src
COPY --link --from=build /test-shell-hook.sh /shell-hook.sh
RUN cat /shell-hook.sh >> $HOME/.bashrc
ENV PATH="/app/.pixi/envs/test/bin:$PATH"
# Guard against host .pixi leakage into the build context: conda-installed
# tools must come from this env, not from a host checkout path.
RUN /app/.pixi/envs/test/bin/wb_command -version > /dev/null
ARG VCS_REF
LABEL org.opencontainers.image.revision=$VCS_REF

FROM base AS bdt

COPY --link --from=build /app/.pixi/envs/bdt /app/.pixi/envs/bdt
COPY --link --from=build /shell-hook.sh /shell-hook.sh
RUN cat /shell-hook.sh >> $HOME/.bashrc
ENV PATH="/app/.pixi/envs/bdt/bin:$PATH"

ENV IS_DOCKER_8395080871=1
# Verify the runtime image can import bdt without source tree mounts,
# and that every external tool the engine calls is on PATH.
RUN /app/.pixi/envs/bdt/bin/python -c "import bdt"
COPY scripts/container_smoke_test.sh /tmp/container_smoke_test.sh
RUN bash /tmp/container_smoke_test.sh && rm /tmp/container_smoke_test.sh

ENTRYPOINT ["/app/.pixi/envs/bdt/bin/bdt"]

ARG BUILD_DATE
ARG VCS_REF
ARG VERSION
ENV BDT_DOCKER_TAG=$VERSION
LABEL org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="bdt" \
      org.label-schema.description="BDT: BIDS Derivatives Transformer" \
      org.label-schema.url="https://bids-derivative-transformer.readthedocs.io/" \
      org.label-schema.vcs-ref=$VCS_REF \
      org.label-schema.vcs-url="https://github.com/PennLINC/bdt" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"
