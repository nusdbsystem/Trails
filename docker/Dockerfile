# syntax=docker/dockerfile:1
# The image trails:release: PostgreSQL 14.9 with the TRAILS extension, Python 3.8 with the packages, the benchmark
# data, and Frappe and Diabetes as files and as tables. The code of the repository is not in the image: a
# container gets it with git clone, so the image changes only with the extension, the packages or the data.
#
# Build it in the repository folder, with exp_data/ (the unpacked trails_exp_data.tar.gz) next to the repository:
#
#     docker build -t trails:release -f docker/Dockerfile --build-context exp_data=../exp_data .
#
# README.md of this folder says what each step installs and how the container is used.

# ---- Ubuntu 20.04 with Python 3.8 and the tools that compile PostgreSQL and the extension ----
FROM ubuntu:20.04 AS base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git sudo vim-tiny procps bzip2 \
      build-essential pkg-config libssl-dev clang libclang-dev bison flex libreadline-dev zlib1g-dev \
      python3 python3-dev python3-pip python3-venv && \
    rm -rf /var/lib/apt/lists/*
# the user of the container; give it your own ids (--build-arg UID=$(id -u) --build-arg GID=$(id -g)) if folders
# of your machine are to be mounted into the container and written there
ARG UID=1000
ARG GID=1000
RUN groupadd -o -g $GID postgres && useradd -o -m -u $UID -g postgres -s /bin/bash postgres && \
    mkdir -p /project/Trails /project/work /project/exp_data/benchmark /project/exp_data/data && \
    chown -R postgres:postgres /project
USER postgres

# ---- PostgreSQL 14.9, compiled from its source into /home/postgres/pg14.9 ----
FROM base AS postgres
RUN curl -sSfL https://ftp.postgresql.org/pub/source/v14.9/postgresql-14.9.tar.bz2 | tar -xj -C /tmp && \
    cd /tmp/postgresql-14.9 && ./configure --prefix=/home/postgres/pg14.9 > /dev/null && \
    make -s -j8 > /dev/null && make -s install > /dev/null && \
    rm -rf /tmp/postgresql-14.9

# ---- the extension: Rust 1.74.0 and pgrx 0.9.7 compile pg_extension/ and install it into pg14.9 ----
# Rust stays in this stage; the image below takes only pg14.9 from it.
FROM postgres AS extension
ENV PATH=/home/postgres/.cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.74.0 && \
    rustup component add rustfmt --toolchain 1.74.0 && \
    cargo install cargo-pgrx --version 0.9.7 --locked && \
    cargo pgrx init --pg14 /home/postgres/pg14.9/bin/pg_config
COPY pg_extension /src/pg_extension
RUN cp -r /src/pg_extension /tmp/pg_extension && cd /tmp/pg_extension && \
    cargo pgrx install --release --pg-config /home/postgres/pg14.9/bin/pg_config && \
    rm -rf /tmp/pg_extension

# ---- the image ----
FROM base
# python, pip, psql and the other programs; psql connects to the database of TRAILS without options
ENV PATH=/home/postgres/venv/bin:/home/postgres/pg14.9/bin:$PATH \
    PGHOST=localhost PGPORT=28814 PGUSER=postgres PGDATABASE=pg_extension

# Python packages: the CPU build of the torch version of requirements.txt; "sklearn" is a dead alias of scikit-learn
COPY model_selection/requirements.txt /tmp/requirements.txt
RUN /usr/bin/python3 -m venv /home/postgres/venv && \
    pip install -q --upgrade "pip<25" "setuptools<70" wheel && \
    pip install -q torch==1.8.1+cpu torchvision==0.9.1+cpu -f https://download.pytorch.org/whl/torch_stable.html && \
    grep -vE "^(torch|torchvision|torchaudio|sklearn|thop)\b" /tmp/requirements.txt > /tmp/packages.txt && \
    pip install -q -r /tmp/packages.txt && \
    pip install -q --no-deps thop && \
    rm -rf /home/postgres/.cache

# the benchmark data, and the files of Frappe and Diabetes
COPY --from=exp_data --chown=postgres:postgres benchmark/scores /project/exp_data/benchmark/scores
COPY --from=exp_data --chown=postgres:postgres benchmark/trained /project/exp_data/benchmark/trained
COPY --from=exp_data --chown=postgres:postgres benchmark/architectures /project/exp_data/benchmark/architectures
COPY --from=exp_data --chown=postgres:postgres \
     data/frappe/train.libsvm data/frappe/valid.libsvm data/frappe/test.libsvm \
     /project/exp_data/data/frappe/
COPY --from=exp_data --chown=postgres:postgres \
     data/uci_diabetes/train.libsvm data/uci_diabetes/valid.libsvm data/uci_diabetes/test.libsvm \
     /project/exp_data/data/uci_diabetes/

# PostgreSQL with the extension, then the database with Frappe and Diabetes as tables
COPY --from=extension --chown=postgres:postgres /home/postgres/pg14.9 /home/postgres/pg14.9
COPY docker/db.sh /tmp/db.sh
RUN bash /tmp/db.sh start && bash /tmp/db.sh load frappe && bash /tmp/db.sh load uci_diabetes && bash /tmp/db.sh stop

WORKDIR /project/Trails
# a container waits for commands; when the repository is in it, it starts PostgreSQL first
CMD ["bash", "-c", "[ -f docker/db.sh ] && bash docker/db.sh start; exec tail -f /dev/null"]
