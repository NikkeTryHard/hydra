#!/bin/sh
# Ccache launcher shared by C++ and CUDA compiles. The base directory makes
# out-of-tree build paths hash identically; nohashdir extends hits across build
# directories. Callers can still override any CCACHE_* variable.
set -eu

if [ -z "${CCACHE_BASEDIR:-}" ]; then
    CCACHE_BASEDIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
    export CCACHE_BASEDIR
fi
: "${CCACHE_NOHASHDIR:=1}"
: "${CCACHE_COMPRESS:=1}"
: "${CCACHE_ABSSTDERR:=1}"
: "${CCACHE_MAXSIZE:=30G}"
export CCACHE_NOHASHDIR CCACHE_COMPRESS CCACHE_ABSSTDERR CCACHE_MAXSIZE

exec ccache "$@"
