#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
cc -std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC native/bridge.c -o build/librcv.so
