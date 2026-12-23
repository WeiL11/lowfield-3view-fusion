#!/bin/sh
# ./run.sh DATA_FOLDER [method ...]      results go to results/<name of DATA_FOLDER>/
cd "$(dirname "$0")" 2>/dev/null; here=$(pwd); cd "$OLDPWD"
if [ -z "$1" ] || [ ! -d "$1" ]; then
  echo "Usage: ./run.sh DATA_FOLDER [method ...]     e.g. ./run.sh ~/scans/phantom"; exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Open Docker Desktop, wait until it says 'running', then try again."; exit 1
fi
data=$(cd "$1" && pwd); shift
out="$here/results/$(basename "$data")"; mkdir -p "$out"
image=fuse3v:1.0        # raise this number when the code changes, so everyone rebuilds
if ! docker image inspect $image >/dev/null 2>&1; then
  echo "First time: building the program (a few minutes, needs internet)"
  docker build -t $image "$here" || exit 1
fi
user=""; [ "$(uname)" = Linux ] && user="--user $(id -u):$(id -g)"
docker run --rm $user -v "$data:/data:ro" -v "$out:/out" $image "$@" && echo "Results: $out"
