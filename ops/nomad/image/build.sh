#!/bin/sh
# Build the T5.3 OCI image, load it into local Docker, and push it to the
# Nomad LAN registry.
#
# Usage: ./build.sh <bundle-dir> [registry] [tag]
# Example:
#   ./build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000 t5.3
set -eu

image_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bundle=${1:?usage: build.sh <bundle-dir> [registry] [tag]}
registry=${2:-10.1.10.111:5000}
tag=${3:-t5.3}
push_registry=${PUSH_REGISTRY:-$registry}

out=$(nix-build "$image_dir" -A image --argstr bundle "$bundle" --argstr tag "$tag" --no-out-link)
echo "image_archive=$out"

docker load -i "$out"
docker tag "jimbo-bench:$tag" "$push_registry/jimbo-bench:$tag"
docker push "$push_registry/jimbo-bench:$tag"
echo "pushed $push_registry/jimbo-bench:$tag"
echo "nomad image: $registry/jimbo-bench:$tag"
