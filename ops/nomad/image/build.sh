#!/bin/sh
# Build the T5.3 OCI image, load it into local Docker, and push it to the
# Nomad LAN registry.
#
# Usage: ./build.sh <bundle-dir> [registry]
# Example:
#   ./build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000
set -eu

image_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bundle=${1:?usage: build.sh <bundle-dir> [registry]}
registry=${2:-10.1.10.111:5000}
push_registry=${PUSH_REGISTRY:-$registry}

out=$(nix-build "$image_dir" -A image --argstr bundle "$bundle" --no-out-link)
echo "image_archive=$out"

docker load -i "$out"
docker tag jimbo-bench:t5.3 "$push_registry/jimbo-bench:t5.3"
docker push "$push_registry/jimbo-bench:t5.3"
echo "pushed $push_registry/jimbo-bench:t5.3"
echo "nomad image: $registry/jimbo-bench:t5.3"
