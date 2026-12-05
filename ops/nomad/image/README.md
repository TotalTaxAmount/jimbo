# T5.3 OCI image

Builds a small runtime image containing the frozen T5.3 bench binary, its
loader/libs, `bench.yaml`, and a shell/coreutils environment. The Nomad Docker
driver mounts the node's `compute-data` volume at `/data`, so the job interface
is unchanged.

## Build and local check

The bundle can be the local `/data/jimbo/bundle` on a node or a copy of it:

```sh
chmod +x ops/nomad/image/build.sh

# Build only / load locally; the push will fail until the Dell registry is up.
ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000
```

The default image tag is `t5.3`. Pass a new tag as the third argument when the
bench binary changes:

```sh
ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000 t5.3-microfix-20261205
```

Test it locally:

```sh
mkdir -p /tmp/jimbo-container-test
chmod 777 /tmp/jimbo-container-test

docker run --rm \
  -v /tmp/jimbo-container-test:/data \
  jimbo-bench:t5.3 \
  /opt/jimbo/run-bench.sh --help

docker run --rm \
  -v /tmp/jimbo-container-test:/data \
  jimbo-bench:t5.3 \
  /opt/jimbo/run-bench.sh \
  --mode run --run-seed 1000 --ante-cap 8 \
  --config /opt/jimbo/config/bench.yaml \
  --log-transitions /data/seed_1000.jsonl

wc -l /tmp/jimbo-container-test/seed_1000.jsonl
```

Expected: 149 records, loss, final ante 4.

## Cluster use

After the Dell and desktop NixOS rebuilds:

```sh
# on the Dell
curl http://10.1.10.111:5000/v2/

# on the laptop (Docker daemon must trust 10.1.10.111:5000 as insecure)
ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000

# If the laptop Docker daemon does not trust the insecure registry, tunnel
# localhost:5000 to the Dell registry and push through the tunnel:
ssh -N -L 5000:10.1.10.111:5000 compute@10.1.10.111 &
PUSH_REGISTRY=localhost:5000 \
  ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000
```

Nomad job image:

```text
10.1.10.111:5000/jimbo-bench:t5.3
```

The image runs as UID/GID `2000:2000`, matching the `compute` user on both
workers. Host-volume files written by containers are owned by `compute`.

The image contains no hardcoded `/nix/store/...bash` path in job specs. The
runtime shell and coreutils are inside the image; the bench binary uses the
bundled loader/libs in `/opt/jimbo/lib`.
