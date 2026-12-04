/*
 * Read-only environment check for the T5.3 generation worker.
 *
 * Submit with ops/nomad/submit.py. The job prints a report and runs one exact
 * seed (1000) to verify the binary/config match the local reference.
 */
job "jimbo-preflight" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 80

  group "preflight" {
    count = 1

    constraint {
      attribute = "${node.class}"
      operator  = "="
      value     = "compute"
    }

    volume "data" {
      type      = "host"
      source    = "compute-data"
      read_only = false
    }

    volume "nix" {
      type      = "host"
      source    = "nix-store"
      read_only = true
    }

    task "check" {
      driver = "exec"
      user   = "compute"

      volume_mount {
        volume      = "data"
        destination = "/data"
      }

      volume_mount {
        volume      = "nix"
        destination = "/nix/store"
        read_only   = true
      }

      resources {
        cores  = 1
        memory = 512
      }

      restart {
        attempts = 0
        mode     = "fail"
      }

      config {
        command = "/usr/bin/env"
        args = [
          "/nix/store/1cyiaq51190ixf0i9zs3rk4wqrfcxsvl-bash-5.3p20/bin/bash",
          "local/preflight.sh",
        ]
      }

      template {
        destination = "local/preflight.sh"
        perms       = "755"
        data        = <<EOF
#!/bin/sh
set -u

mkdir -p /data/jimbo/preflight 2>/dev/null || true

echo "=== identity ==="
date -u
id
hostname
uname -a
echo "nproc=$(nproc 2>/dev/null || echo unknown)"
free -m 2>/dev/null || true
df -h /data 2>/dev/null || true

echo "=== /data ==="
ls -la /data 2>&1 | head -50
ls -la /data/jimbo 2>&1 | head -100
ls -la /data/jimbo/bin 2>&1 | head -50

echo "=== binary candidates ==="
for p in /data/jimbo/bundle/run_bench.sh /data/jimbo/bin/bench /data/jimbo/bench /data/jimbo/bench_t5_fast /data/bench_t5_fast /data/bin/bench; do
  if [ -x "$p" ]; then
    echo "FOUND $p"
    sha256sum "$p" 2>/dev/null || true
  fi
done
find /nix/store -maxdepth 2 -type f -name bench 2>/dev/null | head -20
command -v bench 2>/dev/null || true

echo "=== tools ==="
for t in python3 jq zstd rsync timeout sha256sum; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "tool $t=$(command -v "$t")"
  else
    echo "missing $t"
  fi
done

echo "=== config candidates ==="
for p in /data/jimbo/bundle/config/bench.yaml /data/jimbo/bench.yaml /data/jimbo/config/bench.yaml /data/bench.yaml; do
  if [ -f "$p" ]; then
    echo "CONFIG $p"
    sha256sum "$p" 2>/dev/null || true
  fi
done

BENCH=""
for p in /data/jimbo/bundle/run_bench.sh /data/jimbo/bin/bench /data/jimbo/bench /data/jimbo/bench_t5_fast /data/bench_t5_fast /data/bin/bench; do
  if [ -x "$p" ]; then BENCH="$p"; break; fi
done
if [ -z "$BENCH" ]; then
  BENCH=$(find /nix/store -maxdepth 2 -type f -name bench 2>/dev/null | head -1)
fi

if [ -n "$BENCH" ]; then
  echo "=== bench help ==="
  echo "using $BENCH"
  "$BENCH" --help 2>&1 | head -20 || true

  CONFIG=""
  for p in /data/jimbo/bundle/config/bench.yaml /data/jimbo/bench.yaml /data/jimbo/config/bench.yaml /data/bench.yaml; do
    if [ -f "$p" ]; then CONFIG="$p"; break; fi
  done

  if [ -n "$CONFIG" ]; then
    echo "=== exact seed 1000 ==="
    echo "config=$CONFIG"
    mkdir -p /data/jimbo/preflight
    timeout 1800 "$BENCH" --mode run --run-seed 1000 --ante-cap 8 \
      --config "$CONFIG" \
      --log-transitions /data/jimbo/preflight/run_1000.jsonl 2>&1 | tail -30 || true
    wc -l /data/jimbo/preflight/run_1000.jsonl 2>/dev/null || true
    tail -1 /data/jimbo/preflight/run_1000.jsonl 2>/dev/null || true
  else
    echo "NO CONFIG FOUND"
  fi
else
  echo "NO BENCH BINARY FOUND"
fi

echo "=== preflight done ==="
EOF
      }
    }
  }
}
