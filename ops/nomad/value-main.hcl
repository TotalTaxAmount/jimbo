/*
 * 4,900-seed T5.3 value-generation main job.
 *
 * Seeds 10100-14999, one allocation per seed. Uses the frozen T5.3 bench
 * bundle with the full Micro profile used by the existing 1k corpus.
 */
job "t5-value-main" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 60

  group "value" {
    count = 4900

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

    reschedule {
      attempts       = 3
      delay          = "1m"
      delay_function = "constant"
      unlimited      = false
    }

    task "run" {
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
        memory = 1024
      }

      env {
        SEED_BASE = "10100"
        OUT_DIR   = "/data/jimbo/t5_5k/raw"
        BENCH     = "/data/jimbo/bundle/run_bench.sh"
        CONFIG    = "/data/jimbo/bundle/config/bench.yaml"
      }

      meta {
        dataset   = "t5_5k"
        phase     = "value-main"
        seed_base = "10100"
        seed_count = "4900"
        profile   = "t5.3-full-micro"
      }

      template {
        destination = "local/run_value.sh"
        perms       = "755"
        data        = <<EOF
#!/bin/sh
set -eu

seed=$((SEED_BASE + NOMAD_ALLOC_INDEX))
out="$OUT_DIR/run_${seed}.jsonl"
mkdir -p "$OUT_DIR"

if [ -s "$out" ]; then
  if tail -n 1 "$out" | grep -q '"done"[[:space:]]*:[[:space:]]*true'; then
    echo "skip seed=$seed (already complete)"
    exit 0
  fi
fi

tmp="$out.tmp.$$"
trap 'rm -f "$tmp"' EXIT
echo "run seed=$seed out=$out"
timeout 3600 "$BENCH" --mode run --run-seed "$seed" --ante-cap 8 \
  --config "$CONFIG" --log-transitions "$tmp"

if ! tail -n 1 "$tmp" | grep -q '"done"[[:space:]]*:[[:space:]]*true'; then
  echo "missing terminal record for seed=$seed" >&2
  exit 1
fi
mv "$tmp" "$out"
echo "done seed=$seed records=$(wc -l < "$out")"
EOF
      }

      config {
        command = "/usr/bin/env"
        args = [
          "/nix/store/1cyiaq51190ixf0i9zs3rk4wqrfcxsvl-bash-5.3p20/bin/bash",
          "local/run_value.sh",
        ]
      }

      restart {
        attempts = 1
        delay    = "10s"
        mode     = "fail"
      }

      logs {
        max_files     = 3
        max_file_size = 10
      }
    }
  }
}
