/*
 * Recover the 12 seeds that were in-flight when t5-value-main was stopped.
 */
job "t5-value-recovery" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 70

  group "value" {
    count = 12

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
        OUT_DIR = "/data/jimbo/t5_5k/raw"
        BENCH   = "/data/jimbo/bundle/run_bench.sh"
        CONFIG  = "/data/jimbo/bundle/config/bench.yaml"
      }

      template {
        destination = "local/run_value.sh"
        perms       = "755"
        data        = <<EOF
#!/data/jimbo/bundle/env/bin/bash
set -euo pipefail
export PATH="/data/jimbo/bundle/env/bin:$PATH"
seed=$(tail -n +$((NOMAD_ALLOC_INDEX + 1)) local/seeds.txt | head -n 1)
if [ -z "$seed" ]; then
  echo "missing seed for allocation index $NOMAD_ALLOC_INDEX" >&2
  exit 1
fi
out="$OUT_DIR/run_$seed.jsonl"
mkdir -p "$OUT_DIR"
if [ -s "$out" ] && tail -n 1 "$out" | grep -q '"done"[[:space:]]*:[[:space:]]*true'; then
  echo "skip seed=$seed"
  exit 0
fi
tmp="$out.tmp.$NOMAD_ALLOC_ID"
trap 'rm -f "$tmp"' EXIT
echo "run seed=$seed"
timeout 3600 "$BENCH" --mode run --run-seed "$seed" --ante-cap 8   --config "$CONFIG" --log-transitions "$tmp"
tail -n 1 "$tmp" | grep -q '"done"[[:space:]]*:[[:space:]]*true'
mv "$tmp" "$out"
echo "done seed=$seed records=$(wc -l < "$out")"
EOF
      }

      template {
        destination = "local/seeds.txt"
        perms       = "644"
        data        = <<EOF
11715
12167
12233
12258
12266
12269
12275
12277
12279
12280
12281
12282
EOF
      }

      config {
        command = "/usr/bin/env"
        args    = ["/data/jimbo/bundle/env/bin/bash", "local/run_value.sh"]
      }

      restart {
        attempts = 1
        delay    = "10s"
        mode     = "fail"
      }
    }
  }
}
