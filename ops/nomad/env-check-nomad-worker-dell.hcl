job "jimbo-env-check-nomad-worker-dell" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 80

  group "check" {
    count = 1

    constraint {
      attribute = "${node.unique.name}"
      operator  = "="
      value     = "nomad-worker-dell"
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
          "/data/jimbo/bundle/env/bin/bash",
          "-c",
          <<EOF
set -eu
export PATH="/data/jimbo/bundle/env/bin:$PATH"
echo "node=nomad-worker-dell"
test -x /data/jimbo/bundle/env/bin/bash
echo "env-bash=ok"
command -v grep
command -v timeout
test -x /data/jimbo/bundle/run_bench.sh
/data/jimbo/bundle/run_bench.sh --help >/dev/null
echo "bench-help=ok"
mkdir -p /data/jimbo/preflight
rm -f /data/jimbo/preflight/env_check.jsonl
timeout 300 /data/jimbo/bundle/run_bench.sh --mode run --run-seed 1000 --ante-cap 8   --config /data/jimbo/bundle/config/bench.yaml   --log-transitions /data/jimbo/preflight/env_check.jsonl
tail -n 1 /data/jimbo/preflight/env_check.jsonl | grep -q '"done"[[:space:]]*:[[:space:]]*true'
echo "seed=ok records=$(wc -l < /data/jimbo/preflight/env_check.jsonl)"
EOF
        ]
      }
    }
  }
}
