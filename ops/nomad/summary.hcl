/*
 * Summarize completed T5 value runs without Python.
 *
 * This is read-only over /data/jimbo/t5_5k/raw and writes a small text summary.
 */
job "t5-value-summary" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 40

  group "summary" {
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

    task "summary" {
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
        memory = 128
      }

      template {
        destination = "local/summary.sh"
        perms       = "755"
        data        = <<EOF
#!/bin/sh
set -eu
RAW=/data/jimbo/t5_5k/raw
SUMMARY=/data/jimbo/t5_5k/summary.txt
mkdir -p "$(dirname "$SUMMARY")"

total=0
done=0
wins=0
losses=0
errors=0
for f in "$RAW"/run_*.jsonl; do
  [ -f "$f" ] || continue
  total=$((total + 1))
  last=$(tail -n 1 "$f")
  case "$last" in
    *'"done":true'*)
      done=$((done + 1))
      case "$last" in
        *'"won_game":true'*) wins=$((wins + 1)) ;;
        *'"won_game":false'*) losses=$((losses + 1)) ;;
      esac
      ;;
    *) errors=$((errors + 1)) ;;
  esac
done

{
  echo "raw=$RAW"
  echo "files=$total"
  echo "done=$done"
  echo "wins=$wins"
  echo "losses=$losses"
  echo "errors=$errors"
} | tee "$SUMMARY"
EOF
      }

      config {
        command = "/usr/bin/env"
        args = [
          "/nix/store/1cyiaq51190ixf0i9zs3rk4wqrfcxsvl-bash-5.3p20/bin/bash",
          "local/summary.sh",
        ]
      }

      restart {
        attempts = 0
        mode     = "fail"
      }
    }
  }
}
