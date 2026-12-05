/*
 * One-seed container smoke test for the T5.3 OCI image.
 *
 * Constrained to the Dell. This validates the registry, Docker driver,
 * host-volume mount, container user, and bench bundle without starting any
 * large data job.
 */
job "jimbo-container-smoke" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 80

  group "smoke" {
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

    task "seed1000" {
      driver = "docker"

      volume_mount {
        volume      = "data"
        destination = "/data"
      }

      resources {
        cores  = 1
        memory = 1024
      }

      config {
        image     = "10.1.10.111:5000/jimbo-bench:t5.3"
        force_pull = true
        command   = "/opt/jimbo/run-bench.sh"
        args = [
          "--mode", "run",
          "--run-seed", "1000",
          "--ante-cap", "8",
          "--config", "/opt/jimbo/config/bench.yaml",
          "--log-transitions", "/data/jimbo/container-smoke-seed1000.jsonl",
        ]
      }

      restart {
        attempts = 0
        mode     = "fail"
      }

      logs {
        max_files     = 3
        max_file_size = 10
      }
    }
  }
}
