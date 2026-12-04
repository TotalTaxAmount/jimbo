/*
 * Install the portable T5.3 bench bundle without relying on tar/gzip.
 *
 * Each file is fetched individually from the Nomad server's temporary HTTP
 * server and copied into /data/jimbo/bundle.
 */
job "jimbo-install-bundle" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 90

  group "install" {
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

    task "install" {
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
        memory = 256
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/bin/bench"
        destination = "local/bench"
        options {
          checksum = "sha256:43c21008acb77580cb9772aceeeb44db9eac879fde2709811c28c4e1c08a80ab"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/lib/ld-linux-x86-64.so.2"
        destination = "local/ld-linux-x86-64.so.2"
        options {
          checksum = "sha256:2a38e07f7b5cdf8cf47bc1e1d4a92557a1c839f3af6ff663b1d3a4dcd4e9ac15"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/lib/libc.so.6"
        destination = "local/libc.so.6"
        options {
          checksum = "sha256:6ea4647d784b827b8a6b208210ae02cef3ce9143975844804caa6b5c40acf8c3"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/lib/libm.so.6"
        destination = "local/libm.so.6"
        options {
          checksum = "sha256:cd4ba034b73283f66ca32fb537a1e0d1b575c2d5c3e52a626e4350055a8986f4"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/lib/libgcc_s.so.1"
        destination = "local/libgcc_s.so.1"
        options {
          checksum = "sha256:e80a9d87e1a0b8249700f459767b257b01969c79bee3c8fb15e35e1e9c4da055"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/config/bench.yaml"
        destination = "local/bench.yaml"
        options {
          checksum = "sha256:2c24b8c50b3491c7eac9207e6dd1e04a722e4bffa8cd835bb7a18c7872d0b2d4"
        }
      }

      artifact {
        source      = "http://10.1.10.219:8080/files/run_bench.sh"
        destination = "local/run_bench.sh"
        options {
          checksum = "sha256:22215e7de284a3c4beff13b19df47f93b9fd7f3a780896585eb1a64093722d93"
        }
      }

      config {
        command = "/usr/bin/env"
        args = [
          "/nix/store/1cyiaq51190ixf0i9zs3rk4wqrfcxsvl-bash-5.3p20/bin/bash",
          "-c",
          <<EOF
set -eu
mkdir -p /data/jimbo/bundle/bin /data/jimbo/bundle/lib /data/jimbo/bundle/config
cp local/bench/bench /data/jimbo/bundle/bin/bench
cp local/ld-linux-x86-64.so.2/ld-linux-x86-64.so.2 \
   local/libc.so.6/libc.so.6 \
   local/libm.so.6/libm.so.6 \
   local/libgcc_s.so.1/libgcc_s.so.1 \
   /data/jimbo/bundle/lib/
cp local/bench.yaml/bench.yaml /data/jimbo/bundle/config/bench.yaml
cp local/run_bench.sh/run_bench.sh /data/jimbo/bundle/run_bench.sh
chmod +x /data/jimbo/bundle/run_bench.sh /data/jimbo/bundle/bin/bench /data/jimbo/bundle/lib/ld-linux-x86-64.so.2
/data/jimbo/bundle/run_bench.sh --help >/data/jimbo/bundle/help.txt
head -5 /data/jimbo/bundle/help.txt
echo "--- bundle ---"
ls -lh /data/jimbo/bundle /data/jimbo/bundle/bin /data/jimbo/bundle/lib /data/jimbo/bundle/config
echo "install ok"
EOF
        ]
      }

      restart {
        attempts = 0
        mode     = "fail"
      }
    }
  }
}
