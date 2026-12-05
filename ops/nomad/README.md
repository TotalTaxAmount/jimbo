# Nomad T5.3 data jobs

Cluster: Nomad 2.1.1, server `10.1.10.219`, worker `nomad-worker-dell`
(`10.1.10.111`), datacenter `homelab`, node class `compute`.

The worker has:

- `/data` mounted at `/data` (`compute-data` host volume)
- `/nix/store` mounted read-only
- the portable T5.3 bench bundle at `/data/jimbo/bundle`
- no Python/tar/gzip/rsync in the job environment; the jobs use coreutils only

The installed bundle is:

```text
/data/jimbo/bundle/bin/bench
/data/jimbo/bundle/lib/{ld-linux,libc,libm,libgcc_s}
/data/jimbo/bundle/config/bench.yaml
/data/jimbo/bundle/run_bench.sh
```

`run_bench.sh` invokes the frozen T5.3 binary through the bundled loader. The
1k and 5k corpora were generated with `datasets/m3/bench.yaml`, i.e. the fast
profile (`worlds=8`, `recursive_depth=1`, `risk_epsilon=0.125`, unlimited
budgets, fast scoring). This is **not** the full `jimbo.yaml` profile
(`worlds=128`, depth 3, 15 s budget). Do not replace it with `--micro-fast`
(even smaller: two worlds, no lookahead). Seed 1000 verification: loss, ante 4,
149 records.

## Preflight

Already passed. To re-run a single check:

```sh
export NOMAD_ADDR=http://10.1.10.219:4646
export NOMAD_TOKEN='<management-or-submit-token>'
python3 ops/nomad/submit.py ops/nomad/preflight.hcl
```

## Pilot result

`t5-value-pilot` (seeds 10,000-10,099) completed:

- 100/100 complete, 0 errors
- 3 wins / 97 losses
- 7.05 minutes wall-clock, ~14 runs/minute
- output: `/data/jimbo/t5_5k/raw/run_10000.jsonl` ... `run_10099.jsonl`

The 3% pilot win rate is lower than the 7.2% 1k-corpus rate but is a small
sample; the 4,900-run main job is what will estimate it properly.

## Start the 4,900-run main job

Seeds 10,100-14,999. Combined with the pilot this is the full 5,000-run seed
range 10,000-14,999.

### Option A: Python submitter (recommended)

No Nomad CLI and no matching version needed:

```sh
cd /home/totaltaxamount/Dev/jimbo
export NOMAD_ADDR=http://10.1.10.219:4646
export NOMAD_TOKEN='<management-or-submit-token>'
python3 ops/nomad/submit.py ops/nomad/value-main.hcl
```

After submission the laptop can disconnect. The batch job runs on the Nomad
worker and writes directly to `/data`.

### Option B: Web UI

1. Open `http://10.1.10.219:4646/ui`.
2. Log in with the Nomad ACL token.
3. Jobs -> Run Job.
4. Paste the full contents of `ops/nomad/value-main.hcl`.
5. Plan, then Run.

### Option C: Nomad CLI from Nix

Nomad is unfree in nixpkgs:

```sh
cd /home/totaltaxamount/Dev/jimbo
export NOMAD_ADDR=http://10.1.10.219:4646
export NOMAD_TOKEN='<management-or-submit-token>'
NIXPKGS_ALLOW_UNFREE=1 nix-shell -p nomad --run \
  'nomad job run ops/nomad/value-main.hcl'
```

The Python submitter is preferable because the CLI version may differ from the
server.

## Check progress

Any of:

```sh
python3 ops/nomad/status.py t5-value-main
python3 ops/nomad/status.py
```

or the Web UI job page. Each allocation is one seed, so `complete` is the run
count. Expected main-job time is about **6 hours** at the pilot throughput.

After all 5,000 files exist, run the summary job:

```sh
python3 ops/nomad/submit.py ops/nomad/summary.hcl
```

It writes `/data/jimbo/t5_5k/summary.txt` with files/done/wins/losses/errors and
prints the same summary to the allocation log.

## Notes

- The final validation/corpus build happens on the local machine after pulling
  `/data/jimbo/t5_5k/` with `rsync`/SSH.
- The worker has no Python/tar/gzip/rsync in the Nomad task environment, so any
  future jobs should use coreutils or the bundle.
- CPU utilization was about 75% with 12 one-core allocations. The node has 12
  reservable cores; more allocations will queue unless the reservation is
  changed or the desktop client is added.
- The management/bootstrap token should be rotated; create a scoped token for
  job submission and a read-only token for status checks.
- The temporary HTTP server and temporary firewall opening used to install the
  bundle were stopped.

## Continuation after the stopped main job

`t5-value-main` was stopped after 2,183 unique seeds completed. The 47 failed
allocations were duplicate attempts for seeds that also completed successfully,
so they are not missing data.

`value-main2.hcl` runs only the remaining **2,717** seeds, 12,283-14,999. It
uses the Nix buildEnv profile:

```text
/data/jimbo/bundle/env/bin/bash
```

and therefore works on both the Dell and desktop. It is **not submitted**:

```sh
python3 ops/nomad/submit.py ops/nomad/value-main2.hcl
```

or paste the file into the Nomad Web UI. After it completes, run
`ops/nomad/summary.hcl`; it should report 5,000 files, 0 errors.

## 5k value result

The 5k value sweep is complete: 5,000 unique seeds, 360 wins / 4,640 losses,
0 errors, mean final ante 4.278. Prepared corpus:
`datasets/m3/t5_5k_corpus` (value-only, 160 shards). All 264,867 logged Micro
decisions used the fast `datasets/m3/bench.yaml` profile; this corpus is not a
full-Micro behavior dataset.

The last 12 seeds were recovered after the stopped job; the 47 failed
allocations were duplicate attempts for seeds that had already completed.

## Container migration (phases 1-3)

Prepared:

- `ops/nomad/image/` builds `jimbo-bench:t5.3` with the frozen T5.3 bundle
  and a Nix bash/coreutils runtime.
- Dell `nomad-flake/modules/client.nix` enables Docker, allows the `docker`
  driver, starts a local registry on `10.1.10.111:5000`, and trusts that
  insecure registry.
- Desktop `~/nix/modules/nomad/default.nix` enables Docker/Nomad and trusts the
  Dell registry. `podman.dockerCompat` is disabled to avoid the socket
  conflict.

The image was built and tested locally:

- `docker load` image: `jimbo-bench:t5.3`
- seed 1000: 149 records, loss, final ante 4

After reloading Dell and desktop:

```sh
# Dell
curl http://10.1.10.111:5000/v2/
systemctl status docker docker-registry nomad

# desktop
systemctl status docker nomad
docker info | grep -A2 'Insecure Registries'
```

Push the image:

```sh
# if the laptop Docker daemon trusts the registry
ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000

# otherwise push through an SSH tunnel
ssh -N -L 5000:10.1.10.111:5000 compute@10.1.10.111 &
PUSH_REGISTRY=localhost:5000 \
  ops/nomad/image/build.sh /tmp/opencode/jimbo-bundle 10.1.10.111:5000
```

Then run a one-seed Docker check on each node before submitting any Docker
Nomad jobs. The image is `10.1.10.111:5000/jimbo-bench:t5.3` and runs as
UID/GID 2000.

## Container smoke result

`ops/nomad/container-smoke.hcl` ran one seed through the Docker driver on the
Dell and one on the desktop:

- Dell: 149 records, loss, final ante 4, 320 s
- desktop: 149 records, loss, final ante 4, 122 s

The image was pulled from `10.1.10.111:5000/jimbo-bench:t5.3`, the host volume
mounted at `/data`, and the container ran as UID/GID 2000. No large Q job was
started.

## Q-search campaign (2026-12-05)

`ops/nomad/search-300.hcl` is running 300 winning runs (240 train / 30 val /
30 test) with the Micro-fix image:

```text
10.1.10.111:5000/jimbo-bench:t5.3-microfix-20261205
```

Each allocation uses 4 cores and runs:

```text
--search-shadow --search-fast --search-hard-only
--search-rollouts 4 --search-extra-rollouts 4
--search-keep-fraction 0.5 --search-actions 4
```

Pilot seed 10026 produced 320 records, 130 Q states, 464 Q actions, and 2,768
trials. Output goes to `/data/jimbo/t5_5k/search/` on each node.

## Q-search continuation

The original `t5-search-300` fixed-core job was stopped at 146 completed
allocations, but eight of those had no output file. `t5-search-300b.hcl`
continued the remaining seeds with CPU shares (`cpu = 2000`,
`RAYON_NUM_THREADS = "4"`) and reached 46 concurrent searches. Each bench
process still spawned a multi-thread Tokio runtime with one worker per visible
CPU, which pushed both nodes above 70 load average, so that job was stopped at
139 completed output files.

`ops/nomad/search-300c.hcl` is prepared but **not submitted**. It covers the
161 seeds with no completed file and bounds each container to a cpuset:

```hcl
resources {
  cores  = 2
  memory = 1024
}
RAYON_NUM_THREADS = "2"
```

The image is `t5.3-progress-20261205`, whose bench binary uses
`#[tokio::main(flavor = "current_thread")]` and supports per-run progress.
A local container test showed three threads total (one Tokio, two Rayon)
instead of the previous 29. With all core reservations removed, this allows
about eight searches on the Dell and twelve on the desktop without
oversubscribing either host.

Each allocation passes `--progress-every 10`, so its Docker log contains lines
like:

```text
progress run=run-12697 seed=12697 steps=20 records=20 ante=2 stage=shop money=$14 qstates=4 qactions=12 trials=96 elapsed=123.4s
```

The line is written to stderr and also prints at least once every 60 seconds
when steps are slow. `records` counts transition-log lines for that run, while
`qstates`, `qactions`, and `trials` show the Q-search work done so far.

## Q-search progress

Run:

```sh
export NOMAD_ADDR=http://10.1.10.219:4646
export NOMAD_TOKEN='<token>'
python3 ops/nomad/search_progress.py --job t5-search-300c --total 300
```

Add `--watch` to print one line every 60 seconds. The reporter scans only
completed and in-progress search files on both workers; it does not change the
running job. Example output:

```text
search 138/300 done | live=46 | records=34698 (live 763) | qstates=11193 (live 220) | wins=70 losses=68 mean_ante=7.17 | alloc running=46 pending=0 failed=0
```

The old attempts left 161 seeds without a completed output file, including the
23 Dell allocations falsely marked complete after exit 143 and the five earlier
false completions. All 161 are covered by `search-300c.hcl`; no separate
recovery batch is needed.
