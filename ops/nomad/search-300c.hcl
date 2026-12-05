/*
 * Continuation of the 300 shadow-search campaign: the 161 seeds that
 * have no completed output file after the first two attempts.
 *
 * Selected winning runs: 240 train / 30 val / 30 test. The image contains the
 * current bench binary and full Micro fixes. Search rollouts use the fast
 * Micro profile; the executed run remains the teacher policy.
 */
job "t5-search-300c" {
  datacenters = ["homelab"]
  namespace   = "default"
  type        = "batch"
  priority    = 60

  group "search" {
    count = 161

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

    task "search" {
      driver = "docker"

      volume_mount {
        volume      = "data"
        destination = "/data"
      }

      resources {
        cores  = 2
        memory = 1024
      }

      env {
        RAYON_NUM_THREADS = "2"
      }

      template {
        destination = "local/seeds.txt"
        perms       = "644"
        data        = <<EOF
10168
11659
11715
12167
12456
12613
12621
12628
12633
12697
12700
12741
12779
12786
12812
12840
12846
12848
12865
12895
12917
12927
12955
12965
12966
13004
13005
13064
13083
13089
13091
13113
13148
13149
13151
13170
13171
13211
13214
13217
13275
13291
13301
13309
13347
13350
13352
13381
13394
13407
13443
13445
13505
13516
13525
13528
13544
13551
13560
13564
13600
13613
13624
13636
13643
13649
13654
13664
13683
13689
13690
13697
13707
13715
13723
13742
13767
13794
13817
13858
13869
13876
13897
13909
13926
13940
13943
13964
13978
13983
13988
14004
14047
14092
14094
14106
14109
14112
14182
14184
14192
14201
14225
14227
14235
14243
14245
14251
14267
14268
14274
14282
14289
14345
14354
14367
14409
14411
14420
14452
14459
14468
14479
14483
14522
14528
14532
14542
14560
14564
14579
14599
14611
14617
14637
14644
14660
14681
14687
14714
14746
14767
14774
14783
14784
14806
14823
14834
14849
14850
14853
14857
14887
14892
14894
14902
14938
14952
14976
14982
14986
EOF
      }

      template {
        destination = "local/search.sh"
        perms       = "755"
        data        = <<EOF
#!/bin/sh
set -eu
seed=$(tail -n +$((NOMAD_ALLOC_INDEX + 1)) /local/seeds.txt | head -n 1)
if [ -z "$seed" ]; then
  echo "missing seed for allocation index $NOMAD_ALLOC_INDEX" >&2
  exit 1
fi
out="/data/jimbo/t5_5k/search/run_$seed.jsonl"
mkdir -p "$(dirname "$out")"
if [ -s "$out" ] && tail -n 1 "$out" | grep -q '"done"[[:space:]]*:[[:space:]]*true'; then
  echo "skip seed=$seed"
  exit 0
fi
tmp="$out.tmp.$NOMAD_ALLOC_ID"
trap 'rm -f "$tmp"' EXIT
echo "search seed=$seed"
timeout 21600 /opt/jimbo/run-bench.sh \
  --mode run --run-seed "$seed" --ante-cap 8 \
  --search-shadow --search-fast --search-hard-only \
  --search-rollouts 4 --search-extra-rollouts 4 \
  --search-keep-fraction 0.5 --search-actions 4 \
  --progress-every 10 \
  --config /opt/jimbo/config/bench.yaml \
  --log-transitions "$tmp"
tail -n 1 "$tmp" | grep -q '"done"[[:space:]]*:[[:space:]]*true'
mv "$tmp" "$out"
echo "done seed=$seed records=$(wc -l < "$out")"
EOF
      }

      config {
        image      = "10.1.10.111:5000/jimbo-bench:t5.3-progress-20261205"
        force_pull = true
        command    = "/bin/sh"
        args       = ["/local/search.sh"]
      }

      restart {
        attempts = 1
        delay    = "30s"
        mode     = "fail"
      }

      logs {
        max_files     = 3
        max_file_size = 10
      }
    }
  }
}
