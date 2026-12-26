#!/bin/bash
# Inside the container: measure Figure 11 again (experiments/fig11.py says what is measured).
#   bash experiments/fig11.sh <dataset> <number of models> <repetitions>
# The runs go to /project/work/fig11/<dataset>_<models>/; `python experiments/fig11.py collect /project/work/fig11`
# then sums them up.
# Both systems use the same CPU cores and thread count, and take turns, so that other load on the machine hits both.
# A repetition is measured again (both systems) when the machine was too busy: in either system the slowest 1% of the
# models took more than MAXP99 ms to score (about 8 ms on idle cores). Discarded repetitions are kept as busy_*.
set -eo pipefail
DS=$1; N=$2; REPS=${3:-3}; T=${THREADS:-4}; MAXP99=${MAXP99:-20}
H=/home/postgres; REPO=/project/Trails; MS=$REPO/model_selection; OUT=/project/work/fig11
# the T physical cores of one socket that are idle most at the moment
CPUS=${CPUS:-$(python3 - $T <<'PY'
import glob, sys, time
rd = lambda: {int(l.split()[0][3:]): list(map(int, l.split()[1:])) for l in open("/proc/stat") if l[:3] == "cpu" and l[3].isdigit()}
a = rd(); time.sleep(5); b = rd()
idle = {c: (b[c][3] - a[c][3]) / max(1, sum(b[c]) - sum(a[c])) for c in a}; best = {}
top = "/sys/devices/system/cpu/cpu%d/topology/"
for c in idle:
    sib = [int(x) for x in open(top % c + "thread_siblings_list").read().replace("-", ",").split(",")]
    if c == min(sib): best.setdefault(open(top % c + "physical_package_id").read().strip(), []).append((-min(idle[x] for x in sib), c))
pick = min((sorted(v)[:int(sys.argv[1])] for v in best.values()), key=lambda v: sum(x[0] for x in v))
print(",".join(str(c) for _, c in sorted(pick, key=lambda x: x[1])))
PY
)}
echo "$DS $N: cores $CPUS, $(uptime | sed 's/.*load/load/')"
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T CPUS PYTHONDONTWRITEBYTECODE=1
bash $REPO/docker/db.sh stop > /dev/null 2>&1 || true
bash $REPO/docker/db.sh start
PG=$H/pg14.9/bin
# Both systems take their parameters from the same file: the configuration of TRAILS with the folder of this run
# as the place for results and logs. Each scores $N models of $DS on batches of 64 rows.
config() {
  sed -e "s#^log_folder.*#log_folder = $1/log#" -e "s#^result_dir.*#result_dir = $1#" $MS/config/trails.ini > $1/config.ini
}
out_db() {
  config $1
  (cd /project/work && PYTHONPATH=$MS taskset -c $CPUS $H/venv/bin/python $REPO/experiments/fig11.py outside \
    --config=$1/config.ini --dataset=$DS --filtering.models_explore=$N --loader.batch_size=64 > $1/stdout.txt 2>&1)
}
in_db() {
  config $1
  $PG/psql -h localhost -p 28814 -U postgres -d pg_extension -v ON_ERROR_STOP=1 -c "select benchmark_filtering_latency_in_db('$DS', $N, 64, '$1/config.ini')" > $1/stdout.txt 2>&1
}
for r in $(seq 1 $REPS); do
  order="out in"; [ $((r % 2)) = 0 ] && order="in out"
  for try in 1 2 3 4 5 6; do
    B=$OUT/${DS}_${N}
    for s in $order; do d=$B/${s}_$r; rm -rf $d; mkdir -p $d/log; ${s}_db $d; done
    if $H/venv/bin/python - $B $r $DS $N $MAXP99 <<'PY'
import glob, json, sys
B, r, ds, n, limit = sys.argv[1:]; busy = False
for s in ("out", "in"):
    d = json.load(open(glob.glob(f"{B}/{s}_{r}/time_score_*.json")[0])); g = lambda *k: sum(sum(d[x][2:]) for x in k)
    c = sorted(d["track_compute"][2:]); p99 = 1e3 * c[int(.99 * len(c))]; busy |= p99 > float(limit)
    print(ds, n, "run", r, "%-3s total %5.1f s = compute %5.1f + init %4.1f + data %4.1f   (p99 %.1f ms)" % (s, d["latency"], g("track_compute"), g("track_io_model_init"), g("track_io_data_retrievel", "track_io_data_preprocess"), p99), flush=True)
sys.exit(busy)
PY
    then break; fi
    [ $try = 6 ] && { echo "$DS $N run $r: still busy after 6 tries, NOT USABLE"; for s in out in; do rm -rf $B/busy_${s}_${r}_6; mv $B/${s}_$r $B/busy_${s}_${r}_6; done; break; }
    echo "$DS $N run $r: machine busy, measuring this pair again"
    for s in out in; do rm -rf $B/busy_${s}_${r}_$try; mv $B/${s}_$r $B/busy_${s}_${r}_$try; done
  done
done
