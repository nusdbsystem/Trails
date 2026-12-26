#!/bin/bash
# In the container: start or stop PostgreSQL, or load a dataset as tables.
#   db.sh start            db.sh stop            db.sh load frappe|uci_diabetes|criteo
set -eo pipefail
H=/home/postgres; PG=$H/pg14.9/bin; D=$H/pgdata; REPO=/project/Trails
# the Python inside the server imports the packages and the code of TRAILS from here
export PYTHONPATH=$H/venv/lib/python3.8/site-packages:$REPO/model_selection PYTHONDONTWRITEBYTECODE=1
SQL="$PG/psql -h localhost -p 28814 -U postgres -d pg_extension -v ON_ERROR_STOP=1 -q"
case $1 in
start)
  [ -f $D/PG_VERSION ] || $PG/initdb -D $D -U postgres --auth=trust -E UTF8 --locale=C > /dev/null
  $PG/pg_ctl -D $D status > /dev/null || (cd $REPO && ${CPUS:+taskset -c $CPUS} $PG/pg_ctl -D $D -w -o "-p 28814" -l $H/pg.log start)
  $PG/psql -h localhost -p 28814 -U postgres -lqt | cut -d'|' -f1 | grep -qw pg_extension || $PG/createdb -h localhost -p 28814 -U postgres pg_extension
  # the extension, and the procedures (model_selection_end2end, ...), which are defined in the repository
  # (not there yet while the image is built: a container does this step when it starts)
  [ ! -f $REPO/pg_extension/procedures.sql ] || \
    $SQL -c "CREATE EXTENSION IF NOT EXISTS pg_extension" -f $REPO/pg_extension/procedures.sql ;;
stop) $PG/pg_ctl -D $D -m fast -w stop ;;
load)
  # three tables per dataset, <dataset>_train, _valid and _test, straight from the libsvm files
  for part in ${PARTS:-train valid test}; do
    f=/project/exp_data/data/$2/$part.libsvm; t=$2_$part
    n=$(head -1 $f | wc -w)
    cols=$(seq -s, -f 'col%g' 1 $((n - 1)))
    $SQL -c "DROP TABLE IF EXISTS $t" -c "CREATE TABLE $t (id SERIAL PRIMARY KEY, label INTEGER, $(echo $cols | sed 's/,/ TEXT, /g') TEXT)"
    sed 's/ *$//' $f | $SQL -c "\\copy $t(label,$cols) FROM STDIN DELIMITER ' '"
    echo "$t: $($SQL -At -c "SELECT count(*) FROM $t") rows"
  done
  for part in ${PARTS:-train valid test}; do $SQL -c "ANALYZE $2_$part"; done ;;
*) sed -n 2,3p $0; exit 1 ;;
esac
