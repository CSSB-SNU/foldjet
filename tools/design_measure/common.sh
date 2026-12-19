# Shared by the measurement jobs. usage: meas NAME CMD...  (runs CMD under an nvidia-smi 100 ms sampler)
# Writes $MD/NAME.smi.csv and prints "MEAS NAME rc=.. wall=.. t0=.. t1=.." (epoch seconds).
meas() {
  local name=$1; shift
  nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -lms 100 > $MD/$name.smi.csv &
  local sp=$!
  local t0=$(date +%s.%N)
  "$@" > $MD/$name.log 2>&1
  local rc=$?
  local t1=$(date +%s.%N)
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local win=$($PY $(dirname $UTIL)/window.py smi $MD/$name.smi.csv $t0 $t1 | sed 's/steady=/wsteady=/;s/whole=/wwhole=/')
  echo "MEAS $name rc=$rc t0=$t0 t1=$t1 $($PY $UTIL $MD/$name.smi.csv $t0 $t1) $win"
}
