#!/bin/bash
# summarize.sh results2.txt  ->  one row per (card model mode case N): reps, wall median [min-max], s/backbone, util_whole, util_steady, files, parse
# columns of results2.txt: RESULT card model mode case N rep wall per util_whole util_steady files parse=
f=$1
awk '$1=="RESULT"{print $2"|"$3"|"$4"|"$5"|"$6}' $f | sort -u | while IFS='|' read card model mode case n; do
  rows=$(awk -v c=$card -v m=$model -v o=$mode -v k=$case -v n=$n '$1=="RESULT"&&$2==c&&$3==m&&$4==o&&$5==k&&$6==n' $f)
  walls=$(echo "$rows" | awk '{print $8}' | sort -n)
  reps=$(echo "$walls" | wc -l)
  med=$(echo "$walls" | awk '{a[NR]=$1} END{printf "%.2f", (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2}')
  mn=$(echo "$walls" | head -1); mx=$(echo "$walls" | tail -1)
  uw=$(echo "$rows" | awk '{s+=$10;c++} END{printf "%.0f", s/c}')
  us=$(echo "$rows" | awk '$11!="n/a"{s+=$11;c++} END{if(c)printf "%.0f", s/c; else printf "n/a"}')
  files=$(echo "$rows" | awk '{print $12}' | sort -n | tail -1)
  parse=$(echo "$rows" | awk '{print $13}' | sed 's/parse=//' | head -1)
  printf "%-6s %-4s %-6s %-15s N=%-5s reps=%d wall %7.2f [%7.2f-%7.2f] s  per-bb %.4f s  util whole %s%% steady %s%%  files %s parse %s\n" $card $model $mode $case $n $reps $med $mn $mx $(awk -v w=$med -v n=$n 'BEGIN{print w/n}') $uw $us $files $parse
done
