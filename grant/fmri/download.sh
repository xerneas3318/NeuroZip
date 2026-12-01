#!/bin/bash
# Parallel ranged download of THINGS-data betas_csv.zip (figshare 43635873, 42,955,087,212 B).
# Each chunk request goes through ndownloader so it gets a fresh signed S3 URL.
URL=https://ndownloader.figshare.com/files/43635873
SIZE=42955087212
CH=1000000000
D=~/projects/NeuroZip-grant/data_fmri_full/parts
N=$(( (SIZE + CH - 1) / CH ))
fetch() {
  i=$1; a=$(( i * CH )); b=$(( a + CH - 1 )); [ $b -ge $SIZE ] && b=$(( SIZE - 1 ))
  want=$(( b - a + 1 )); f=$D/part_$(printf %03d $i)
  for t in 1 2 3 4 5 6 7 8; do
    [ -f $f ] && [ $(stat -c %s $f) -eq $want ] && return 0
    curl -sL --retry 3 -r $a-$b -o $f.tmp $URL && [ $(stat -c %s $f.tmp) -eq $want ] && mv $f.tmp $f && return 0
    sleep 5
  done
  echo "FAILED chunk $i"
}
export -f fetch; export URL SIZE CH D
seq 0 $((N-1)) | xargs -P 6 -I{} bash -c "fetch {}"
echo DOWNLOAD_DONE
