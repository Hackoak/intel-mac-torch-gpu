#!/bin/bash
set -eu
cd "$(dirname "$0")"
d="$(cd ../../.. && pwd)/build/cache/torch28-full/dnn/clean"
cd "$d"
pwd -P
df -h .
for log in config.log build.log finish.log package.log suite.log upstream.log extra.log;do
  if [[ -f "$log" ]];then
    printf '\n%s\n' "$log"
    tail -n 3 "$log" | cut -c1-165
  fi
done
