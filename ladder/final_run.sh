#!/bin/bash
# 本番の総当たり: 最終版 8 つの全 28 組を、64 試合同時×左右入れ替え×種 2 つ（1 組 256 試合）で戦わせる
# 使い方: bash final_run.sh <並列数> <種の始まり...>
cd ~/arena/final
PY=/home/user/hns-next/.venv/bin/python
P=${1:-6}; shift
SEEDS=${@:-"9001 9101"}
M="pbt qlearn imitation ppo league master codeevo search"
: > jobs.txt
for s in $SEEDS; do
  set -- $M
  for a in $M; do for b in $M; do
    [[ "$a" < "$b" ]] && echo "$HOME/arena/final/entries/$a $HOME/arena/final/entries/$b 64 $s" >> jobs.txt
  done; done
  for a in $M; do echo "$HOME/arena/final/entries/$a builtin:baseline 64 $s" >> jobs.txt; done
done
cat jobs.txt | xargs -P $P -L 1 sh -c 'ARENA_CORE=$HOME/arena/core '"$PY"' ~/arena/ladder_code/match_one.py "$0" "$1" "$2" "$3" 2>/dev/null | grep "^RESULT" >> results.jsonl'
echo DONE >> results.jsonl.done
