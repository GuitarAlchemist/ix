#!/bin/sh
# Run only with an already-installed official Blood 0.0.25 Linux x86_64 binary.
# Temporary scratch only; no packages downloaded, no repository/source writes.
set -eu
test "$#" -ge 1 && test "$#" -le 2
ENGINE=${2:-vm}
case "$ENGINE" in vm|native) ;; *) exit 2;; esac
B=$(realpath "$1")
test "$(sha256sum "$B" | cut -d' ' -f1)" = 1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de
ROOT=$(CDPATH= cd "$(dirname "$0")" && pwd)
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT HUP INT TERM
mkdir -p "$D/model" "$D/home" "$D/cache" "$D/tmp"
cp "$ROOT/blood/"*.blood "$D/model/"
cp "$D/model/main.blood" "$D/green"
export D
python3 -B - <<'PY'
import os,pathlib
d=pathlib.Path(os.environ["D"]); src=(d/"green").read_text()
line="c.answer_nonempty && c.used_tools && c.agent_completed && c.stream_fully_parsed && c.worktree_unmodified"
assert src.count(line)==1
names=line.split(" && ")
for i,name in enumerate(names):
    (d/f"mutant-{i}").write_text(src.replace(line," && ".join(n for n in names if n!=name)))
(d/"mutant-5").write_text(src.replace(line,line+" && c.no_tool_errors"))
PY
cd "$D/model"
test_blood() {
  env -i PATH=/usr/bin:/bin HOME="$D/home" XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp" BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_CC=clang "$B" --db "$D/db" --frozen test --engine "$ENGINE" "$@"
}
verify_green() {
  test_blood >"$D/green-test.log" 2>&1 || { cat "$D/green-test.log"; return 1; }
  cat "$D/green-test.log"
  grep -Fq 'picked=4 executed=4 passed=4 failed=0 skipped=0 refused=0' "$D/green-test.log"
}
verify_green
for i in 0 1 2 3 4 5; do
  cp "$D/mutant-$i" main.blood
  set +e
  test_blood >"$D/abstract-$i.log" 2>&1
  abstract=$?
  test_blood -k '36 original Node CLI' >"$D/observed-$i.log" 2>&1
  observed=$?
  set -e
  printf "mutant=%s abstract_exit=%s observed_exit=%s\n" "$i" "$abstract" "$observed"
  if test "$ENGINE" = native; then
    cat "$D/abstract-$i.log" "$D/observed-$i.log"
  fi
  test "$abstract" = 1
  # VM and native have distinct observed assertion diagnostics; both must execute
  # all four tests without a refusal. An arbitrary nonzero exit is never enough.
  if test "$ENGINE" = native; then
    marker='blood failure: assert failed in model:model.'
  else
    marker='assertion_failed'
  fi
  grep -Fq "$marker" "$D/abstract-$i.log"
  grep -Eq 'listed=0 picked=4 executed=4 (passed=0 failed=4|passed=1 failed=3|passed=2 failed=2|passed=3 failed=1) skipped=0 refused=0$' "$D/abstract-$i.log"
  if test "$i" = 2; then
    test "$observed" = 0
    grep -Fq 'picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0' "$D/observed-$i.log"
  else
    test "$observed" = 1
    grep -Fq "$marker" "$D/observed-$i.log"
    grep -Fq 'picked=1 executed=1 passed=0 failed=1 skipped=0 refused=0' "$D/observed-$i.log"
  fi
done
cp "$D/green" main.blood
verify_green
env -i PATH=/usr/bin:/bin HOME="$D/home" XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp" "$B" --db "$D/db" --frozen check
