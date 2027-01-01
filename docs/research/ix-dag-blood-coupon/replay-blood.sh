#!/bin/sh
set -eu
test "$#" = 2
B=$(realpath "$1")
ENGINE=$2
case "$ENGINE" in vm|native) ;; *) exit 2;; esac
test "$(sha256sum "$B" | cut -d' ' -f1)" = 1b4f8035447afe307ce1c48239579948ddab8b0014e09f44661e7eafd63192de
ROOT=$(CDPATH= cd "$(dirname "$0")" && pwd)
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT HUP INT TERM
mkdir -p "$D/blood" "$D/home" "$D/cache" "$D/tmp"
cp "$ROOT/blood/"*.blood "$D/blood/"
cp "$D/blood/main.blood" "$D/green"
export D
python3 -B - <<'PY'
import os,pathlib
d=pathlib.Path(os.environ["D"]);s=(d/"green").read_text()
pairs=[
('cycle-omitted','    if path(mask,b,a) { return EdgeResult { code: 4, mask } }\n',''),
('self-misclassified','if a == b { return EdgeResult { code: 1, mask } }','if a == b { return EdgeResult { code: 4, mask } }'),
('duplicate-rejected','    EdgeResult { code: 0, mask: mask | edge_bit(a,b) }','    if (mask & edge_bit(a,b)) != 0 { return EdgeResult { code: 4, mask } }\n    EdgeResult { code: 0, mask: mask | edge_bit(a,b) }'),
('topo-last-ready','if !blocked && pick == 3 { pick = node }','if !blocked { pick = node }'),
('reflexivity-lost','if a == b { return true }','if a == b { return false }'),
('missing-endpoint-order','if a >= 3 { return EdgeResult { code: 2, mask } }','if a >= 3 { return EdgeResult { code: 3, mask } }')]
for name,old,new in pairs:
 assert s.count(old)==1
 (d/f"mutant-{name}").write_text(s.replace(old,new))
PY
cd "$D/blood"
run() {
  env -i PATH=/usr/bin:/bin HOME="$D/home" XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp" BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_CC=clang "$B" --db "$D/db" --frozen test --engine "$ENGINE"
}
green() {
  run >"$D/green.log" 2>&1 || { cat "$D/green.log"; return 1; }
  cat "$D/green.log"
  grep -Fq 'picked=3 executed=3 passed=3 failed=0 skipped=0 refused=0' "$D/green.log"
}
green
case "$ENGINE" in vm) marker='assertion_failed';; native) marker='blood failure: assert failed in model:model.';; esac
for f in "$D"/mutant-*; do
 cp "$f" main.blood
 set +e
 run >"$D/red.log" 2>&1
 rc=$?
 set -e
 printf "%s engine=%s exit=%s\n" "$(basename "$f")" "$ENGINE" "$rc"
 cat "$D/red.log"
 test "$rc" = 1
 grep -Fq "$marker" "$D/red.log"
 grep -Eq 'picked=3 executed=3 (passed=0 failed=3|passed=1 failed=2|passed=2 failed=1) skipped=0 refused=0$' "$D/red.log"
done
cp "$D/green" main.blood
green
env -i PATH=/usr/bin:/bin HOME="$D/home" XDG_CACHE_HOME="$D/cache" TMPDIR="$D/tmp" "$B" --db "$D/db" --frozen check
