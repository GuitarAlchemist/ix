#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
lean_bin=lean
rustc_bin=rustc
if [[ -n "$LEAN" ]]; then lean_bin="$LEAN"; fi
if [[ -n "$RUSTC" ]]; then rustc_bin="$RUSTC"; fi
"$lean_bin" --version
"$lean_bin" -DwarningAsError=true QStarContract.lean
"$rustc_bin" --version
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/src"
cp check_qstar.rs "$tmp/"
for f in astar qstar; do
  if [[ -f "src/$f.rs" ]]; then
    cp "src/$f.rs" "$tmp/src/"
  else
    curl -fsSL --max-time 30 "https://raw.githubusercontent.com/GuitarAlchemist/ix/949f992de37d4a25f22a4b567e1063ede15bfe9f/crates/ix-search/src/$f.rs" -o "$tmp/src/$f.rs"
  fi
done
test "$(git hash-object "$tmp/src/astar.rs")" = 9506e93a5680d262e1c96c3c8ce10af80cee9bfe
test "$(git hash-object "$tmp/src/qstar.rs")" = b61d012dd086ce6f8e24352274a2ae889cc06fbf
compile() { "$rustc_bin" --edition=2021 --test "$tmp/check_qstar.rs" -o "$tmp/witness"; }
fail_expected() {
  local witness="$1" diagnostic="$2" status
  if "$tmp/witness" --nocapture "$witness" > "$tmp/test.log" 2>&1; then
    echo "ERROR: expected $witness to fail"; exit 1
  else
    status=$?
  fi
  grep '^graph=' "$tmp/test.log"
  test "$status" -eq 101
  grep -Fq "$diagnostic" "$tmp/test.log"
  echo "RED $witness: $diagnostic"
}
compile
"$tmp/witness" --skip four_node --skip five_node
fail_expected four_node "reported cost disagrees with the returned path"
fail_expected five_node "weight=1 exceeds the exhaustive optimum"

# Scratch experiment 1: ignore obsolete queue entries before goal/closed handling.
awk '
  /^pub fn qstar_weighted</ { weighted=1 }
  weighted && /while let Some\(current\) = open.pop\(\) \{/ && !changed {
    print
    print "        if g_scores.get(&current.state).is_some_and(|&best| current.g_cost > best) {"
    print "            continue;"
    print "        }"
    changed=1
    next
  }
  { print }
  END { if (!changed) exit 1 }
' "$tmp/src/qstar.rs" > "$tmp/stale.rs"
mv "$tmp/stale.rs" "$tmp/src/qstar.rs"
compile
"$tmp/witness" --nocapture four_node
fail_expected five_node "weight=1 exceeds the exhaustive optimum"

# Scratch experiment 2: reopen a closed state when a better route arrives.
awk '
  /^pub fn qstar_weighted</ { weighted=1 }
  /^pub fn qstar_two_head</ { weighted=0 }
  weighted && /if closed.contains\(&successor\)/ {
    getline; getline
    next
  }
  weighted && /if new_g < prev_g/ {
    print
    print "                closed.remove(&successor);"
    next
  }
  { print }
' "$tmp/src/qstar.rs" > "$tmp/reopen.rs"
mv "$tmp/reopen.rs" "$tmp/src/qstar.rs"
compile
"$tmp/witness" --nocapture
