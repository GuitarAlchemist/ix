#!/bin/sh
set -eu
test "$#" = 1
SOURCE=$(realpath "$1")
ROOT=$(CDPATH= cd "$(dirname "$0")" && pwd)
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT HUP INT TERM
mkdir -p "$D/reference" "$D/rust"
cp "$ROOT/reference/harness.rs" "$D/reference/"
cp "$ROOT/rust/common.rs" "$ROOT/rust/generated_fixture.rs" "$D/rust/"
python3 -B "$ROOT/prepare-reference.py" "$SOURCE" "$D/reference/dag.rs"
cp "$D/reference/dag.rs" "$D/green"
export D
python3 -B - <<'PY'
import os,pathlib
d=pathlib.Path(os.environ["D"]);s=(d/"green").read_text()
pairs=[
('cycle-omitted','''        if self.has_path(&to, &from) {
            return Err(DagError::CycleDetected(from, to));
        }
''',''),
('self-misclassified','return Err(DagError::SelfLoop(from));','return Err(DagError::CycleDetected(from, to));'),
('duplicate-edge-rejected','''        self.edges
            .entry(from.clone())''','''        if self.edges.get(&from).is_some_and(|s| s.contains(&to)) {
            return Err(DagError::CycleDetected(from, to));
        }
        self.edges
            .entry(from.clone())'''),
('topo-last-ready','ready.pop_first()','ready.pop_last()'),
('reflexivity-lost','''        if start == end {
            return true;
        }''','''        if start == end {
            return false;
        }'''),
('missing-from-wrong-id','return Err(DagError::NodeNotFound(from));','return Err(DagError::NodeNotFound(to));'),
('duplicate-node-pushed','''        if self.nodes.contains_key(&id) {
            return Err(DagError::DuplicateNode(id));
        }
''','')]
for name,old,new in pairs:
 assert s.count(old)==1
 (d/f"mutant-{name}").write_text(s.replace(old,new))
PY
build(){ rustc --edition=2021 --test "$D/reference/harness.rs" -o "$D/test-bin"; }
green(){
 build
 "$D/test-bin" --test-threads=1 >"$D/green.log" 2>&1 || { cat "$D/green.log"; return 1; }
 cat "$D/green.log"
 grep -Fq 'test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out' "$D/green.log"
}
green
for f in "$D"/mutant-*; do
 cp "$f" "$D/reference/dag.rs"
 build
 set +e
 "$D/test-bin" --test-threads=1 >"$D/red.log" 2>&1
 rc=$?
 set -e
 printf "%s rust exit=%s\n" "$(basename "$f")" "$rc"
 cat "$D/red.log"
 test "$rc" = 101
 grep -Fq 'test result: FAILED.' "$D/red.log"
 grep -Fq 'actual_original_dynamic_operation_corpus ... FAILED' "$D/red.log"
done
cp "$D/green" "$D/reference/dag.rs"
green
