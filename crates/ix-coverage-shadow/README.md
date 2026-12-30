# ix-coverage-shadow

An experiment: count the coverage matrix with IX, then ask an independent program the same question
and compare the two answers byte for byte.

- **Rust decides.** `ix-invariant-coverage` gives the result. A worker that differs, fails or is late
  costs the proof, never the result.
- **Off by default.** No crate depends on this one, no skill of it is linked into `ix` or `ix-mcp`, and
  without `--worker` nothing is launched.
- **No cache, no authority.** The unmodified `lower` and `execute` run with `NoCache`. Nothing is
  reused from one run to the next, and no policy is read or changed.

```bash
cargo run -p ix-coverage-shadow --bin ix-coverage-shadow -- compare --input cases.json --out run-1
#   … --worker PROGRAM --worker-sha256 HEX [--worker-time-ms 2000]
cargo run -p ix-coverage-shadow --bin ix-coverage-shadow -- abandon --out run-1 --reason "power cut"
```

`cases.json` is `{"cases": [{"id": "…", "catalog": [1, 2], "firings": "…"}]}`, where `firings` is the
raw text of a firings file. It is read strictly: a repeated key, a repeated hit, an undeclared exemplar
or an unknown invariant gives no result. The reading of `ix-invariant-coverage` itself is unchanged.

| Exit | `verdict` | Meaning |
|---|---|---|
| 0 | `agree` | every announced batch was answered with the same bytes |
| 0 | `off` | no worker was named; the counts of IX are there |
| 2 | `refused` | the counts of IX are there, the proof is not; `cause` says why |
| 3 | `no result` | bad input, or the directory was already used |

## A run

`--out` must not exist: creating it is the claim, made before anything runs. Files are created, never
replaced, and `outcome.json` is written once. A run that died leaves no `outcome.json` and its
directory stays closed. `abandon` records that, launches nothing and frees nothing: a new attempt takes
a new directory. If the run was still alive, its own conclusion is then refused.

The summary accepts exactly the batches announced before the run: a missing, repeated or foreign batch,
or one that answers for other cases, is an error.

## The worker

Launched as `PROGRAM ix-cover-v2 lot`, with an empty environment. Each request line is
`summary <columns> <row>…`, a row being one `0` or `1` per exemplar. The answer is
`ix-cover-v2 OK <lines>`, then `<rows> <columns> <orphans> <gaps> <redundant pairs>` for each line.

On Linux:

- the bytes are copied to a sealed memory file, hashed there and executed from there, and the process is
  checked to run that file before it receives its input;
- time, output and memory are bounded, and writing to a file is not possible;
- whatever it starts is killed, even detached from its session, and costs the proof.

**On any other platform the worker is refused and not launched**, because this crate cannot give these
guarantees there. The counts of IX are given all the same.

Not covered: the libraries that the program loads dynamically, a reviewed program that would itself
execute another one in its place, and processes the worker started if this program is killed outright
(the worker itself dies with it).

`worker/coverage.blood` is the worker used for the measurements, written in Blood 0.0.25. No Blood
binary or compiler is in this repository, and CI does not use Blood: `worker/test_worker.rs` plays the
good and bad workers there. That worker accepts at most 64 exemplars and 128 invariants; above that it
refuses, and so the proof is refused.

## Rollback

Delete this directory and its line in `Cargo.toml`, `crate-maturity.toml`, `.sentrux/rules.toml` and
`README.md`. Nothing else refers to it and no data format outlives it.
