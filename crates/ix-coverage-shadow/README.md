# ix-coverage-shadow

An experiment: count the coverage matrix with IX, then ask an independent program the same question
and compare the two answers byte for byte.

- **Rust decides.** `ix-invariant-coverage` gives the result. A worker that differs, fails or is late
  costs the proof, never the result.
- **Off by default.** No crate depends on this one, no skill of it is linked into `ix` or `ix-mcp`, and
  without `--worker` nothing is launched.
- **No cache, no authority.** The unmodified `lower` and `execute` run with `NoCache`. Nothing is
  reused from one run to the next, and no policy is read or changed.
- **For an approved worker, on a disposable Linux without secrets.** The confinement below guards
  against the mistakes of a program that was reviewed. It is not a cell for a hostile one.

```bash
cargo run -p ix-coverage-shadow --bin ix-coverage-shadow -- compare --input cases.json --out run-1
#   … --worker PROGRAM --worker-sha256 HEX [--worker-time-ms 2000]
cargo run -p ix-coverage-shadow --bin ix-coverage-shadow -- verify --input cases.json --out run-1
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
| 3 | `no result` | bad input, an input over a bound, or the directory was already used |

## A run

`--out` must not exist: creating it is the claim, made before anything runs. Files are created, never
replaced, and `outcome.json` is written once. A run that died leaves no `outcome.json` and its
directory stays closed: a new attempt takes a new directory.

`abandon` writes the conclusion `abandoned`. Either it or the run's own conclusion comes first, never
both. Writing it is an order; that the order was carried out is a separate answer:

| Exit | `abandon` says | Meaning |
|---|---|---|
| 0 | `abandoned, and stopped` | the run itself wrote `stopped.json`, as its last act: its worker was killed and seen to end, and it writes nothing more |
| 4 | `stop pending` | the run has not said so within `--wait-ms` (10 s): it died before, or it is still stopping. Ask again, or look for the process |
| 3 | an error | the run had already concluded, and that stands |

A run looks for the order before each case, before each file, before launching the worker, before
sending it the input, and after each thing that comes back from it, while waiting about every 20 ms. An
answer that is ready but comes after the order, or after the deadline, is not used. Between a look and
the act that follows it, the order may still arrive; that is why only the run's own word counts as
stopped.

The summary accepts exactly the batches announced before the run: a missing, repeated or foreign batch,
or one that answers for other cases, is an error.

`outcome.json` is read-only against accidents. That proves nothing by itself: whoever owns the
directory can rewrite it. **`verify`** therefore starts again from the input and the text files of the
run. It writes the request lines again, counts them with code that shares nothing with the matrix of
IX, compares requests, counts, answers and hashes with the files, draws the verdict again, and refuses
a file that is not part of the run. The cases go through the same gate as in a run, with the same
bounds: a record made by hand for a case that `compare` refuses is refused too. It is still this
package checking itself; the files are plain text so that a reviewer can do the same with other tools. `verify` cannot tell who launched the run, nor
that the named worker is what gave the answers.

| Bound | Value |
|---|---|
| input file | 16 MiB, checked on the opened file before and while it is read; a pipe is refused, not waited for |
| cases | 65,536, in batches of 4,096 |
| one case | 128 rows, 64 exemplars |
| counting, per batch, by a run and by `verify` | 2²⁶ digits compared, and no new case after 30 s |
| worker program | 64 MiB, checked before and while it is read |
| worker, per batch | 2 s by default and 60 s at most, 512 MiB of address space, 1 MiB of answer |

## The worker

Launched as `PROGRAM ix-cover-v2 lot`, with an empty environment. Each request line is
`summary <columns> <row>…`, a row being one `0` or `1` per exemplar. The answer is
`ix-cover-v2 OK <lines>`, then `<rows> <columns> <orphans> <gaps> <redundant pairs>` for each line.

**On Linux x86-64**, the only place where it is launched:

- *The image.* The bytes are copied to a sealed memory file, hashed there and executed from there.
- *What it may call.* A kernel filter (seccomp) lists the 41 system calls that
  are free and the few that are allowed with certain arguments, such as opening a file only to read it.
  **Any other call kills the worker.** Creating, writing, truncating, renaming or deleting a file,
  opening a socket, and starting a process or a thread are not in the list. `tests/worker.rs` tries 24
  such acts.
- *Nothing survives it.* It has no descendant, so killing it is enough. The kernel kills it if this
  program dies.
- *Fail closed.* It receives its input only after `/proc` shows that it runs the hashed file and has one
  filter more than this program. If anything cannot be set up, it does not run, or is killed, and the
  proof is refused.
- *Bounded waits.* Every wait on it has the same deadline, and killing it has five seconds.

**Anywhere else the worker is refused and not launched**, because this crate cannot give these
guarantees there. The counts of IX are given all the same.

What this does not give, and what it assumes:

- **No isolation of hostile code.** The filter lets our launch through by comparing its five arguments.
  That is not a right that the kernel takes back once used. A program written for it could search for
  those addresses and launch another image. No such program was made or tried here. It would stay under
  the same filter and limits, but the hash would no longer say what runs. So the hash tells which image
  was launched and seen running before the input, and the program must be one that was reviewed.
- **It may read any file that we may read.** It has nowhere to send it but its answer, which is kept in
  the run directory. Run it where there is nothing secret to read.
- The libraries that it loads dynamically are not hashed, though they run under the same filter.
- The kernel is trusted, `/proc` included, and so is whoever owns the run directory.

A stronger boundary has to come from outside: a disposable virtual machine or container, without
network, secrets or host files. The measurements were made in one.

`worker/coverage.blood` is the worker used for the measurements, written in Blood 0.0.25. No Blood
binary or compiler is in this repository, and CI does not use Blood: `worker/test_worker.rs` plays the
good and bad workers there.

## Rollback

Delete this directory and its line in `Cargo.toml`, `crate-maturity.toml`, `.sentrux/rules.toml` and
`README.md`. Nothing else refers to it and no data format outlives it.
