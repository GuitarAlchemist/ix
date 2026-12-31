//! `ix-coverage-shadow compare` and `ix-coverage-shadow abandon`. See the README of this package.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use ix_coverage_shadow::compare::{compare, MAX_INPUT};
use ix_coverage_shadow::run_dir::RunDir;
use ix_coverage_shadow::skills::Ask;
use ix_coverage_shadow::verify::verify;
use ix_coverage_shadow::worker::read_file;

#[derive(Parser)]
#[command(about = "Compare coverage counts with an independent worker. Rust decides.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Count with IX and, if a worker is named, compare. Exits 0 on `agree` or `off`, 2 when the
    /// proof is refused, 3 when there is no result.
    Compare {
        /// JSON file: {"cases": [{"id", "catalog": [ids], "firings": "raw JSON text"}]}
        #[arg(long)]
        input: PathBuf,
        /// Directory of this run. It must not exist.
        #[arg(long)]
        out: PathBuf,
        /// Program to ask. Without it, nothing is launched.
        #[arg(long, requires = "worker_sha256")]
        worker: Option<PathBuf>,
        /// SHA-256 of that program, from its review.
        #[arg(long, requires = "worker")]
        worker_sha256: Option<String>,
        /// Milliseconds for one launch, all included. 60000 at most.
        #[arg(long, default_value_t = 2000)]
        worker_time_ms: u64,
    },
    /// Check a concluded run again, from its raw files and its input. Launches nothing. Exits 0 when
    /// everything holds, whatever the verdict was, and 3 otherwise.
    Verify {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Tell a run to stop, or record that it died. Launches nothing, and does not free its directory.
    /// Exits 0 once the run says that it has stopped, its worker included, and 4 if it has not said
    /// so in time: it may have died before, or still be running. Asking again is allowed.
    Abandon {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        reason: String,
        /// Milliseconds to wait for the run to say that it has stopped.
        #[arg(long, default_value_t = 10_000)]
        wait_ms: u64,
    },
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Command::Abandon {
            out,
            reason,
            wait_ms,
        } => {
            let run = RunDir::open(&out);
            run.abandon(&reason).map(|()| {
                if run.has_stopped(Duration::from_millis(wait_ms)) {
                    println!("abandoned, and stopped");
                    0
                } else {
                    println!("abandoned, stop pending: the run has not said that it stopped");
                    4
                }
            })
        }
        Command::Verify { input, out } => read_file(&input, MAX_INPUT)
            .and_then(|bytes| verify(&bytes, &out))
            .map(|v| {
                println!("{v}");
                0
            }),
        Command::Compare {
            input,
            out,
            worker,
            worker_sha256,
            worker_time_ms,
        } => {
            let ask = worker.zip(worker_sha256).map(|(program, sha256)| {
                Ok(Ask {
                    program: program
                        .to_str()
                        .ok_or("the worker path is not UTF-8")?
                        .into(),
                    sha256,
                    time_ms: worker_time_ms,
                })
            });
            ask.transpose()
                .and_then(|ask| {
                    let bytes = read_file(&input, MAX_INPUT)?;
                    compare(&bytes, &out, ask)
                })
                .map(|v| {
                    println!("{v}");
                    if v["verdict"] == "refused" {
                        2
                    } else {
                        0
                    }
                })
        }
    };
    ExitCode::from(done.unwrap_or_else(|why| {
        eprintln!("ix-coverage-shadow: {why}");
        3
    }))
}
