//! `ix-coverage-shadow compare` and `ix-coverage-shadow abandon`. See the README of this package.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ix_coverage_shadow::compare::compare;
use ix_coverage_shadow::run_dir::RunDir;
use ix_coverage_shadow::skills::Ask;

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
        /// Milliseconds for one launch, all included.
        #[arg(long, default_value_t = 2000)]
        worker_time_ms: u64,
    },
    /// Record that a run died. Runs nothing, and does not free its directory.
    Abandon {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        reason: String,
    },
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Command::Abandon { out, reason } => RunDir::open(&out).abandon(&reason).map(|()| {
            println!("abandoned");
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
                    let bytes =
                        std::fs::read(&input).map_err(|e| format!("{}: {e}", input.display()))?;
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
