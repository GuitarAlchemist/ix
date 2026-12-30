//! Compare the invariant-coverage counts of IX with those of an independent worker program.
//!
//! **Rust decides.** IX's own [`CoverageMatrix`](ix_invariant_coverage::CoverageMatrix) gives the
//! result. The worker answers the same question afterwards, and only the verdict on the proof
//! depends on it. A worker that differs, fails, is late or cannot be controlled costs the proof,
//! never the result.
//!
//! **Off unless asked.** No other crate depends on this one, and without a worker nothing is
//! launched. The pipeline runs through the unmodified `lower` and `execute` with `NoCache`; there is
//! no stored result, no authority and no policy here.
//!
//! For the binary of this package, not as an API: see its README.

pub mod admission;
pub mod compare;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod filter;
pub mod firings;
pub mod json;
pub mod run_dir;
pub mod skills;
pub mod verify;
pub mod worker;

use sha2::{Digest, Sha256};

pub(crate) fn sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}
