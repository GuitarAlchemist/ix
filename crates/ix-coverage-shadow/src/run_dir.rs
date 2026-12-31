//! The directory of one run: claimed once, before anything runs, and concluded once.
//!
//! Nothing here is ever overwritten. A run that died leaves a claim without a conclusion, and that
//! directory stays closed: its attempt is spent. [`RunDir::abandon`] says so for the record, without
//! running anything; a new attempt takes a new directory.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

pub const CLAIM: &str = "claim.json";
pub const OUTCOME: &str = "outcome.json";
/// Written by an abandoned run, once it has stopped.
pub const STOPPED: &str = "stopped.json";

pub struct RunDir(PathBuf);

impl RunDir {
    /// Creating the directory is the claim: of two runs, one gets it.
    pub fn claim(path: &Path, claim: &Value) -> Result<Self, String> {
        std::fs::create_dir(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                format!(
                    "{} is taken: a run is never resumed or repeated in place. Use a new \
                     directory, after `abandon` if that run died",
                    path.display()
                )
            } else {
                format!("{}: {e}", path.display())
            }
        })?;
        let run = Self(path.to_path_buf());
        run.write(CLAIM, text(claim).as_bytes())?;
        Ok(run)
    }

    /// A directory that was claimed earlier.
    pub fn open(path: &Path) -> Self {
        Self(path.to_path_buf())
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Write a new file. An existing one is an error, whatever it holds.
    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let path = self.0.join(name);
        std::fs::File::create_new(&path)
            .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Record how the run ended. The first conclusion stands; a second one is an error.
    pub fn conclude(&self, outcome: &Value) -> Result<(), String> {
        if !self.0.join(CLAIM).is_file() {
            return Err(format!("{} holds no run", self.0.display()));
        }
        // Written aside, then linked: whole or absent, and a link never replaces a file.
        let aside = format!(".outcome-{}", std::process::id());
        self.write(&aside, text(outcome).as_bytes())?;
        let (aside, path) = (self.0.join(aside), self.0.join(OUTCOME));
        let linked = std::fs::metadata(&aside).and_then(|m| {
            let mut p = m.permissions();
            p.set_readonly(true);
            std::fs::set_permissions(&aside, p)?;
            std::fs::hard_link(&aside, &path)
        });
        let removed = remove_read_only(&aside);
        match linked {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(format!(
                "{} already has a conclusion, which stands",
                self.0.display()
            )),
            Err(e) => Err(format!("{}: {e}", path.display())),
            Ok(()) => removed.map_err(|e| format!("{}: {e}", aside.display())),
        }
    }

    /// Whether a conclusion is there already. Yes, if that cannot be told.
    pub fn is_concluded(&self) -> bool {
        self.0.join(OUTCOME).try_exists().unwrap_or(true)
    }

    pub fn is_abandoned(&self) -> bool {
        let outcome = std::fs::read(self.0.join(OUTCOME)).unwrap_or_default();
        let outcome: Value = serde_json::from_slice(&outcome).unwrap_or_default();
        outcome["verdict"] == "abandoned"
    }

    /// Said by the run itself, as its last act: no worker of it is left, and it writes nothing more.
    pub fn confirm_stopped(&self) -> Result<(), String> {
        self.write(STOPPED, text(&json!({"stopped": true})).as_bytes())
    }

    /// Whether an abandoned run has said that it stopped, within `time`.
    pub fn has_stopped(&self, time: Duration) -> bool {
        let start = Instant::now();
        loop {
            if self.0.join(STOPPED).is_file() {
                return true;
            }
            if start.elapsed() >= time {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Conclude a run that died or that should stop. This is only the order: a run that is alive reads
    /// it at its next look, and [`RunDir::has_stopped`] tells when it is carried out.
    ///
    /// Abandoning twice changes nothing: the first reason stands.
    pub fn abandon(&self, reason: &str) -> Result<(), String> {
        if reason.trim().is_empty() {
            return Err("a reason is needed".into());
        }
        let done = self.conclude(&json!({"verdict": "abandoned", "reason": reason}));
        done.or_else(|e| if self.is_abandoned() { Ok(()) } else { Err(e) })
    }
}

/// Windows does not delete a read-only name, and the attribute belongs to the file, not to the
/// name: lift it, delete, and set it again on the one that stays.
#[cfg(windows)]
#[allow(clippy::permissions_set_readonly_false)]
fn remove_read_only(aside: &Path) -> std::io::Result<()> {
    let mut p = std::fs::metadata(aside)?.permissions();
    p.set_readonly(false);
    std::fs::set_permissions(aside, p.clone())?;
    std::fs::remove_file(aside)?;
    let kept = aside.with_file_name(OUTCOME);
    if kept.exists() {
        p.set_readonly(true);
        std::fs::set_permissions(kept, p)?;
    }
    Ok(())
}

#[cfg(not(windows))]
fn remove_read_only(aside: &Path) -> std::io::Result<()> {
    std::fs::remove_file(aside)
}

fn text(v: &Value) -> String {
    format!("{v:#}\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn place(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("ix-shadow-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    /// Run `f` in eight threads that start together, and count the successes.
    fn race(f: impl Fn(usize) -> bool + Sync) -> usize {
        let gate = Barrier::new(8);
        std::thread::scope(|s| {
            let all: Vec<_> = (0..8)
                .map(|i| {
                    let (f, gate) = (&f, &gate);
                    s.spawn(move || {
                        gate.wait();
                        f(i)
                    })
                })
                .collect();
            all.into_iter()
                .filter_map(|t| t.join().ok())
                .filter(|ok| *ok)
                .count()
        })
    }

    #[test]
    fn one_claim_wins_and_the_directory_is_never_taken_again() {
        let p = place("claim");
        assert_eq!(race(|i| RunDir::claim(&p, &json!(i)).is_ok()), 1);
        assert!(RunDir::claim(&p, &json!(9))
            .err()
            .unwrap()
            .contains("taken"));
        std::fs::remove_dir_all(p).unwrap();
    }

    #[test]
    fn the_first_conclusion_stands() {
        let p = place("conclude");
        std::fs::create_dir(&p).unwrap();
        let stranger = RunDir::open(&p).conclude(&json!(0));
        assert!(stranger.unwrap_err().contains("holds no run"));
        std::fs::remove_dir(&p).unwrap();
        let run = RunDir::claim(&p, &json!({})).unwrap();
        assert!(run.abandon(" ").is_err());
        run.conclude(&json!({"verdict": "agree"})).unwrap();
        let kept = std::fs::read(p.join(OUTCOME)).unwrap();
        for e in [
            run.abandon("late"),
            run.conclude(&json!({"verdict": "agree"})),
        ] {
            assert!(e.unwrap_err().contains("already has a conclusion"));
        }
        assert_eq!(std::fs::read(p.join(OUTCOME)).unwrap(), kept);
        assert!(std::fs::metadata(p.join(OUTCOME))
            .unwrap()
            .permissions()
            .readonly());
        assert_eq!(
            std::fs::read_dir(&p).unwrap().count(),
            2,
            "claim and outcome, nothing aside"
        );
        assert!(run.write("claim.json", b"other").is_err());
        let _ = std::fs::remove_dir_all(p);
    }

    #[test]
    fn a_run_declared_abandoned_cannot_conclude() {
        let p = place("abandon");
        let run = RunDir::claim(&p, &json!({})).unwrap();
        RunDir::open(&p).abandon("the machine stopped").unwrap();
        assert!(run.conclude(&json!({"verdict": "agree"})).is_err());
        let kept = std::fs::read_to_string(p.join(OUTCOME)).unwrap();
        assert!(kept.contains("abandoned") && kept.contains("the machine stopped"));
        assert!(
            RunDir::claim(&p, &json!({})).is_err(),
            "its attempt is spent"
        );
        let _ = std::fs::remove_dir_all(p);
    }
}
