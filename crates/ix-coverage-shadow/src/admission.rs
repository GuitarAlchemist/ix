//! Which cases are counted at all. The same gate for the run and for its later check: what one
//! refuses, the other does too.

use std::time::{Duration, Instant};

use ix_invariant_coverage::coverage::Firings;
use ix_invariant_coverage::{Invariant, InvariantStatus};

use crate::firings::{defects, read_firings};
use crate::skills::Case;

/// Most rows and columns of one case. The protocol of the worker has the same.
pub const MAX_ROWS: usize = 128;
pub const MAX_COLUMNS: usize = 64;

/// Bounds of one batch, next to those of the worker: digits compared, and time.
pub const MAX_WORK: usize = 1 << 26;
pub const MAX_TIME: Duration = Duration::from_secs(30);

/// The gate of one batch. It adds up what the cases cost.
pub struct Admission<'a> {
    start: Instant,
    time: Duration,
    work: usize,
    stop: &'a dyn Fn() -> bool,
}

impl<'a> Admission<'a> {
    pub fn new(time: Duration, stop: &'a dyn Fn() -> bool) -> Self {
        Self {
            start: Instant::now(),
            time,
            work: 0,
            stop,
        }
    }

    /// The catalog and the firings of `case`, if nothing in it would be lost or cost too much.
    pub fn admit(&mut self, case: &Case) -> Result<(Vec<Invariant>, Firings), String> {
        self.admitted(case)
            .map_err(|why| format!("case {:?}: {why}", case.id))
    }

    fn admitted(&mut self, case: &Case) -> Result<(Vec<Invariant>, Firings), String> {
        if self.start.elapsed() > self.time {
            return Err("too late, the batch had its time".into());
        }
        if (self.stop)() {
            return Err("the run was abandoned".into());
        }
        let firings = read_firings(&case.firings)?;
        let (rows, columns) = (case.catalog.len(), firings.exemplars.len());
        if rows > MAX_ROWS || columns > MAX_COLUMNS {
            return Err(format!("{rows} rows and {columns} columns, too large"));
        }
        // Finding equal rows compares each with each.
        self.work += rows * rows * columns;
        if self.work > MAX_WORK {
            return Err("too much work for one batch".into());
        }
        let catalog = case.catalog.iter().map(|&id| Invariant {
            id,
            domain: String::new(),
            description: String::new(),
            artifact: String::new(),
            status: InvariantStatus::Tested,
        });
        let catalog: Vec<_> = catalog.collect();
        let lost = defects(&catalog, &firings);
        if !lost.is_empty() {
            return Err(format!("{lost:?}"));
        }
        Ok((catalog, firings))
    }
}
