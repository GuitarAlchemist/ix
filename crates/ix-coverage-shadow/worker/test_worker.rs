//! Plays workers for the tests: a good one, written apart from IX, and bad ones.
//!
//! The behavior is named at the end of its own image, after the last `\nplay:`. Each copy is
//! therefore a different program with its own hash, as a real one would be.

use std::io::{Read, Write};
use std::time::Duration;

/// Five counts for `summary <columns> <row of 0 and 1>…`.
fn count(line: &str) -> String {
    let mut words = line.split(' ');
    assert_eq!(words.next(), Some("summary"));
    let columns: usize = words.next().unwrap().parse().unwrap();
    let rows: Vec<&[u8]> = words.map(str::as_bytes).collect();
    assert!(rows.iter().all(|r| r.len() == columns));
    let empty = |r: &[u8]| !r.contains(&b'1');
    let orphans = rows.iter().filter(|r| empty(r)).count();
    let gaps = (0..columns)
        .filter(|&c| rows.iter().all(|r| r[c] == b'0'))
        .count();
    let pairs: usize = (0..rows.len())
        .map(|i| {
            rows[i + 1..]
                .iter()
                .filter(|r| !empty(r) && **r == rows[i])
                .count()
        })
        .sum();
    format!("{} {columns} {orphans} {gaps} {pairs}\n", rows.len())
}

/// Start a copy of this program that sleeps, with nothing of ours in its hands.
#[cfg(target_os = "linux")]
// Leaving it uncollected is the point: the caller of the worker has to deal with it.
#[allow(clippy::zombie_processes)]
fn leave(role: &str, mark: &str) {
    use std::process::{Command, Stdio};
    Command::new("/proc/self/exe")
        .args([role, mark])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // By this path, since the running image has no name on disk.
    let image = std::fs::read("/proc/self/exe").unwrap();
    let at = image.windows(6).rposition(|w| w == b"\nplay:");
    let play = at.map_or(String::new(), |i| {
        String::from_utf8_lossy(&image[i + 6..]).into()
    });
    let (play, mark) = play.split_once(' ').unwrap_or((&play, ""));
    #[cfg(target_os = "linux")]
    match args[0].as_str() {
        "stay" => return std::thread::sleep(Duration::from_secs(60)),
        // Leaves the session, then hands over to a grandchild and ends.
        "detach" => {
            // SAFETY: no argument, no memory.
            unsafe { libc::setsid() };
            return leave("stay", &args[1]);
        }
        _ => {}
    }
    assert_eq!(args, ["ix-cover-v2", "lot"]);
    if play == "ignore-input" {
        println!("nothing");
        std::thread::sleep(Duration::from_millis(50));
        return;
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let lines: Vec<&str> = input.lines().collect();
    let mut answer = format!("ix-cover-v2 OK {}\n", lines.len());
    lines.iter().for_each(|l| answer += &count(l));
    match play {
        "wrong-digit" => {
            let last = answer.len() - 2;
            let other = if answer.as_bytes()[last] == b'7' {
                "8"
            } else {
                "7"
            };
            answer.replace_range(last..=last, other);
        }
        "no-newline" => drop(answer.pop()),
        "silent" => answer.clear(),
        "sleep" => std::thread::sleep(Duration::from_secs(60)),
        "endless" => loop {
            if std::io::stdout().write_all(&[b'x'; 4096]).is_err() {
                return;
            }
        },
        "see-environment" if std::env::vars_os().next().is_none() => answer = "none".into(),
        "write-a-file" => {
            let p = std::env::temp_dir().join(mark);
            let _ = std::fs::write(p, "x");
        }
        "eat-memory" => {
            let v = vec![1u8; 1 << 30];
            answer.push(v[v.len() / 2] as char);
        }
        #[cfg(target_os = "linux")]
        "leave-a-child" => leave("stay", mark),
        #[cfg(target_os = "linux")]
        "leave-a-detached-one" => leave("detach", mark),
        _ => {}
    }
    print!("{answer}");
    std::io::stdout().flush().unwrap();
    match play {
        "answer-then-sleep" => std::thread::sleep(Duration::from_secs(60)),
        #[cfg(target_os = "linux")]
        "close-then-sleep" => {
            // SAFETY: nothing uses them any more.
            unsafe { (libc::close(1), libc::close(2)) };
            std::thread::sleep(Duration::from_secs(60));
        }
        "standard-error" => eprintln!("x"),
        "exit-2" => std::process::exit(2),
        "abort" => std::process::abort(),
        _ => {}
    }
}
