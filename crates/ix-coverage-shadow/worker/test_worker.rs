//! Plays workers for the tests: a good one, written apart from IX, and bad ones.
//!
//! The behavior is named at the end of its own image, after the last `\nplay:`. Each copy is
//! therefore a different program with its own hash, as a real one would be.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::process::Command;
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
    let same = |i: usize| rows[i + 1..].iter().filter(|r| **r == rows[i]).count();
    let pairs: usize = (0..rows.len()).filter(|&i| !empty(rows[i])).map(same).sum();
    format!("{} {columns} {orphans} {gaps} {pairs}\n", rows.len())
}

/// Things that a confined worker cannot do. `at` is a file to do them to. The result does not matter:
/// it should not be alive to see it.
fn forbidden(play: &str, at: &str) {
    use std::net::{TcpStream, UdpSocket};
    match play {
        "create" => drop(File::create_new(at)),
        "write" => drop(OpenOptions::new().write(true).open(at)),
        "append" => drop(OpenOptions::new().append(true).open(at)),
        "truncate" => drop(OpenOptions::new().write(true).truncate(true).open(at)),
        "delete" => drop(std::fs::remove_file(at)),
        "rename" => drop(std::fs::rename(at, format!("{at}.moved"))),
        "link" => drop(std::fs::hard_link(at, format!("{at}.linked"))),
        "make-directory" => drop(std::fs::create_dir(format!("{at}.made"))),
        "change-mode" => {
            let mut p = std::fs::metadata(at).unwrap().permissions();
            p.set_readonly(true);
            drop(std::fs::set_permissions(at, p));
        }
        "connect" => drop(TcpStream::connect("127.0.0.1:9")),
        "send" => drop(UdpSocket::bind("127.0.0.1:0")),
        "start-a-process" => drop(Command::new("/bin/true").spawn()),
        "start-a-thread" => drop(std::thread::Builder::new().spawn(|| ())),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        // SAFETY: raw system calls, given plain numbers and strings that outlive them.
        _ => unsafe {
            let no = std::ptr::null::<libc::c_char>();
            let path = std::ffi::CString::new(at).unwrap();
            match play {
                "become-another" => {
                    let argv = [c"/bin/true".as_ptr(), no];
                    libc::execv(argv[0], argv.as_ptr());
                }
                // The very call that launched it, but for the addresses, which it cannot know.
                "become-another-by-descriptor" => {
                    let argv = [c"true".as_ptr(), no];
                    let fd = libc::open(c"/bin/true".as_ptr(), libc::O_RDONLY);
                    let empty = c"".as_ptr();
                    let flags = libc::AT_EMPTY_PATH;
                    libc::syscall(libc::SYS_execveat, fd, empty, argv.as_ptr(), &no, flags);
                }
                // Reading is allowed, but this empties the file.
                "truncate-while-reading" => {
                    libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_TRUNC);
                }
                "create-while-reading" => {
                    libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CREAT, 0o600);
                }
                "unix-socket" => {
                    libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0);
                }
                "ring" => {
                    libc::syscall(libc::SYS_io_uring_setup, 1, 0);
                }
                "write-elsewhere" => {
                    libc::write(0, path.as_ptr().cast(), 1);
                }
                "share-an-output" => {
                    libc::fcntl(1, libc::F_DUPFD, 5);
                }
                "raise-a-limit" => {
                    let l = libc::rlimit {
                        rlim_cur: libc::RLIM_INFINITY,
                        rlim_max: libc::RLIM_INFINITY,
                    };
                    libc::setrlimit(libc::RLIMIT_AS, &l);
                }
                "signal-another" => {
                    libc::kill(1, 0);
                }
                "old-numbering" => {
                    // `getegid` as a 32-bit program asks for it. In the usual numbering this is
                    // `futex`, which is allowed.
                    std::arch::asm!("int 0x80", inout("eax") 202 => _);
                }
                _ => {}
            }
        },
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        _ => {}
    }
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
    assert_eq!(args, ["ix-cover-v2", "lot"]);
    if play == "ignore-input" {
        println!("nothing");
        return std::thread::sleep(Duration::from_millis(50));
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let lines: Vec<&str> = input.lines().collect();
    let mut answer = format!("ix-cover-v2 OK {}\n", lines.len());
    lines.iter().for_each(|l| answer += &count(l));
    match play {
        "wrong-digit" => {
            let last = answer.len() - 2;
            let seven = answer.as_bytes()[last] == b'7';
            answer.replace_range(last..=last, if seven { "8" } else { "7" });
        }
        "no-newline" => drop(answer.pop()),
        "silent" => answer.clear(),
        "sleep" => std::thread::sleep(Duration::from_secs(60)),
        "endless" => while std::io::stdout().write_all(&[b'x'; 4096]).is_ok() {},
        "see-environment" if std::env::vars_os().next().is_none() => answer = "none".into(),
        "see-descriptors" => {
            let open = |n: &u32| std::fs::metadata(format!("/proc/self/fd/{n}")).is_ok();
            answer = format!("{:?}", (0..64).filter(open).collect::<Vec<_>>());
        }
        "eat-memory" => {
            let v = vec![1u8; 1 << 30];
            answer.push(v[v.len() / 2] as char);
        }
        _ => forbidden(play, mark),
    }
    print!("{answer}");
    std::io::stdout().flush().unwrap();
    match play {
        "answer-then-sleep" => std::thread::sleep(Duration::from_secs(60)),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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
