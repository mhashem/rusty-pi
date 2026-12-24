//! Raw mode, and reading keys from stdin on a thread of its own.

use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::mem::ManuallyDrop;
use std::os::fd::FromRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use crate::key::{Input, InputParser};

/// Bracketed paste on, and ask for unambiguous key codes. Terminals ignore what they do not know.
const ENTER: &str = "\x1b[?2004h\x1b[>1u\x1b[>4;1m";
const LEAVE: &str = "\x1b[>4;0m\x1b[<u\x1b[?2004l\x1b[?25h";
/// How long an ESC byte may be the start of a sequence rather than the Escape key.
const ESCAPE_DELAY: Duration = Duration::from_millis(30);

/// Set while another program uses the terminal, so that its input is not taken away.
static PAUSED: AtomicBool = AtomicBool::new(false);

/// Waits a moment for input on stdin.
fn input_ready() -> bool {
    let mut stdin = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
    // SAFETY: `stdin` is one valid pollfd, as the count says.
    unsafe { libc::poll(&mut stdin, 1, 50) > 0 }
}

/// Puts the terminal into raw mode until dropped.
pub struct Terminal {
    active: bool,
}

impl Terminal {
    pub fn is_available() -> bool {
        io::stdin().is_terminal() && io::stdout().is_terminal()
    }

    pub fn enter() -> io::Result<Self> {
        let mut terminal = Self { active: false };
        terminal.resume()?;
        Ok(terminal)
    }

    /// Gives the terminal back, for example to run an editor.
    pub fn suspend(&mut self) -> io::Result<()> {
        if std::mem::replace(&mut self.active, false) {
            PAUSED.store(true, Ordering::SeqCst);
            io::stdout().write_all(LEAVE.as_bytes())?;
            io::stdout().flush()?;
            crossterm::terminal::disable_raw_mode()?;
        }
        Ok(())
    }

    pub fn resume(&mut self) -> io::Result<()> {
        if !std::mem::replace(&mut self.active, true) {
            crossterm::terminal::enable_raw_mode()?;
            io::stdout().write_all(ENTER.as_bytes())?;
            io::stdout().flush()?;
            PAUSED.store(false, Ordering::SeqCst);
        }
        Ok(())
    }

    /// Columns and rows.
    pub fn size() -> (usize, usize) {
        let (width, height) = crossterm::terminal::size().unwrap_or((80, 24));
        (usize::from(width).max(20), usize::from(height).max(5))
    }

    /// Calls `deliver` for every key and paste. Stops when `deliver` returns false.
    pub fn read_input(mut deliver: impl FnMut(Input) -> bool + Send + 'static) {
        let (sender, receiver) = mpsc::channel::<Vec<u8>>();
        std::thread::spawn(move || {
            let mut buffer = [0; 4096];
            // SAFETY: 0 is stdin, and `ManuallyDrop` keeps it open. The buffer that `io::stdin` has
            // would hide input from `poll`.
            let mut stdin = ManuallyDrop::new(unsafe { File::from_raw_fd(0) });
            loop {
                if PAUSED.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                if !input_ready() || PAUSED.load(Ordering::SeqCst) {
                    continue;
                }
                let Ok(count @ 1..) = stdin.read(&mut buffer) else { break };
                if sender.send(buffer[..count].to_vec()).is_err() {
                    break;
                }
            }
        });
        std::thread::spawn(move || {
            let mut parser = InputParser::default();
            loop {
                let inputs = if parser.is_waiting() {
                    match receiver.recv_timeout(ESCAPE_DELAY) {
                        Ok(bytes) => parser.push(&bytes),
                        Err(_) => parser.flush(),
                    }
                } else {
                    let Ok(bytes) = receiver.recv() else { break };
                    parser.push(&bytes)
                };
                if !inputs.into_iter().all(&mut deliver) {
                    break;
                }
            }
        });
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = self.suspend();
    }
}
