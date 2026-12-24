//! Decoding terminal input into keys and pastes.

use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    Char(char),
    Enter,
    Tab,
    Backspace,
    Delete,
    Escape,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    Insert,
    Function(u8),
}

const NAMED: [(&str, KeyCode); 15] = [
    ("enter", KeyCode::Enter),
    ("tab", KeyCode::Tab),
    ("backspace", KeyCode::Backspace),
    ("delete", KeyCode::Delete),
    ("escape", KeyCode::Escape),
    ("up", KeyCode::Up),
    ("down", KeyCode::Down),
    ("left", KeyCode::Left),
    ("right", KeyCode::Right),
    ("home", KeyCode::Home),
    ("end", KeyCode::End),
    ("pageup", KeyCode::PageUp),
    ("pagedown", KeyCode::PageDown),
    ("insert", KeyCode::Insert),
    ("space", KeyCode::Char(' ')),
];

/// A key press. Reads and prints as `ctrl+shift+p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub code: KeyCode,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

impl Key {
    pub const fn plain(code: KeyCode) -> Self {
        Self { code, ctrl: false, alt: false, shift: false }
    }

    /// The character this key types, if it types one.
    pub fn typed(&self) -> Option<char> {
        match self.code {
            KeyCode::Char(c) if !self.ctrl && !self.alt => {
                Some(if self.shift { c.to_uppercase().next().unwrap_or(c) } else { c })
            }
            _ => None,
        }
    }

    /// `A` and shift+`a` are the same key.
    fn normalized(mut self) -> Self {
        if let KeyCode::Char(c) = self.code
            && c.is_uppercase()
        {
            self.code = KeyCode::Char(c.to_lowercase().next().unwrap_or(c));
            self.shift = true;
        }
        self
    }

    /// Modifier number as used by xterm and the kitty protocol: 1 plus a bit per modifier.
    fn with_modifiers(mut self, number: u32) -> Self {
        let bits = number.saturating_sub(1);
        self.shift |= bits & 1 != 0;
        self.alt |= bits & 2 != 0;
        self.ctrl |= bits & 4 != 0;
        self.normalized()
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (active, name) in [(self.ctrl, "ctrl+"), (self.shift, "shift+"), (self.alt, "alt+")] {
            if active {
                f.write_str(name)?;
            }
        }
        match (NAMED.iter().find(|(_, code)| *code == self.code), self.code) {
            (Some((name, _)), _) => f.write_str(name),
            (None, KeyCode::Function(number)) => write!(f, "f{number}"),
            (None, KeyCode::Char(c)) => write!(f, "{c}"),
            (None, _) => Ok(()),
        }
    }
}

impl FromStr for Key {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let invalid = || format!("\"{text}\" is not a key");
        let mut key = Key::plain(KeyCode::Escape);
        let mut rest = text;
        // The key itself may be a plus sign.
        while let Some((name, tail)) = rest.split_once('+').filter(|(_, tail)| !tail.is_empty()) {
            match name.to_lowercase().as_str() {
                "ctrl" => key.ctrl = true,
                "alt" => key.alt = true,
                "shift" => key.shift = true,
                _ => return Err(invalid()),
            }
            rest = tail;
        }
        let name = rest.to_lowercase();
        key.code = if let Some((_, code)) = NAMED.iter().find(|(known, _)| *known == name) {
            *code
        } else if let Some(number) = name.strip_prefix('f').and_then(|digits| digits.parse().ok()) {
            KeyCode::Function(number)
        } else {
            let mut chars = rest.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => KeyCode::Char(c),
                _ => return Err(invalid()),
            }
        };
        Ok(key.normalized())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    Key(Key),
    Paste(String),
}

const PASTE_START: &[u8] = b"\x1b[200~";
const PASTE_END: &[u8] = b"\x1b[201~";

/// Splits raw bytes into inputs. Sequences may arrive in several reads.
#[derive(Default)]
pub struct InputParser {
    pending: Vec<u8>,
}

enum Step {
    /// Consumed this many bytes.
    Done(usize, Option<Input>),
    NeedMore,
}

impl InputParser {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Input> {
        self.pending.extend_from_slice(bytes);
        let mut inputs = Vec::new();
        while !self.pending.is_empty() {
            match step(&self.pending) {
                Step::Done(length, input) => {
                    self.pending.drain(..length);
                    inputs.extend(input);
                }
                Step::NeedMore => break,
            }
        }
        inputs
    }

    /// Whether bytes are held back that might be the start of something longer.
    pub fn is_waiting(&self) -> bool {
        !self.pending.is_empty() && !self.pending.starts_with(PASTE_START)
    }

    /// Call when nothing followed for a moment: a lone ESC byte is then the Escape key.
    pub fn flush(&mut self) -> Vec<Input> {
        if !self.is_waiting() {
            return Vec::new();
        }
        let pending = std::mem::take(&mut self.pending);
        if pending[0] != 0x1b {
            return Vec::new();
        }
        let mut inputs = vec![Input::Key(Key::plain(KeyCode::Escape))];
        if pending.len() > 1 {
            // Something like ESC [ that never became a sequence: Alt plus the character.
            inputs = vec![Input::Key(Key { alt: true, ..Key::plain(KeyCode::Char(pending[1] as char)) })];
        }
        inputs
    }
}

fn step(bytes: &[u8]) -> Step {
    let key = |length, key: Key| Step::Done(length, Some(Input::Key(key)));
    match bytes[0] {
        0x1b => escape(bytes),
        b'\r' => key(1, Key::plain(KeyCode::Enter)),
        b'\t' => key(1, Key::plain(KeyCode::Tab)),
        0x7f | 0x08 => key(1, Key::plain(KeyCode::Backspace)),
        0 => key(1, Key { ctrl: true, ..Key::plain(KeyCode::Char(' ')) }),
        byte @ 1..=26 => key(1, Key { ctrl: true, ..Key::plain(KeyCode::Char((byte + b'a' - 1) as char)) }),
        // Ctrl with \ ] ^ and -.
        byte @ 28..=31 => {
            let c = b"\\]^-"[byte as usize - 28];
            key(1, Key { ctrl: true, ..Key::plain(KeyCode::Char(c as char)) })
        }
        first => {
            let length = match first {
                0xc0..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf7 => 4,
                _ => 1,
            };
            if bytes.len() < length {
                return Step::NeedMore;
            }
            match std::str::from_utf8(&bytes[..length]).ok().and_then(|text| text.chars().next()) {
                Some(c) => key(length, Key::plain(KeyCode::Char(c)).normalized()),
                None => Step::Done(1, None),
            }
        }
    }
}

fn escape(bytes: &[u8]) -> Step {
    match bytes.get(1) {
        None => Step::NeedMore,
        Some(b'[') => csi(bytes),
        Some(b'O') => match bytes.get(2) {
            None => Step::NeedMore,
            Some(&letter) => Step::Done(3, letter_key(letter).map(|code| Input::Key(Key::plain(code)))),
        },
        // Replies from the terminal (OSC, DCS, APC) end with BEL or ESC \.
        Some(b']' | b'P' | b'_') if bytes.len() > 2 => {
            let end = bytes.iter().position(|&byte| byte == 7).map(|index| index + 1);
            let end = end.or_else(|| find(bytes, b"\x1b\\").map(|index| index + 2));
            end.map_or(Step::NeedMore, |length| Step::Done(length, None))
        }
        // Two escapes: the first is a key of its own.
        Some(0x1b) => Step::Done(1, Some(Input::Key(Key::plain(KeyCode::Escape)))),
        Some(_) => match step(&bytes[1..]) {
            Step::Done(length, Some(Input::Key(key))) => {
                Step::Done(length + 1, Some(Input::Key(Key { alt: true, ..key })))
            }
            Step::Done(length, other) => Step::Done(length + 1, other),
            Step::NeedMore => Step::NeedMore,
        },
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn csi(bytes: &[u8]) -> Step {
    if bytes.starts_with(PASTE_START) {
        return match find(bytes, PASTE_END) {
            Some(end) => {
                let text = String::from_utf8_lossy(&bytes[PASTE_START.len()..end]);
                let text = text.replace("\r\n", "\n").replace('\r', "\n");
                Step::Done(end + PASTE_END.len(), Some(Input::Paste(text)))
            }
            None => Step::NeedMore,
        };
    }
    let Some(length) = bytes[2..].iter().position(|byte| (0x40..=0x7e).contains(byte)) else {
        return Step::NeedMore;
    };
    let end = length + 2;
    let parameters = std::str::from_utf8(&bytes[2..end]).unwrap_or("");
    let numbers: Vec<Vec<u32>> = parameters
        .split(';')
        .map(|group| group.split(':').map(|number| number.parse().unwrap_or(0)).collect())
        .collect();
    let number = |index: usize| numbers.get(index).map_or(0, |group| group[0]);
    let key = match bytes[end] {
        b'u' => {
            // The kitty protocol also reports releases, as event type 3.
            let released = numbers.get(1).and_then(|group| group.get(1)) == Some(&3);
            code_key(number(0)).filter(|_| !released).map(|code| Key::plain(code).with_modifiers(number(1)))
        }
        b'~' if number(0) == 27 => code_key(number(2)).map(|code| Key::plain(code).with_modifiers(number(1))),
        b'~' => tilde_key(number(0)).map(|code| Key::plain(code).with_modifiers(number(1))),
        b'Z' => Some(Key { shift: true, ..Key::plain(KeyCode::Tab) }),
        letter => letter_key(letter).map(|code| Key::plain(code).with_modifiers(number(1))),
    };
    Step::Done(end + 1, key.map(Input::Key))
}

fn letter_key(letter: u8) -> Option<KeyCode> {
    Some(match letter {
        b'A' => KeyCode::Up,
        b'B' => KeyCode::Down,
        b'C' => KeyCode::Right,
        b'D' => KeyCode::Left,
        b'H' => KeyCode::Home,
        b'F' => KeyCode::End,
        b'M' => KeyCode::Enter,
        b'P'..=b'S' => KeyCode::Function(letter - b'P' + 1),
        _ => return None,
    })
}

fn tilde_key(number: u32) -> Option<KeyCode> {
    Some(match number {
        1 | 7 => KeyCode::Home,
        2 => KeyCode::Insert,
        3 => KeyCode::Delete,
        4 | 8 => KeyCode::End,
        5 => KeyCode::PageUp,
        6 => KeyCode::PageDown,
        11..=15 => KeyCode::Function(number as u8 - 10),
        17..=21 => KeyCode::Function(number as u8 - 11),
        23 | 24 => KeyCode::Function(number as u8 - 12),
        _ => return None,
    })
}

fn code_key(code: u32) -> Option<KeyCode> {
    Some(match code {
        9 => KeyCode::Tab,
        13 | 57414 => KeyCode::Enter,
        27 => KeyCode::Escape,
        8 | 127 => KeyCode::Backspace,
        // Modifier keys pressed on their own live in the private use area.
        57344..=63743 => return None,
        other => KeyCode::Char(char::from_u32(other).filter(|c| !c.is_control())?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8]) -> Vec<String> {
        let mut parser = InputParser::default();
        let mut inputs = parser.push(bytes);
        inputs.extend(parser.flush());
        inputs
            .into_iter()
            .map(|input| match input {
                Input::Key(key) => key.to_string(),
                Input::Paste(text) => format!("paste {text:?}"),
            })
            .collect()
    }

    #[test]
    fn reads_legacy_and_modern_encodings() {
        for (bytes, expected) in [
            (&b"a"[..], "a"),
            (b"A", "shift+a"),
            (b"\x03", "ctrl+c"),
            (b"\x1f", "ctrl+-"),
            (b"\x1b", "escape"),
            (b"\x1b\r", "alt+enter"),
            (b"\x1bb", "alt+b"),
            (b"\x1b[A", "up"),
            (b"\x1bOH", "home"),
            (b"\x1b[1;5D", "ctrl+left"),
            (b"\x1b[3~", "delete"),
            (b"\x1b[Z", "shift+tab"),
            (b"\x1b[13;2u", "shift+enter"),
            (b"\x1b[27;2;13~", "shift+enter"),
            (b"\x1b[112;6u", "ctrl+shift+p"),
            (b"\x1b[27u", "escape"),
            ("é".as_bytes(), "é"),
        ] {
            assert_eq!(parse(bytes), [expected], "{bytes:?}");
        }
        assert!(parse(b"\x1b[97;1:3u").is_empty(), "key releases are ignored");
        assert!(parse(b"\x1b]11;rgb:0/0/0\x07").is_empty(), "terminal replies are ignored");
    }

    #[test]
    fn survives_input_split_at_any_byte() {
        let input = "x\x1b[200~a\r\nb\x1b[Ac\x1b[201~\x1b[1;5Cé".as_bytes();
        for cut in 1..input.len() {
            let mut parser = InputParser::default();
            let mut inputs = parser.push(&input[..cut]);
            inputs.extend(parser.push(&input[cut..]));
            let expected = [
                Input::Key("x".parse().unwrap()),
                Input::Paste("a\nb\x1b[Ac".into()),
                Input::Key("ctrl+right".parse().unwrap()),
                Input::Key("é".parse().unwrap()),
            ];
            assert_eq!(inputs, expected, "cut at {cut}");
        }
    }

    #[test]
    fn key_names_round_trip() {
        for name in ["ctrl+shift+p", "alt+enter", "f5", "ctrl+-", "space", "pageup", "+", "ctrl++"] {
            assert_eq!(name.parse::<Key>().unwrap().to_string(), name);
        }
        assert_eq!("pageUp".parse::<Key>().unwrap().code, KeyCode::PageUp);
        assert!("hyper+x".parse::<Key>().is_err());
    }
}
