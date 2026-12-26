//! Hides private details from the language model: it sees "[EMAIL_1]", and the
//! real value comes back only on this Mac.

use regex::Regex;
use std::sync::LazyLock;

/// What to look for, in this order: later patterns must not cut up earlier finds.
/// The hidden part is the group "v" when there is one, else the whole match.
static PATTERNS: LazyLock<Vec<(&str, Regex)>> = LazyLock::new(|| {
    [
        ("KEY", r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\z)"),
        ("KEY", concat!(
            r"\b(?:(?:sk|pk|rk)[-_][\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}|hf_\w{20,}|npm_\w{20,}",
            r"|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|xox[a-z]-[\w-]{10,}|eyJ[\w-]{8,}\.[\w-]{8,}(?:\.[\w-]+)?)"
        )),
        ("KEY", r"(?i)\bbearer\s+(?P<v>[\w.~+/-]{16,}=*)"),
        ("EMAIL", r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+"),
        // `password: x`, `API_KEY=x`, and a field on screen: `"PIN" value="x"`.
        ("SECRET", concat!(
            r#"(?i)(?:password|passcode|passphrase|\bpin|\bpin code|\botp|\bcvv|\bcvc|api[ _-]?key|secret|token|(?:verification|security|login) code)"#,
            r#"["']?(?:\s*[:=]\s*|\s+value=)["']?(?P<v>[^\s"'\[\]]{3,})"#
        )),
        // Said aloud: "my password is hunter2". Needs a digit, or "the password is wrong" would match.
        ("SECRET", r"(?i)\b(?:(?:password|passcode|pin|otp)(?:\s+is)?|code\s+is)\s+(?P<v>[^\s\d\[\]]*\d(?:[^\s\[\]]*[^\s\[\].,!?])?)"),
        ("CARD", r"\b\d(?:[ -]?\d){12,18}\b"),
        ("PHONE", r"(?:\+|\b00)\d(?:[ ().-]{0,2}\d){6,14}\b"),
        ("PHONE", r"\(\d{2,4}\) ?\d{3,4}[ -]?\d{3,4}\b"),
        ("PHONE", r"\b\d{3}([ .-])\d{3}[ .-]\d{4}\b"),
        ("PHONE", r"\b0\d{1,3}[ -]?\d{3}[ -]?\d{3,4}\b"),
    ]
    .map(|(kind, pattern)| (kind, Regex::new(pattern).unwrap()))
    .into()
});

/// The details hidden during one task. The same value always gets the same label.
#[derive(Default)]
pub struct Private {
    found: Vec<(String, String)>,
}

impl Private {
    pub fn hide(&mut self, text: &str) -> String {
        let mut text = text.to_string();
        for (kind, pattern) in PATTERNS.iter() {
            let mut out = String::new();
            let mut done = 0;
            for found in pattern.captures_iter(&text) {
                let value = found.name("v").unwrap_or_else(|| found.get(0).unwrap());
                if *kind == "CARD" && !is_card(value.as_str()) {
                    continue;
                }
                out += &text[done..value.start()];
                out += &self.label(kind, value.as_str());
                done = value.end();
            }
            if done > 0 {
                out += &text[done..];
                text = out;
            }
        }
        text
    }

    /// Also hides values known from elsewhere, for example a password without the word before it.
    pub fn hide_known(&mut self, text: &str) -> String {
        let mut known: Vec<_> = self.found.iter().filter(|(_, value)| value.chars().count() > 3).collect();
        known.sort_by_key(|(_, value)| std::cmp::Reverse(value.len()));
        let text = known.into_iter().fold(text.to_string(), |text, (label, value)| text.replace(value.as_str(), label));
        self.hide(&text)
    }

    fn label(&mut self, kind: &str, value: &str) -> String {
        if let Some((label, _)) = self.found.iter().find(|(_, v)| v == value) {
            return label.clone();
        }
        let number = self.found.iter().filter(|(l, _)| l[1..].starts_with(kind)).count() + 1;
        let label = format!("[{kind}_{number}]");
        self.found.push((label.clone(), value.into()));
        label
    }

    pub fn restore(&self, text: &str) -> String {
        self.found.iter().fold(text.to_string(), |text, (label, value)| text.replace(label, value))
    }

    pub fn count(&self) -> usize {
        self.found.len()
    }

    /// The text has a private detail, by its label or its value, that is not in the user's own words.
    pub fn not_said(&self, text: &str, said: &str) -> bool {
        self.found.iter().any(|(label, value)| (text.contains(label) || holds(text, value)) && !was_said(value, said))
    }

    /// The same for what must never be typed anywhere, and only by its label.
    pub fn secret_not_said(&self, text: &str, said: &str) -> bool {
        let secret = |label: &str| ["[KEY", "[SECRET", "[CARD"].iter().any(|k| label.starts_with(k));
        self.found.iter().any(|(label, value)| secret(label) && text.contains(label) && !was_said(value, said))
    }
}

/// Phone and card numbers may be written with other signs in between.
fn holds(text: &str, value: &str) -> bool {
    let digits = |t: &str| t.chars().filter(char::is_ascii_digit).collect::<String>();
    let number = digits(value);
    text.contains(value) || (number.len() > 6 && digits(text).contains(&number))
}

/// Also "ann at example dot com".
fn was_said(value: &str, said: &str) -> bool {
    let (value, said) = (value.to_lowercase(), said.to_lowercase());
    holds(&said, &value) || holds(&said.replace(" at ", "@").replace(" dot ", "."), &value)
}

/// The Luhn check digit, which tells card numbers from other long numbers.
fn is_card(text: &str) -> bool {
    let sum: u32 = text
        .bytes()
        .filter(u8::is_ascii_digit)
        .rev()
        .enumerate()
        .map(|(i, b)| {
            let n = u32::from(b - b'0') * if i % 2 == 1 { 2 } else { 1 };
            n / 10 + n % 10
        })
        .sum();
    sum % 10 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hides_and_restores() {
        for (text, hidden) in [
            ("Write to ann.lee+x@mail.example.com, ok", "Write to [EMAIL_1], ok"),
            ("a@b.co and c@d.co and a@b.co", "[EMAIL_1] and [EMAIL_2] and [EMAIL_1]"),
            ("Card 4242 4242 4242 4242.", "Card [CARD_1]."),
            ("Call +94 77 123 4567 or 077-123-4567 or (555) 123-4567 or 555.123.4567", "Call [PHONE_1] or [PHONE_3] or [PHONE_2] or [PHONE_4]"),
            ("0771234567", "[PHONE_1]"),
            ("key sk-abcdefghijklmnop1234 x", "key [KEY_1] x"),
            ("Authorization: Bearer abcdefghijklmnop.qrst==", "Authorization: Bearer [KEY_1]"),
            ("API_KEY=\"sk-abcdefghijklmnop1234\"", "API_KEY=\"[KEY_1]\""),
            ("-----BEGIN RSA PRIVATE KEY-----\nabc\ncut off", "[KEY_1]"),
            ("Password: hunter2, PIN: 1234", "Password: [SECRET_1] PIN: [SECRET_2]"),
            ("[3] TextField \"PIN\" value=\"9876\" (focused)", "[3] TextField \"PIN\" value=\"[SECRET_1]\" (focused)"),
            ("my password is hunter2.", "my password is [SECRET_1]."),
            ("the pin is 4821", "the pin is [SECRET_1]"),
        ] {
            let mut private = Private::default();
            assert_eq!(private.hide(text), hidden, "{text}");
            assert_eq!(private.restore(hidden), text);
            assert_eq!(private.hide(hidden), hidden, "labels stay as they are");
        }
    }

    #[test]
    fn leaves_other_text_alone() {
        for text in [
            "On 2026-12-25 at 12:45, 25/12/2026", "$1,250.50 or 1 000 000", "version 27.2.1, 192.168.1.10",
            "order 1234567890123456", "Ann Lee, 42 High Street", "the password is wrong", "error code 404", "git log 8f3a9c1d2e",
            "[12] Button \"Send\"", "ISBN 978-3-16-148410-0", "Forgot password?", "1920 x 1080", "Page 100 200 of 3000",
        ] {
            assert_eq!(Private::default().hide(text), text);
        }
    }

    #[test]
    fn knows_what_is_secret() {
        let mut private = Private::default();
        private.hide("a@b.co 4242424242424242");
        assert!(private.not_said("to [EMAIL_1]", "") && !private.not_said("to [EMAIL_2]", ""));
        assert!(private.secret_not_said("[CARD_1]", "") && !private.secret_not_said("[EMAIL_1]", ""));
        assert_eq!(private.count(), 2);
    }
}
