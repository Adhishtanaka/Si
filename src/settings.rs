//! Where Dex keeps its files, the settings in `.env`, and the window that changes them.

use crate::brain::HTTP;
use crate::memory::private_file;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::*;
use objc2_core_foundation::CGPoint;
use objc2_foundation::*;
use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

/// The `Contents` folder when Dex runs as Dexter.app.
static BUNDLE: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    let program = std::env::current_exe().ok()?.canonicalize().ok()?;
    let contents = program.parent().filter(|p| p.ends_with("Contents/MacOS"))?.parent()?;
    Some(contents.into())
});

/// The settings, the memory and the log. The app has its own folder; otherwise it is where Dex is started.
static HOME: LazyLock<PathBuf> = LazyLock::new(|| match (&*BUNDLE, std::env::var("HOME")) {
    (Some(_), Ok(home)) => {
        let dir = Path::new(&home).join("Library/Application Support/Dexter");
        use std::os::unix::fs::DirBuilderExt;
        if let Err(e) = std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir) {
            eprintln!("Could not make {}: {e}", dir.display());
        }
        dir
    }
    _ => ".".into(),
});

pub fn home() -> &'static Path {
    &HOME
}

/// macOS ties a permission to one build. After an update the old entry still looks turned on but
/// counts for nothing, so the app clears its own entry, and macOS asks again.
pub fn forget_old_access() {
    if BUNDLE.is_some() {
        for what in ["Accessibility", "ScreenCapture"] {
            let _ = std::process::Command::new("/usr/bin/tccutil").args(["reset", what, "io.github.adhishtanaka.dexter"]).output();
        }
    }
}

pub fn models() -> String {
    BUNDLE.as_ref().map_or("models".into(), |b| b.join("Resources/models").display().to_string())
}

/// The environment first, then `.env`.
pub fn get(name: &str) -> Option<String> {
    let file = std::fs::read_to_string(HOME.join(".env")).unwrap_or_default();
    std::env::var(name).ok().or_else(|| read_env(&file, name)).filter(|v| !v.is_empty())
}

fn read_env(file: &str, name: &str) -> Option<String> {
    file.lines().find_map(|l| {
        let (k, v) = l.trim().split_once('=')?;
        (k.trim() == name).then(|| v.trim().trim_matches(['"', '\'']).to_string())
    })
}

/// Changes one value and leaves all other lines, also comments, as they are.
fn write_env(file: &str, name: &str, value: &str) -> String {
    let value: String = value.chars().filter(|c| !c.is_control()).collect();
    let new = format!("{name}={}", value.trim());
    let mut found = false;
    let mut lines: Vec<&str> = Vec::new();
    for line in file.lines() {
        if line.split_once('=').is_some_and(|(k, _)| k.trim() == name) {
            if !std::mem::replace(&mut found, true) {
                lines.push(&new);
            }
        } else {
            lines.push(line);
        }
    }
    if !found {
        lines.push(&new);
    }
    lines.join("\n") + "\n"
}

fn save(values: &[(&str, String)]) -> std::io::Result<()> {
    let path = HOME.join(".env");
    let old = match std::fs::read_to_string(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e), // or the rest would be lost
        old => old.unwrap_or_default(),
    };
    let text = values.iter().fold(old, |file, (name, value)| write_env(&file, name, value));
    // In one go, so that a crash can't leave half of it.
    let new = HOME.join(".env.new");
    private_file(&new, true)?.write_all(text.as_bytes())?;
    std::fs::rename(new, path)
}

/// Why an address can't be used. A key must not travel in the open.
fn address_problem(url: &str) -> Option<&'static str> {
    let host = |rest: &str| rest.split(['/', ':', '?', '#']).next().unwrap_or("").to_string();
    if let Some(rest) = url.strip_prefix("https://") {
        return (host(rest).is_empty() || rest.contains(['@', ' '])).then_some("That address is not complete.");
    }
    match url.strip_prefix("http://") {
        Some(rest) if ["localhost", "127.0.0.1"].contains(&host(rest).as_str()) && !rest.contains(['@', ' ']) => None,
        _ => Some("Addresses must start with https://"),
    }
}

// ---- The window ----------------------------------------------------------

struct Field {
    name: &'static str,
    label: &'static str,
    hint: &'static str,
    /// Shown when nothing is set yet.
    start: &'static str,
    secret: bool,
}

const FIELDS: [Field; 6] = [
    Field { name: "DEX_BASE_URL", label: "Address", hint: "https://…", start: "https://api.deepseek.com", secret: false },
    Field { name: "DEX_MODEL", label: "Model", hint: "Name of the model", start: "deepseek-flash", secret: false },
    Field { name: "DEX_API_KEY", label: "API key", hint: "Paste your key", start: "", secret: true },
    Field { name: "DEX_EXTRA", label: "Extra options", hint: "JSON, can stay empty", start: r#"{"thinking":{"type":"disabled"}}"#, secret: false },
    Field { name: "DEX_ASR_URL", label: "Address", hint: "https://…", start: "https://api.deepseek.com/v1/tools/asr", secret: false },
    Field { name: "DEX_ASR_KEY", label: "API key", hint: "Empty: the same key as above", start: "", secret: true },
];

const WIDTH: f64 = 520.0;
const HEIGHT: f64 = 430.0;

thread_local! {
    static WINDOW: RefCell<Option<Window>> = const { RefCell::new(None) };
}

struct Window {
    window: Retained<NSWindow>,
    fields: Vec<Retained<NSTextField>>,
    status: Retained<NSTextField>,
    access: Vec<Retained<NSButton>>,
    _handler: Retained<Handler>,
}

/// What macOS must allow, and its page in System Settings.
const ACCESS: [(&str, &str); 3] = [("Accessibility", "Accessibility"), ("Microphone", "Microphone"), ("Screen Recording", "ScreenCapture")];

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct Handler;

    impl Handler {
        #[unsafe(method(save:))]
        fn save(&self, _: Option<&AnyObject>) {
            WINDOW.with_borrow(|w| w.iter().for_each(Window::save));
        }
        #[unsafe(method(allow:))]
        fn allow(&self, sender: &NSButton) {
            if let Some((_, page)) = ACCESS.get(sender.tag() as usize) {
                let url = format!("x-apple.systempreferences:com.apple.preference.security?Privacy_{page}");
                let _ = std::process::Command::new("/usr/bin/open").arg(url).spawn();
            }
        }
    }
);

/// Opens the window, from any thread.
pub fn open() {
    DispatchQueue::main().exec_async(|| {
        let mtm = MainThreadMarker::new().expect("on the main queue");
        WINDOW.with_borrow_mut(|w| {
            let w = w.get_or_insert_with(|| Window::new(mtm));
            if !w.window.isVisible() {
                w.fill();
                w.window.center();
            }
            w.window.makeKeyAndOrderFront(None);
        });
        #[allow(deprecated)] // the newer call may leave the window behind the app in front
        NSApplication::sharedApplication(mtm).activateIgnoringOtherApps(true);
    });
}

/// Whether the window lies at this place, measured from the top left: Dex must never click in it.
pub fn is_at(at: CGPoint) -> bool {
    let mut covered = false;
    DispatchQueue::main().exec_sync(|| {
        let mtm = MainThreadMarker::new().expect("on the main queue");
        let height = NSScreen::screens(mtm).firstObject().map_or(0.0, |s| s.frame().size.height);
        covered = WINDOW.with_borrow(|w| w.as_ref().is_some_and(|w| {
            let f = w.window.frame();
            let y = height - at.y;
            w.window.isVisible() && (f.origin.x..=f.origin.x + f.size.width).contains(&at.x) && (f.origin.y..=f.origin.y + f.size.height).contains(&y)
        }));
    });
    covered
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(w, h))
}

impl Window {
    fn new(mtm: MainThreadMarker) -> Self {
        let handler: Retained<Handler> = unsafe { msg_send![super(Handler::alloc(mtm).set_ivars(())), init] };
        let target: &AnyObject = &handler;
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm), rect(0.0, 0.0, WIDTH, HEIGHT), NSWindowStyleMask::Titled | NSWindowStyleMask::Closable, NSBackingStoreType::Buffered, false,
            )
        };
        window.setTitle(ns_string!("Dexter Settings"));
        unsafe { window.setReleasedWhenClosed(false) };
        window.setSharingType(NSWindowSharingType::None); // it has the keys
        let content = NSView::new(mtm);
        window.setContentView(Some(&content));

        let text = |words: &str, frame: NSRect| {
            let label = NSTextField::labelWithString(&NSString::from_str(words), mtm);
            label.setFrame(frame);
            content.addSubview(&label);
            label
        };
        let heading = |words: &str, y: f64| {
            text(words, rect(24.0, y, WIDTH - 48.0, 20.0)).setFont(Some(&NSFont::boldSystemFontOfSize(13.0)));
        };
        heading("Language model: decides what Dex does", HEIGHT - 40.0);
        heading("Speech to text: understands what you say", HEIGHT - 206.0);
        heading("Permissions", HEIGHT - 304.0);
        let fields = FIELDS.iter().enumerate().map(|(i, f)| {
            let y = HEIGHT - 72.0 - 32.0 * i as f64 - if i > 3 { 38.0 } else { 0.0 };
            let label = text(f.label, rect(24.0, y + 2.0, 100.0, 18.0));
            label.setAlignment(NSTextAlignment::Right);
            let field: Retained<NSTextField> = if f.secret { Retained::into_super(NSSecureTextField::new(mtm)) } else { NSTextField::new(mtm) };
            field.setFrame(rect(134.0, y, WIDTH - 158.0, 24.0));
            field.setPlaceholderString(Some(&NSString::from_str(f.hint)));
            field.setUsesSingleLineMode(true);
            field.setAccessibilityLabel(Some(&NSString::from_str(f.label)));
            content.addSubview(&field);
            field
        }).collect();
        let button = |title: &str, action, frame: NSRect| {
            let button = unsafe { NSButton::buttonWithTitle_target_action(&NSString::from_str(title), Some(target), Some(action), mtm) };
            button.setFrame(frame);
            content.addSubview(&button);
            button
        };
        let access = (0..ACCESS.len()).map(|i| {
            let button = button("", sel!(allow:), rect(24.0 + 161.0 * i as f64, HEIGHT - 340.0, 150.0, 28.0));
            button.setTag(i as isize);
            button
        }).collect();
        let status = text("", rect(24.0, 16.0, WIDTH - 150.0, 34.0));
        status.setTextColor(Some(&NSColor::secondaryLabelColor()));
        status.setMaximumNumberOfLines(2);
        button("Save", sel!(save:), rect(WIDTH - 114.0, 24.0, 90.0, 30.0)).setKeyEquivalent(ns_string!("\r"));
        Self { window, fields, status, access, _handler: handler }
    }

    fn fill(&self) {
        for (field, f) in self.fields.iter().zip(&FIELDS) {
            // Defaults only for a fresh start: later, an empty value was meant.
            let value = get(f.name).unwrap_or_else(|| if get("DEX_BASE_URL").is_none() { f.start.into() } else { String::new() });
            field.setStringValue(&NSString::from_str(&value));
        }
        for ((button, (name, _)), ok) in self.access.iter().zip(ACCESS).zip([crate::mac::trusted(false), crate::voice::mic_allowed() == Some(true), crate::mac::may_see()]) {
            button.setTitle(&NSString::from_str(&if ok { format!("✓ {name}") } else { format!("Allow {name}…") }));
        }
        self.say("Your keys stay in a file on this Mac that only you can read.");
    }

    fn say(&self, words: &str) {
        self.status.setStringValue(&NSString::from_str(words));
    }

    fn save(&self) {
        let values: Vec<(&str, String)> = self.fields.iter().zip(&FIELDS).map(|(field, f)| (f.name, field.stringValue().to_string().trim().to_string())).collect();
        let value = |name| values.iter().find(|(n, _)| *n == name).map_or("", |(_, v)| v.as_str());
        for name in ["DEX_BASE_URL", "DEX_ASR_URL"] {
            if let Some(problem) = address_problem(value(name)) {
                return self.say(problem);
            }
        }
        let extra = value("DEX_EXTRA");
        if !extra.is_empty() && serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(extra).is_err() {
            return self.say("Extra options must be a JSON object, or empty.");
        }
        if let Err(e) = save(&values) {
            return self.say(&format!("Could not save: {e}"));
        }
        self.say("Saved. Checking the language model…");
        let (url, model, key) = (value("DEX_BASE_URL").to_string(), value("DEX_MODEL").to_string(), value("DEX_API_KEY").to_string());
        std::thread::spawn(move || {
            let result = check(&url, &model, &key);
            DispatchQueue::main().exec_async(move || WINDOW.with_borrow(|w| w.iter().for_each(|w| w.say(&result))));
        });
    }
}

/// Asks the service for its list of models: free, and shows a wrong address, key or name.
fn check(url: &str, model: &str, key: &str) -> String {
    let answer = HTTP.get(format!("{}/models", url.trim_end_matches('/'))).config().timeout_global(Some(Duration::from_secs(10))).build().header("Authorization", format!("Bearer {key}")).call();
    let mut answer = match answer {
        Ok(answer) => answer,
        Err(_) => return "Saved, but the language model can't be reached. Check the address.".into(),
    };
    match answer.status().as_u16() {
        200 => {}
        401 | 403 => return "Saved, but the service refused the API key.".into(),
        _ => return "Saved. This service has no list of models, so I can't check the name.".into(),
    }
    let list: serde_json::Value = answer.body_mut().read_to_string().ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let names: Vec<&str> = list["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str()).collect();
    if names.is_empty() || names.contains(&model) {
        "Saved. The key works, and Dex uses it from now on.".into()
    } else {
        format!("Saved, but there is no model “{model}”. Try: {}", names[..names.len().min(3)].join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_file() {
        let file = "# DEX_MODEL=no\nDEX_MODEL = \"a=b\"\nDEX_API_KEY=\n";
        assert_eq!(read_env(file, "DEX_MODEL").as_deref(), Some("a=b"));
        assert_eq!(read_env(file, "DEX_API_KEY").as_deref(), Some(""));
        assert_eq!(read_env(file, "DEX_WAKE"), None);
    }

    #[test]
    fn a_change_keeps_the_other_lines() {
        let file = "# Mine\nDEX_MODEL = old\nOTHER=1\nDEX_MODEL=twice\n";
        assert_eq!(write_env(file, "DEX_MODEL", " new\nOTHER=2 "), "# Mine\nDEX_MODEL=newOTHER=2\nOTHER=1\n");
        assert_eq!(write_env("", "DEX_API_KEY", "k"), "DEX_API_KEY=k\n");
        assert_eq!(read_env(&write_env("# DEX_MODEL=x", "DEX_MODEL", "y"), "DEX_MODEL").as_deref(), Some("y"));
    }

    #[test]
    fn a_key_never_travels_in_the_open() {
        for good in ["https://api.deepseek.com/v1", "http://localhost:1234/v1", "http://127.0.0.1:8080"] {
            assert_eq!(address_problem(good), None, "{good}");
        }
        for bad in ["", "https://", "http://api.deepseek.com", "http://localhost.evil.example", "http://localhost@evil.example", "https://a@evil.example", "api.deepseek.com"] {
            assert!(address_problem(bad).is_some(), "{bad}");
        }
    }
}
