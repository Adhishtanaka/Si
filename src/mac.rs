//! Reads the front window through the accessibility tree and acts in it.

use objc2_application_services::{
    AXCopyMultipleAttributeOptions, AXError, AXIsProcessTrustedWithOptions, AXUIElement, AXValue,
    AXValueType, kAXTrustedCheckOptionPrompt,
};
use objc2_core_foundation::*;
use objc2_core_graphics::*;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::process::Command;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

const MAX_ELEMENTS: usize = 250;
const MAX_DEPTH: usize = 60;
const MAX_SELECTED: usize = 4000;
/// A hung app must not hang Si.
const AX_TIMEOUT: f32 = 0.25;
const WALK_BUDGET: Duration = Duration::from_millis(2000);

#[derive(Clone, Default)]
pub struct Element {
    pub role: String,
    pub label: String,
    pub value: String,
    pub enabled: bool,
    pub focused: bool,
    /// A password field. Its value is never kept.
    pub secure: bool,
    /// A search or address field, where Return only searches.
    pub search: bool,
    /// Part of a web page.
    pub web: bool,
    pub ax: Option<CFRetained<AXUIElement>>,
}

#[derive(Clone, Default)]
pub struct Screen {
    pub app: String,
    pub bundle: String,
    pub pid: i32,
    pub title: String,
    /// The server of a web page, such as "play2048.co".
    pub site: String,
    /// A dialog or sheet is open.
    pub dialog: bool,
    /// The window has more than was read, so a password field may be missing.
    pub cut: bool,
    /// A web page is still arriving.
    pub loading: bool,
    /// The text the user has highlighted.
    pub selected: String,
    pub elements: Vec<Element>,
    pub window: CGRect,
}

impl Screen {
    /// Only what is in front and highlighted, for requests that are not about the screen.
    pub fn brief(&self) -> String {
        let mut out = format!("App: {}\nWindow: {}\n", self.app, self.title);
        if !self.selected.is_empty() {
            out += &format!("Selected text: {:?}\n", tidy(&self.selected, 300));
        }
        out
    }

    pub fn describe(&self) -> String {
        let mut out = format!("App: {}\nWindow: {}\n", self.app, self.title);
        if self.dialog {
            out += "A dialog is open.\n";
        }
        if self.loading {
            out += "The page is still loading.\n";
        }
        if !self.selected.is_empty() {
            out += &format!("Selected text: {:?}\n", self.selected);
        }
        for (i, e) in self.elements.iter().enumerate() {
            out += &format!("[{i}] {} {:?}", e.role, e.label);
            if !e.value.is_empty() {
                out += &format!(" value={:?}", e.value);
            }
            if e.secure {
                out += " (password)";
            }
            if e.focused {
                out += " (focused)";
            }
            if !e.enabled {
                out += " (disabled)";
            }
            out.push('\n');
        }
        if self.elements.is_empty() {
            out += "(this app shows no readable elements)\n";
        }
        out
    }

    pub fn focused(&self) -> Option<&Element> {
        self.elements.iter().find(|e| e.focused)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Click(usize),
    Type { id: Option<usize>, text: String, replace: bool },
    Press(String),
    Scroll { down: bool },
    OpenApp(String),
    OpenUrl(String),
    Wait,
    /// Quick moves in a game or a drawing, one after the other.
    Moves(Vec<Move>),
}

/// A place in the last picture, from 0,0 at its top left to 1000,1000.
pub type Place = (u16, u16);

#[derive(Clone, Debug, PartialEq)]
pub enum Move {
    Key(String),
    Click(Place),
    Drag(Place, Place),
}

impl Move {
    /// Reads "left", "click 500 300" or "drag 100 200 100 400".
    pub fn parse(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.split(|c: char| c.is_whitespace() || c == ',').filter(|p| !p.is_empty()).collect();
        let places = || parts.iter().skip(1).map(|p| p.parse().ok().filter(|n| *n <= 1000)).collect::<Option<Vec<u16>>>();
        match (parts.first().copied().unwrap_or(""), places().as_deref()) {
            ("click", Some([x, y])) => Ok(Self::Click((*x, *y))),
            ("drag", Some([a, b, c, d])) => Ok(Self::Drag((*a, *b), (*c, *d))),
            // Only keys that write or start nothing outside a game.
            (key @ ("left" | "right" | "up" | "down"), Some([])) => Ok(Self::Key(key.into())),
            _ => Err(format!("I can't read the move {text:?}. Use an arrow such as left, click X Y, or drag X Y X Y, with numbers from 0 to 1000.")),
        }
    }
}

/// The front window as a picture.
pub struct Picture {
    /// A small JPEG file in base64.
    pub jpeg: String,
    /// Very small, to see whether anything changed.
    rough: Vec<u8>,
}

impl Picture {
    pub fn looks_like(&self, other: &Self) -> bool {
        // A game piece changes some of the small dots clearly; compression changes all of them a little.
        self.rough.len() == other.rough.len() && self.rough.iter().zip(&other.rough).filter(|(a, b)| a.abs_diff(**b) > 14).count() < 4
    }

    #[cfg(test)]
    pub fn fake(dot: u8) -> Self {
        Self { jpeg: "PICTURE".into(), rough: vec![dot; 99] }
    }
}

/// Programs and sites whose picture never leaves the Mac: private details can't be hidden in it.
const NO_PICTURE: [&str; 29] = [
    "com.apple.mail", "com.apple.mobilesms", "whatsapp", "telegram", "signal", "slack", "discord", "teams", "messenger", "outlook", "thunderbird",
    "spark", "viber", "wechat", "skype", "zoom", "keychain", "password", "1password", "agilebits", "bitwarden", "lastpass", "keepass", "dashlane",
    "protonmail", "gmail", "inbox", "mail.", "bank",
];

/// Mail, messages, banks and passwords.
pub fn is_private(screen: &Screen) -> bool {
    let front = format!("{} {} {} {}", screen.app, screen.bundle, screen.title, screen.site).to_lowercase();
    NO_PICTURE.iter().any(|p| front.contains(p))
}

pub fn too_private(screen: &Screen) -> bool {
    // What was not read may be a password field.
    screen.cut || screen.elements.iter().any(|e| e.secure) || is_private(screen)
}

/// What the brain needs from a computer. Tests use a fake one.
pub trait Desktop {
    fn look(&mut self) -> Result<Screen, String>;
    fn act(&mut self, action: &Action, screen: &Screen) -> Result<(), String>;
    fn picture(&mut self, screen: &Screen) -> Result<Picture, String>;
    /// What lies at a place of the last picture. act() refuses if it became something risky.
    fn spot(&mut self, place: Place) -> Spot;
}

/// What a click at a place would hit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spot {
    /// Its own name first, then those of what it lies in.
    pub names: Vec<String>,
    pub button: bool,
    pub dialog: bool,
}

impl Spot {
    /// The question to ask first.
    pub fn risk(&self) -> Option<String> {
        let decides = |n: &&String| self.dialog && self.button && crate::brain::decides(n);
        let risky = |n: &&String| crate::brain::is_risky_label(n) && (self.button || !crate::brain::is_headline(n));
        self.names.iter().find(risky).or(self.names.first().filter(decides)).map(|name| format!("click {name}"))
    }
}

// ---- Accessibility helpers -----------------------------------------------

/// True when macOS lets us control the computer; otherwise it can show its prompt.
pub fn trusted(ask: bool) -> bool {
    unsafe {
        let options = CFDictionary::from_slices(
            &[kAXTrustedCheckOptionPrompt],
            &[CFBoolean::new(ask)],
        );
        AXIsProcessTrustedWithOptions(Some(options.as_opaque()))
    }
}

/// Whether pictures of windows are allowed.
pub fn may_see() -> bool {
    CGPreflightScreenCaptureAccess()
}

fn get(element: &AXUIElement, name: &str) -> Option<CFRetained<CFType>> {
    let mut value: *const CFType = std::ptr::null();
    let error = unsafe {
        element.copy_attribute_value(&CFString::from_str(name), NonNull::from(&mut value))
    };
    if error != AXError::Success {
        return None;
    }
    NonNull::new(value.cast_mut()).map(|p| unsafe { CFRetained::from_raw(p) })
}

/// Several attributes in one round trip, None for each one that is missing.
fn get_many(element: &AXUIElement, names: &CFArray) -> Option<Vec<Option<CFRetained<CFType>>>> {
    let mut values: *const CFArray = std::ptr::null();
    let error = unsafe {
        element.copy_multiple_attribute_values(
            names,
            AXCopyMultipleAttributeOptions(0),
            NonNull::from(&mut values),
        )
    };
    if error != AXError::Success {
        return None;
    }
    let values = NonNull::new(values.cast_mut()).map(|p| unsafe { CFRetained::from_raw(p) })?;
    Some(
        items(&values)
            .into_iter()
            .map(|v| {
                let missing = v.downcast_ref::<AXValue>().is_some_and(|v| unsafe { v.r#type() } == AXValueType::AXError);
                (!missing).then_some(v)
            })
            .collect(),
    )
}

fn items(array: &CFArray) -> Vec<CFRetained<CFType>> {
    // Every array the accessibility API returns holds CF objects.
    let array: &CFArray<CFType> = unsafe { array.cast_unchecked() };
    array.iter().collect()
}

fn elements(value: Option<&CFRetained<CFType>>) -> Vec<CFRetained<AXUIElement>> {
    value
        .and_then(|v| v.downcast_ref::<CFArray>())
        .map(|a| items(a).into_iter().filter_map(|v| v.downcast::<AXUIElement>().ok()).collect())
        .unwrap_or_default()
}

fn text(value: Option<&CFRetained<CFType>>) -> String {
    value.and_then(|v| v.downcast_ref::<CFString>()).map(|s| s.to_string()).unwrap_or_default()
}

fn truth(value: Option<&CFRetained<CFType>>) -> Option<bool> {
    value.and_then(|v| v.downcast_ref::<CFBoolean>()).map(|b| b.as_bool())
}

fn frame(position: Option<&CFRetained<CFType>>, size: Option<&CFRetained<CFType>>) -> Option<CGRect> {
    let mut rect = CGRect::default();
    let ok = unsafe {
        position?.downcast_ref::<AXValue>()?.value(AXValueType::CGPoint, NonNull::from(&mut rect.origin).cast::<c_void>())
            && size?.downcast_ref::<AXValue>()?.value(AXValueType::CGSize, NonNull::from(&mut rect.size).cast::<c_void>())
    };
    ok.then_some(rect)
}

fn frame_of(element: &AXUIElement) -> Option<CGRect> {
    frame(get(element, "AXPosition").as_ref(), get(element, "AXSize").as_ref())
}

fn center(r: CGRect) -> CGPoint {
    CGPoint { x: r.origin.x + r.size.width / 2.0, y: r.origin.y + r.size.height / 2.0 }
}

fn pid_of(element: &AXUIElement) -> i32 {
    let mut pid = 0;
    unsafe { element.pid(NonNull::from(&mut pid)) };
    pid
}

fn can_press(element: &AXUIElement) -> bool {
    let mut names: *const CFArray = std::ptr::null();
    let error = unsafe { element.copy_action_names(NonNull::from(&mut names)) };
    let names = NonNull::new(names.cast_mut()).filter(|_| error == AXError::Success).map(|p| unsafe { CFRetained::from_raw(p) });
    names.is_some_and(|n| items(&n).iter().any(|v| text(Some(v)) == "AXPress"))
}

fn is_secure(element: &AXUIElement) -> bool {
    text(get(element, "AXSubrole").as_ref()) == "AXSecureTextField"
}

fn in_password_field(pid: i32) -> bool {
    let app = unsafe { AXUIElement::new_application(pid) };
    get(&app, "AXFocusedUIElement").and_then(|e| e.downcast::<AXUIElement>().ok()).is_some_and(|e| is_secure(&e))
}

/// What is highlighted in an element; line breaks stay.
fn selected_text(element: &AXUIElement) -> String {
    if is_secure(element) {
        return String::new();
    }
    let mut found = text(get(element, "AXSelectedText").as_ref());
    if found.is_empty() {
        // Web pages mark the selection in a way of their own.
        found = get(element, "AXSelectedTextMarkerRange")
            .and_then(|range| {
                let mut value: *const CFType = std::ptr::null();
                let name = CFString::from_str("AXStringForTextMarkerRange");
                unsafe { element.copy_parameterized_attribute_value(&name, &range, NonNull::from(&mut value)) };
                NonNull::new(value.cast_mut()).map(|p| unsafe { CFRetained::from_raw(p) })
            })
            .map(|v| text(Some(&v)))
            .unwrap_or_default();
    }
    if found.trim().is_empty() {
        return String::new();
    }
    match found.char_indices().nth(MAX_SELECTED) {
        Some((cut, _)) => format!("{}…", &found[..cut]),
        None => found,
    }
}

fn overlap(a: CGRect, b: CGRect) -> bool {
    a.origin.x < b.origin.x + b.size.width
        && b.origin.x < a.origin.x + a.size.width
        && a.origin.y < b.origin.y + b.size.height
        && b.origin.y < a.origin.y + a.size.height
}

fn tidy(s: &str, max: usize) -> String {
    // Icon fonts draw their pictures with private characters.
    let s = s.replace(|c| ('\u{e000}'..='\u{f8ff}').contains(&c), " ");
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match s.char_indices().nth(max) {
        Some((cut, _)) => format!("{}…", &s[..cut]),
        None => s,
    }
}

// ---- Reading the window --------------------------------------------------

const ATTRIBUTES: [&str; 13] = [
    "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXPlaceholderValue", "AXHelp", "AXValue",
    "AXEnabled", "AXFocused", "AXPosition", "AXSize", "AXChildren", "AXVisibleRows",
];

/// Things a person can use, listed even without a name.
const CONTROLS: [&str; 16] = [
    "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton", "AXSwitch",
    "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXComboBox", "AXSlider", "AXIncrementor",
    "AXDisclosureTriangle", "AXTab", "AXColorWell",
];
const EDITABLE: [&str; 3] = ["AXTextField", "AXTextArea", "AXComboBox"];

struct Node {
    role: String,
    subrole: String,
    label: String,
    value: String,
    enabled: bool,
    focused: bool,
    frame: Option<CGRect>,
    children: Vec<CFRetained<AXUIElement>>,
}

fn read(element: &AXUIElement, names: &CFArray) -> Option<Node> {
    let v = get_many(element, names)?;
    let at = |i: usize| v.get(i).and_then(|v| v.as_ref());
    let role = text(at(0));
    let mut label = (2..6).map(|i| text(at(i))).find(|s| !s.trim().is_empty()).unwrap_or_default();
    let mut value = text(at(6));
    if value.is_empty() && ["AXCheckBox", "AXRadioButton", "AXSwitch"].contains(&role.as_str()) {
        if let Some(n) = at(6).and_then(|v| v.downcast_ref::<CFNumber>()).and_then(|n| n.as_i64()) {
            value = match n { 0 => "off", 1 => "on", _ => "mixed" }.into();
        }
    }
    if label.is_empty() && !EDITABLE.contains(&role.as_str()) && !CONTROLS.contains(&role.as_str()) {
        label = std::mem::take(&mut value);
    }
    let subrole = text(at(1));
    if label.is_empty() {
        // macOS gives the window's own buttons no name.
        label = match subrole.as_str() {
            "AXCloseButton" => "close window",
            "AXMinimizeButton" => "minimize window",
            "AXFullScreenButton" | "AXZoomButton" => "zoom window",
            _ => "",
        }
        .into();
    }
    let rows = elements(at(12));
    Some(Node {
        subrole,
        label: tidy(&label, 200),
        value: tidy(&value, 300),
        enabled: truth(at(7)).unwrap_or(true),
        focused: truth(at(8)).unwrap_or(false),
        frame: frame(at(9), at(10)),
        children: if rows.is_empty() { elements(at(11)) } else { rows },
        role,
    })
}

struct Walk<'a> {
    names: &'a CFArray,
    screen: Screen,
    deadline: Instant,
    web: bool,
    /// The last text seen and its place: it names a switch that has no name.
    text: Option<(String, CGRect)>,
}

impl Walk<'_> {
    fn visit(&mut self, element: &CFRetained<AXUIElement>, depth: usize, parent_label: &str, in_web: bool) {
        if depth > MAX_DEPTH || self.screen.elements.len() >= MAX_ELEMENTS || Instant::now() > self.deadline {
            self.screen.cut = true;
            return;
        }
        let Some(mut node) = read(element, self.names).or_else(|| read(element, self.names)) else {
            self.screen.cut = true;
            return;
        };
        let visible = node.frame.is_some_and(|f| f.size.width > 0.0 && f.size.height > 0.0);
        // Scrolled away, with everything in it.
        if visible && !overlap(node.frame.unwrap(), self.screen.window) && node.role != "AXMenu" && node.role != "AXMenuItem" {
            return;
        }
        // A closed menu: reading its items takes time, and they are not on screen.
        if node.role == "AXMenu" && !visible {
            return;
        }
        // Chromium squeezes what is scrolled away to a line at the edge.
        if node.frame.is_some_and(|f| (f.size.height > 0.0 && f.size.height <= 1.0) || (f.size.width > 0.0 && f.size.width <= 1.0)) {
            return;
        }
        let web_area = node.role == "AXWebArea";
        if web_area && self.screen.site.is_empty() {
            let address = get(element, "AXURL").and_then(|u| u.downcast::<CFURL>().ok()).map(|u| u.string().to_string());
            self.screen.site = address.and_then(|a| Some(a.split_once("://")?.1.split(['/', '?', '#']).next()?.to_string())).unwrap_or_default();
        }
        let in_web = in_web || web_area;
        self.web |= web_area;
        self.screen.loading |= web_area && truth(get(element, "AXLoaded").as_ref()) == Some(false);
        self.screen.dialog |= node.role == "AXSheet"
            || ["AXDialog", "AXSystemDialog", "AXApplicationDialog", "AXApplicationAlertDialog"].contains(&node.subrole.as_str());

        // System Settings draws the name of a switch as a text of its own, before it.
        if visible && node.label.is_empty() && ["AXCheckBox", "AXSwitch"].contains(&node.role.as_str()) {
            if let Some((text, place)) = &self.text {
                let (mine, theirs) = (center(node.frame.unwrap()), center(*place));
                if theirs.x < mine.x && (theirs.y - mine.y).abs() < 20.0 {
                    node.label = text.clone();
                }
            }
        }
        if visible && node.role == "AXStaticText" && !node.label.is_empty() {
            self.text = Some((node.label.clone(), node.frame.unwrap()));
        }
        // Web pages also make plain boxes clickable.
        let control = CONTROLS.contains(&node.role.as_str())
            || (visible && node.role == "AXGroup" && !node.label.is_empty() && node.label != parent_label && can_press(element));
        let readable = ["AXStaticText", "AXHeading", "AXImage"].contains(&node.role.as_str())
            && !node.label.is_empty()
            && node.label != parent_label;
        let mine = (visible && (control || readable)).then(|| {
            let secure = node.subrole == "AXSecureTextField";
            let name = node.label.to_lowercase();
            self.screen.elements.push(Element {
                role: node.role[2..].to_string(),
                label: node.label.clone(),
                value: if secure { String::new() } else { node.value.clone() },
                enabled: node.enabled,
                focused: node.focused,
                secure,
                search: node.subrole == "AXSearchField"
                    || (EDITABLE.contains(&node.role.as_str()) && ["search", "address", "url"].iter().any(|w| name.contains(w))),
                web: in_web,
                ax: Some(element.clone()),
            });
            self.screen.elements.len() - 1
        });
        if node.role == "AXWindow" {
            // The toolbar has the main commands. Read it before a long content uses up the time.
            node.children.sort_by_key(|c| text(get(c, "AXRole").as_ref()) != "AXToolbar");
        }
        for child in &node.children {
            self.visit(child, depth + 1, &node.label, in_web);
        }
        // Links and icon buttons are often named only by the text inside them.
        if let Some(i) = mine.filter(|_| node.label.is_empty() && !EDITABLE.contains(&node.role.as_str())) {
            let inside: Vec<_> = self.screen.elements[i + 1..].iter().map(|e| e.label.clone()).filter(|l| !l.is_empty()).take(2).collect();
            self.screen.elements[i].label = inside.join(", ");
        }
    }
}

pub struct Mac {
    names: CFRetained<CFArray>,
    /// Apps already asked to show their web page tree.
    asked: HashSet<i32>,
    /// The switches Si turned on for that, to turn off at the end: apps may
    /// look or behave differently while they are on.
    switched: Vec<i32>,
    /// Apps that show web pages.
    pages: HashSet<i32>,
    /// The place that was checked last, and what was there.
    checked: Option<(Place, Spot)>,
    /// Where the window of the last picture is.
    pictured: Option<CGRect>,
    /// Set to stop at once, also in the middle of an action.
    cancel: Arc<AtomicBool>,
}

/// How many running tasks need each app's switch. A new task can start before
/// the one it replaces has ended.
static SWITCHED: LazyLock<Mutex<HashMap<i32, (usize, &'static str)>>> = LazyLock::new(Mutex::default);

fn switch(pid: i32, flag: &str, on: bool) -> AXError {
    let app = unsafe { AXUIElement::new_application(pid) };
    unsafe { app.set_attribute_value(&CFString::from_str(flag), CFBoolean::new(on)) }
}

/// Before the program ends in the middle of a task.
pub fn switch_all_off() {
    for (pid, (_, flag)) in SWITCHED.lock().unwrap().drain() {
        switch(pid, flag, false);
    }
}

impl Drop for Mac {
    fn drop(&mut self) {
        let mut switched = SWITCHED.lock().unwrap();
        for pid in &self.switched {
            let Some((users, flag)) = switched.get_mut(pid) else { continue };
            *users -= 1;
            if *users == 0 {
                switch(*pid, flag, false);
                switched.remove(pid);
            }
        }
    }
}

impl Mac {
    pub fn new(cancel: Arc<AtomicBool>) -> Self {
        unsafe { AXUIElement::new_system_wide().set_messaging_timeout(AX_TIMEOUT) };
        let names: Vec<_> = ATTRIBUTES.iter().map(|n| CFString::from_str(n)).collect();
        let names = CFArray::from_retained_objects(&names);
        Self { names: unsafe { CFRetained::cast_unchecked(names) }, asked: HashSet::new(), switched: Vec::new(), pages: HashSet::new(), pictured: None, checked: None, cancel }
    }

    fn walk(&self, app: &AXUIElement, front: &Front) -> (Screen, bool) {
        let window = ["AXFocusedWindow", "AXMainWindow"]
            .iter()
            .find_map(|n| get(app, n)?.downcast::<AXUIElement>().ok())
            .or_else(|| elements(get(app, "AXWindows").as_ref()).into_iter().next());
        let mut walk = Walk {
            names: &self.names,
            screen: Screen { app: front.name.clone(), bundle: front.bundle.clone(), pid: front.pid, ..Default::default() },
            deadline: Instant::now() + WALK_BUDGET,
            web: false,
            text: None,
        };
        if let Some(window) = window {
            walk.screen.title = tidy(&text(get(&window, "AXTitle").as_ref()), 200);
            walk.screen.window = frame_of(&window).unwrap_or_default();
            walk.visit(&window, 0, "", false);
        } else {
            walk.screen.cut = true;
        }
        // A browser window without a page: it could not be read.
        walk.screen.cut |= !walk.web && self.pages.contains(&front.pid);
        walk.screen.selected = get(app, "AXFocusedUIElement")
            .and_then(|e| e.downcast::<AXUIElement>().ok())
            .map(|e| selected_text(&e))
            .unwrap_or_default();
        (walk.screen, walk.web)
    }
}

impl Desktop for Mac {
    fn look(&mut self) -> Result<Screen, String> {
        let front = front()?;
        let app = unsafe { AXUIElement::new_application(front.pid) };
        // Chrome and Electron apps build the tree of their pages only on request.
        const CHROMIUM: [&str; 6] = [
            "com.google.Chrome", "org.chromium", "com.brave.Browser", "com.microsoft.edgemac",
            "company.thebrowser", "com.vivaldi",
        ];
        let chromium = CHROMIUM.iter().any(|b| front.bundle.starts_with(b));
        if chromium || front.bundle.starts_with("com.apple.Safari") {
            self.pages.insert(front.pid);
        }
        let (screen, web) = self.walk(&app, &front);
        if web || !self.asked.insert(front.pid) {
            return Ok(screen);
        }
        let flag = if chromium { "AXEnhancedUserInterface" } else { "AXManualAccessibility" };
        {
            let mut switched = SWITCHED.lock().unwrap();
            let was_on = !switched.contains_key(&front.pid) && truth(get(&app, flag).as_ref()) == Some(true);
            let error = if was_on { AXError::Success } else { switch(front.pid, flag, true) };
            if error == AXError::AttributeUnsupported && !chromium {
                // An app without web pages.
                self.pages.remove(&front.pid);
                return Ok(screen);
            }
            if was_on || error != AXError::Success {
                // There may be a page that could not be read.
                self.pages.insert(front.pid);
                if !was_on {
                    self.asked.remove(&front.pid); // the next look tries again
                }
                return Ok(Screen { cut: true, ..screen });
            }
            self.pages.insert(front.pid);
            switched.entry(front.pid).or_insert((0, flag)).0 += 1;
        }
        self.switched.push(front.pid);
        for _ in 0..8 {
            self.pause(250)?;
            let (screen, web) = self.walk(&app, &front);
            if web {
                return Ok(screen);
            }
        }
        Ok(self.walk(&app, &front).0)
    }

    fn act(&mut self, action: &Action, screen: &Screen) -> Result<(), String> {
        match action {
            Action::Wait => self.pause(1500)?,
            Action::OpenApp(name) => {
                if name.contains('/') {
                    return Err("Give the app's name, not a path.".into());
                }
                open(&["-a", name])?;
                // A slow start must not leave the brain looking at the old app.
                let end = Instant::now() + Duration::from_secs(5);
                while front()?.pid == screen.pid && !name.eq_ignore_ascii_case(&screen.app) && Instant::now() < end {
                    self.pause(100)?;
                }
                self.pause(400)?;
            }
            Action::OpenUrl(url) => {
                let lower = url.to_lowercase();
                if !lower.starts_with("https://") && !lower.starts_with("http://") {
                    return Err("Only http and https addresses can be opened.".into());
                }
                open(&[url])?;
                self.pause(1500)?;
            }
            Action::Click(id) => {
                let element = self.fresh(screen, *id)?;
                self.point(&element, &format!("Click {}", screen.elements[*id].label))?;
                self.click(screen, &element)?;
            }
            Action::Type { id, text, replace } => {
                if let Some(id) = id {
                    let element = self.fresh(screen, *id)?;
                    self.point(&element, "Type")?;
                    let was_focused = truth(get(&element, "AXFocused").as_ref()) == Some(true);
                    unsafe { element.set_attribute_value(&CFString::from_str("AXFocused"), CFBoolean::new(true)) };
                    sleep(Duration::from_millis(80));
                    if truth(get(&element, "AXFocused").as_ref()) != Some(true) {
                        self.mouse_click(screen, &element)?;
                        sleep(Duration::from_millis(120));
                    }
                    // Safari selects all of a page's field when it gets the focus.
                    // Nobody chose that text, so typing must not replace it.
                    if !replace && !was_focused && screen.elements[*id].web && !selected_text(&element).is_empty() {
                        same_app(screen)?;
                        key(&parse_keys("right")?);
                        sleep(Duration::from_millis(60));
                    }
                }
                same_app(screen)?;
                // The focus may have moved to a password field since the user was asked.
                let known = id.map_or_else(|| screen.focused(), |id| screen.elements.get(id)).is_some_and(|e| e.secure);
                if !known && in_password_field(screen.pid) {
                    return Err("A password field has the focus. Nothing was typed.".into());
                }
                if *replace {
                    key(&parse_keys("cmd+a")?);
                    sleep(Duration::from_millis(60));
                }
                self.type_text(text, screen)?;
            }
            Action::Press(keys) => {
                let keys = parse_keys(keys)?;
                crate::overlay::point_at(pointer(), &format!("Press {}", keys.name.replace('+', " ")));
                self.go_on()?;
                same_app(screen)?;
                key(&keys);
            }
            Action::Scroll { down } => {
                same_app(screen)?;
                if screen.window.size.height <= 0.0 {
                    return Err("There is no window to scroll.".into());
                }
                // The wheel scrolls what is under the pointer.
                crate::overlay::point_at(center(screen.window), if *down { "Scroll down" } else { "Scroll up" });
                self.go_on()?;
                let _through = crate::overlay::LetClicksThrough::new();
                mouse(CGEventType::MouseMoved, center(screen.window));
                let page = (screen.window.size.height * 0.7) as i32;
                let event = CGEvent::new_scroll_wheel_event2(None, CGScrollEventUnit::Pixel, 1, if *down { -page } else { page }, 0, 0);
                CGEvent::post(CGEventTapLocation::HIDEventTap, event.as_deref());
            }
            Action::Moves(moves) => {
                let _through = crate::overlay::LetClicksThrough::new();
                for (i, step) in moves.iter().enumerate() {
                    if i > 0 {
                        self.pause(120)?; // the game has to follow
                    }
                    same_app(screen)?;
                    match step {
                        Move::Key(name) => {
                            crate::overlay::point_at(pointer(), &format!("Press {name}"));
                            self.go_on()?;
                            key(&parse_keys(name)?);
                        }
                        Move::Click(place) => {
                            let at = self.place(*place)?;
                            crate::overlay::point_at(at, "Click");
                            self.go_on()?;
                            uncovered(at, screen.pid, screen.pid)?;
                            self.still_fine(*place, at)?;
                            click_at(at);
                        }
                        Move::Drag(start, end) => {
                            let (from, to) = (self.place(*start)?, self.place(*end)?);
                            crate::overlay::point_at(from, "Drag");
                            self.go_on()?;
                            uncovered(from, screen.pid, screen.pid)?;
                            uncovered(to, screen.pid, screen.pid)?;
                            self.still_fine(*start, from)?;
                            self.still_fine(*end, to)?;
                            self.drag(from, to)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn picture(&mut self, screen: &Screen) -> Result<Picture, String> {
        if too_private(screen) {
            return Err("No picture is taken of mail, messages, banks, passwords, or a window too full to check. Work with the list of elements.".into());
        }
        if !may_see() {
            CGRequestScreenCaptureAccess();
            return Err("To see pictures and games I need the permission Screen Recording, in System Settings, Privacy and Security.".into());
        }
        let (number, frame) = window_of(screen).ok_or("I can't find the window that I read. Try again.")?;
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let name = format!("window-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::SeqCst));
        // The folder for temporary files belongs to the user alone.
        let (jpeg, bmp) = (std::env::temp_dir().join(format!("{name}.jpg")), std::env::temp_dir().join(format!("{name}.bmp")));
        let made: Result<Picture, String> = (|| {
            run("/usr/sbin/screencapture", &["-x", "-o", "-t", "jpg", &format!("-l{number}"), &jpeg.to_string_lossy()])?;
            // DeepSeek counts at most about 1300 x 1300 dots; this is enough to read a board.
            run("/usr/bin/sips", &["-Z", "1000", "-s", "formatOptions", "70", &jpeg.to_string_lossy()])?;
            run("/usr/bin/sips", &["-z", "64", "64", "-s", "format", "bmp", &jpeg.to_string_lossy(), "--out", &bmp.to_string_lossy()])?;
            let read = |p: &std::path::Path| std::fs::read(p).map_err(|e| e.to_string());
            Ok(Picture { jpeg: base64(&read(&jpeg)?), rough: read(&bmp)? })
        })();
        let _ = (std::fs::remove_file(&jpeg), std::fs::remove_file(&bmp));
        let made: Picture = made?;
        // Another page may have come up before the picture was taken.
        let after = self.look()?;
        if too_private(&after) || (&after.bundle, &after.site) != (&screen.bundle, &screen.site) {
            return Err("The window changed, so I threw the picture away. Try again.".into());
        }
        self.pictured = Some(frame);
        Ok(made)
    }

    fn spot(&mut self, place: Place) -> Spot {
        let spot = self.place(place).map(|at| self.spot_at(at)).unwrap_or_default();
        self.checked = Some((place, spot.clone()));
        spot
    }
}

/// The number and the place of the window that was read.
fn window_of(screen: &Screen) -> Option<(i64, CGRect)> {
    let near = |a: f64, b: f64| (a - b).abs() < 3.0;
    let options = CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements;
    let windows = CGWindowListCopyWindowInfo(options, 0)?;
    items(&windows).into_iter().find_map(|w| {
        let window = w.downcast::<CFDictionary>().ok()?;
        let window: &CFDictionary<CFString, CFType> = unsafe { window.cast_unchecked() };
        let number = |key: &CFString| window.get(key)?.downcast::<CFNumber>().ok()?.as_i64();
        let (mine, normal) = unsafe { (number(kCGWindowOwnerPID)? == i64::from(screen.pid), number(kCGWindowLayer)? == 0) };
        let bounds = window.get(unsafe { kCGWindowBounds })?.downcast::<CFDictionary>().ok()?;
        let mut frame = CGRect::default();
        let read = unsafe { CGRectMakeWithDictionaryRepresentation(Some(&bounds), &mut frame) };
        let (a, b) = (frame, screen.window);
        let same = near(a.origin.x, b.origin.x) && near(a.origin.y, b.origin.y) && near(a.size.width, b.size.width) && near(a.size.height, b.size.height);
        (mine && normal && read && same).then_some((number(unsafe { kCGWindowNumber })?, frame))
    })
}

fn run(program: &str, args: &[&str]) -> Result<(), String> {
    let out = Command::new(program).args(args).output().map_err(|e| e.to_string())?;
    if out.status.success() { Ok(()) } else { Err(format!("I couldn't take a picture: {}", tidy(&String::from_utf8_lossy(&out.stderr), 200))) }
}

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len() / 3 * 4 + 4);
    for three in bytes.chunks(3) {
        let bits = three.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - three.len()));
        for i in 0..4 {
            out.push(if i <= three.len() { LETTERS[(bits >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

fn element_at(at: CGPoint) -> Option<CFRetained<AXUIElement>> {
    let mut hit: *const AXUIElement = std::ptr::null();
    let error = unsafe { AXUIElement::new_system_wide().copy_element_at_position(at.x as f32, at.y as f32, NonNull::from(&mut hit)) };
    NonNull::new(hit.cast_mut()).filter(|_| error == AXError::Success).map(|h| unsafe { CFRetained::from_raw(h) })
}

/// Another app's window may lie on top. A web page can belong to a helper process of its app.
fn uncovered(at: CGPoint, app: i32, element: i32) -> Result<(), String> {
    if crate::settings::is_at(at) {
        return Err("Si's settings lie on that place.".into());
    }
    let Some(hit) = element_at(at) else { return Ok(()) };
    let window = get(&hit, "AXWindow").and_then(|w| w.downcast::<AXUIElement>().ok());
    let owners = [Some(pid_of(&hit)), window.map(|w| pid_of(&w))];
    let ours = [app, element, std::process::id() as i32, 0];
    if owners.into_iter().flatten().any(|pid| ours.contains(&pid)) { Ok(()) } else { Err("Another window covers that place.".into()) }
}

fn click_at(at: CGPoint) {
    mouse(CGEventType::MouseMoved, at);
    sleep(Duration::from_millis(15));
    mouse(CGEventType::LeftMouseDown, at);
    sleep(Duration::from_millis(25));
    mouse(CGEventType::LeftMouseUp, at);
}

impl Mac {
    /// The point on the screen for a place in the last picture.
    fn place(&self, (x, y): Place) -> Result<CGPoint, String> {
        let w = self.pictured.ok_or("Take a picture first.")?;
        // At the very edge the click would miss the window.
        let part = |n: u16, size: f64| (f64::from(n) / 1000.0 * size).clamp(3.0, size - 3.0);
        Ok(CGPoint { x: w.origin.x + part(x, w.size.width), y: w.origin.y + part(y, w.size.height) })
    }

    fn spot_at(&self, at: CGPoint) -> Spot {
        const BUTTONS: [&str; 9] =
            ["AXButton", "AXLink", "AXMenuItem", "AXMenuButton", "AXPopUpButton", "AXCheckBox", "AXRadioButton", "AXSwitch", "AXDisclosureTriangle"];
        let mut spot = Spot::default();
        let mut next = element_at(at);
        // The text on a button lies above the button itself.
        for level in 0..15 {
            let Some(element) = next else { break };
            let Some(node) = read(&element, &self.names) else { break };
            if node.role == "AXWindow" && !node.subrole.contains("Dialog") {
                break;
            }
            spot.dialog |= node.role == "AXSheet" || node.subrole.contains("Dialog");
            // The title of a whole page says nothing about the place.
            if level < 4 && node.role != "AXWebArea" {
                spot.button |= BUTTONS.contains(&node.role.as_str());
                spot.names.extend(Some(node.label).filter(|l| !l.is_empty()));
            }
            next = get(&element, "AXParent").and_then(|p| p.downcast::<AXUIElement>().ok());
        }
        spot
    }

    /// The page may have changed since the check, also while the user was asked.
    fn still_fine(&self, place: Place, at: CGPoint) -> Result<(), String> {
        let now = self.spot_at(at);
        let known = self.checked.as_ref().is_some_and(|(p, before)| *p == place && *before == now);
        if known || now.risk().is_none() { Ok(()) } else { Err("Something else is at that place now. Look at the new picture.".into()) }
    }

    /// Moves like a hand, in small steps: pages ignore a pointer that jumps.
    fn drag(&self, from: CGPoint, to: CGPoint) -> Result<(), String> {
        const STEPS: i32 = 14;
        mouse(CGEventType::MouseMoved, from);
        sleep(Duration::from_millis(20));
        mouse(CGEventType::LeftMouseDown, from);
        sleep(Duration::from_millis(50));
        for i in 1..=STEPS {
            if self.go_on().is_err() {
                // What is let go here stays where it was.
                mouse(CGEventType::LeftMouseDragged, from);
                sleep(Duration::from_millis(20));
                mouse(CGEventType::LeftMouseUp, from);
                return self.go_on();
            }
            let part = f64::from(i) / f64::from(STEPS);
            mouse(CGEventType::LeftMouseDragged, CGPoint { x: from.x + (to.x - from.x) * part, y: from.y + (to.y - from.y) * part });
            sleep(Duration::from_millis(12));
        }
        sleep(Duration::from_millis(40));
        mouse(CGEventType::LeftMouseUp, to);
        Ok(())
    }

    /// Sleeps, unless the task is stopped.
    fn pause(&self, ms: u64) -> Result<(), String> {
        let end = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < end {
            self.go_on()?;
            sleep(Duration::from_millis(20));
        }
        self.go_on()
    }

    fn go_on(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::SeqCst) { Err("Stopped.".into()) } else { Ok(()) }
    }

    fn type_text(&self, text: &str, screen: &Screen) -> Result<(), String> {
        let chars: Vec<char> = text.chars().collect();
        // Longer strings in one event get cut off. Whole characters, so that an emoji stays in one piece.
        for (i, chunk) in chars.chunks(8).enumerate() {
            self.go_on()?;
            if i > 0 && i % 8 == 0 {
                same_app(screen)?;
            }
            let units: Vec<u16> = chunk.iter().collect::<String>().encode_utf16().collect();
            for down in [true, false] {
                let event = CGEvent::new_keyboard_event(None, 0, down);
                unsafe { CGEvent::keyboard_set_unicode_string(event.as_deref(), units.len() as _, units.as_ptr()) };
                CGEvent::set_flags(event.as_deref(), CGEventFlags(0));
                CGEvent::post(CGEventTapLocation::HIDEventTap, event.as_deref());
                sleep(Duration::from_millis(6));
            }
        }
        Ok(())
    }

    /// The element, if it is still what the brain saw.
    fn fresh(&self, screen: &Screen, id: usize) -> Result<CFRetained<AXUIElement>, String> {
        let seen = screen.elements.get(id).ok_or(format!("There is no element [{id}]."))?;
        let element = seen.ax.clone().ok_or("That element cannot be reached.")?;
        let now = read(&element, &self.names).ok_or("That element is gone. Look at the new screen.")?;
        if now.role[2..] != seen.role || (!now.label.is_empty() && now.label != seen.label) {
            return Err("That element changed. Look at the new screen.".into());
        }
        if !now.enabled {
            return Err("That element is disabled.".into());
        }
        Ok(element)
    }

    /// Shows the user where Si is about to act.
    fn point(&self, element: &AXUIElement, what: &str) -> Result<(), String> {
        if let Some(frame) = frame_of(element) {
            crate::overlay::point_at(center(frame), what);
        }
        self.go_on()
    }

    fn click(&self, screen: &Screen, element: &AXUIElement) -> Result<(), String> {
        if can_press(element) {
            let error = unsafe { element.perform_action(&CFString::from_str("AXPress")) };
            // CannotComplete: pressed, but the app is slow to answer, for example
            // because it opened a dialog. A click on top would press it twice.
            if error == AXError::Success || error == AXError::CannotComplete {
                return Ok(());
            }
        }
        self.mouse_click(screen, element)
    }

    fn mouse_click(&self, screen: &Screen, element: &AXUIElement) -> Result<(), String> {
        same_app(screen)?;
        let point = center(frame_of(element).ok_or("That element has no place on screen.")?);
        let (w, menu) = (screen.window, text(get(element, "AXRole").as_ref()).starts_with("AXMenu"));
        let inside = point.x >= w.origin.x && point.x < w.origin.x + w.size.width && point.y >= w.origin.y && point.y < w.origin.y + w.size.height;
        if !inside && !menu {
            return Err("That element is not fully in view. Scroll first.".into());
        }
        let _through = crate::overlay::LetClicksThrough::new();
        uncovered(point, screen.pid, pid_of(element))?;
        click_at(point);
        Ok(())
    }
}

// ---- The front app, and opening things -----------------------------------

struct Front {
    name: String,
    bundle: String,
    pid: i32,
}

fn lsappinfo(args: &[&str]) -> Result<String, String> {
    let out = Command::new("/usr/bin/lsappinfo").args(args).output().map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// NSWorkspace would go stale here: it only updates inside an AppKit run loop.
fn front() -> Result<Front, String> {
    // An app that is just starting has no process number for a moment.
    for _ in 0..20 {
        let asn = lsappinfo(&["front"])?;
        if let Some(front) = parse_front(&lsappinfo(&["info", "-only", "name,bundleid,pid", &asn])?) {
            return Ok(front);
        }
        sleep(Duration::from_millis(100));
    }
    Err("I can't tell which app is in front.".into())
}

/// The output starts with `"Safari" ASN:...`, then has lines such as
/// `bundleID="com.apple.Safari"` and `pid = 123 !signalled`.
fn parse_front(info: &str) -> Option<Front> {
    let field = |key: &str| {
        info.lines().find_map(|l| {
            let (k, v) = l.split_once('=')?;
            (k.trim() == key).then(|| v.split_whitespace().next().unwrap_or("").trim_matches('"').to_string())
        })
    };
    Some(Front {
        name: info.strip_prefix('"')?.split_once("\" ASN:")?.0.to_string(),
        bundle: field("bundleID").unwrap_or_default(),
        pid: field("pid")?.parse().ok()?,
    })
}

/// Keys and clicks go to whatever is in front, so it must still be that app.
fn same_app(screen: &Screen) -> Result<(), String> {
    if front()?.pid == screen.pid { Ok(()) } else { Err("Another app came to the front.".into()) }
}

fn open(args: &[&str]) -> Result<(), String> {
    let out = Command::new("/usr/bin/open").args(args).output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(tidy(&String::from_utf8_lossy(&out.stderr), 200));
    }
    Ok(())
}

/// The installed app with this name, spelled as on disk.
pub fn installed(name: &str) -> Option<String> {
    let home = std::env::var("HOME").unwrap_or_default();
    let dirs = [
        "/Applications".to_string(), "/System/Applications".into(), "/System/Applications/Utilities".into(),
        "/Applications/Utilities".into(), "/System/Volumes/Preboot/Cryptexes/App/System/Applications".into(),
        format!("{home}/Applications"),
    ];
    dirs.iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten().find_map(|f| {
        let file = f.file_name().into_string().ok()?;
        let app = file.strip_suffix(".app")?;
        app.eq_ignore_ascii_case(name).then(|| app.to_string())
    })
}

// ---- Mouse and keyboard --------------------------------------------------

/// Where Si last left the pointer, and when. Anywhere else means the user moved it.
static LEFT_AT: Mutex<Option<(CGPoint, Instant)>> = Mutex::new(None);

fn pointer() -> CGPoint {
    CGEvent::location(CGEvent::new(None).as_deref())
}

/// Watches from here on.
pub fn mark_pointer() {
    *LEFT_AT.lock().unwrap() = Some((pointer(), Instant::now()));
}

/// The user took the mouse. A small bump does not count.
pub fn user_moved_mouse() -> bool {
    LEFT_AT.lock().unwrap().is_some_and(|(at, when)| moved(at, pointer(), when.elapsed()))
}

fn moved(left_at: CGPoint, now: CGPoint, since: Duration) -> bool {
    // Si's own move takes a moment to arrive.
    since > Duration::from_millis(150) && (now.x - left_at.x).hypot(now.y - left_at.y) > 40.0
}

fn mouse(kind: CGEventType, at: CGPoint) {
    *LEFT_AT.lock().unwrap() = Some((at, Instant::now()));
    let event = CGEvent::new_mouse_event(None, kind, at, CGMouseButton::Left);
    CGEvent::post(CGEventTapLocation::HIDEventTap, event.as_deref());
}

#[derive(Debug, PartialEq)]
pub struct Keys {
    code: u16,
    flags: u64,
    /// Canonical form, such as "cmd+shift+t".
    pub name: String,
}

/// Reads "cmd+shift+t", "Command T" or "enter".
pub fn parse_keys(text: &str) -> Result<Keys, String> {
    // shortcut: key positions of a US keyboard, look them up with UCKeyTranslate to support other layouts.
    const CODES: [(&str, u16); 70] = [
        ("a", 0), ("s", 1), ("d", 2), ("f", 3), ("h", 4), ("g", 5), ("z", 6), ("x", 7), ("c", 8),
        ("v", 9), ("b", 11), ("q", 12), ("w", 13), ("e", 14), ("r", 15), ("y", 16), ("t", 17),
        ("1", 18), ("2", 19), ("3", 20), ("4", 21), ("6", 22), ("5", 23), ("=", 24), ("9", 25),
        ("7", 26), ("-", 27), ("8", 28), ("0", 29), ("]", 30), ("o", 31), ("u", 32), ("[", 33),
        ("i", 34), ("p", 35), ("return", 36), ("l", 37), ("j", 38), ("'", 39), ("k", 40), (";", 41),
        ("\\", 42), (",", 43), ("/", 44), ("n", 45), ("m", 46), (".", 47), ("tab", 48),
        ("space", 49), ("`", 50), ("delete", 51), ("escape", 53), ("f5", 96), ("f6", 97),
        ("f7", 98), ("f3", 99), ("f8", 100), ("f9", 101), ("f11", 103), ("f10", 109), ("f12", 111),
        ("home", 115), ("pageup", 116), ("forwarddelete", 117), ("end", 119), ("pagedown", 121),
        ("left", 123), ("right", 124), ("down", 125), ("up", 126),
    ];
    let (mut flags, mut names, mut main) = (0u64, [""; 4], None);
    let lower = text.to_lowercase();
    for part in lower.split(|c: char| c == '+' || c.is_whitespace()).filter(|p| !p.is_empty()) {
        match part {
            "cmd" | "command" => { flags |= CGEventFlags::MaskCommand.0; names[0] = "cmd+" }
            "ctrl" | "control" => { flags |= CGEventFlags::MaskControl.0; names[1] = "ctrl+" }
            "alt" | "opt" | "option" => { flags |= CGEventFlags::MaskAlternate.0; names[2] = "alt+" }
            "shift" => { flags |= CGEventFlags::MaskShift.0; names[3] = "shift+" }
            key => {
                let key = match key { "enter" => "return", "esc" => "escape", "backspace" => "delete", k => k };
                let found = CODES.iter().find(|(n, _)| *n == key);
                if main.is_some() || found.is_none() {
                    return Err(format!("I don't know the key {text:?}."));
                }
                main = found;
            }
        }
    }
    let (key, code) = main.ok_or(format!("I don't know the key {text:?}."))?;
    Ok(Keys { code: *code, flags, name: names.concat() + key })
}

/// Shortcuts Si never presses: they jump to something it did not choose, or end the session.
pub fn refused(name: &str) -> Option<&'static str> {
    match name {
        "cmd+tab" | "cmd+shift+tab" | "cmd+space" | "cmd+alt+space" | "ctrl+left" | "ctrl+right" | "ctrl+up" | "ctrl+down" => {
            Some("That shortcut switches to something unknown. Use open_app with a name.")
        }
        "cmd+ctrl+q" | "cmd+shift+q" | "cmd+alt+shift+q" | "cmd+alt+escape" | "cmd+alt+shift+escape" => {
            Some("Only the user may lock, log out or force quit.")
        }
        _ => None,
    }
}

fn key(keys: &Keys) {
    for down in [true, false] {
        let event = CGEvent::new_keyboard_event(None, keys.code, down);
        CGEvent::set_flags(event.as_deref(), CGEventFlags(keys.flags));
        CGEvent::post(CGEventTapLocation::HIDEventTap, event.as_deref());
        sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        assert_eq!(parse_keys("shift+Command+T").unwrap().name, "cmd+shift+t");
        assert_eq!(parse_keys("command enter").unwrap().name, "cmd+return");
        for bad in ["", "cmd", "a+b", "banana"] {
            assert!(parse_keys(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn moves() {
        assert_eq!(Move::parse("left"), Ok(Move::Key("left".into())));
        assert_eq!(Move::parse("click 500, 300"), Ok(Move::Click((500, 300))));
        assert_eq!(Move::parse("drag 1 2 1000 4"), Ok(Move::Drag((1, 2), (1000, 4))));
        for bad in ["", "click", "click 1", "click 1001 5", "click -1 5", "drag 1 2 3", "return", "cmd+q", "space", "left 5"] {
            assert!(Move::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn pictures() {
        for (text, code) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg==")] {
            assert_eq!(base64(text.as_bytes()), code);
        }
        let front = |app: &str, title: &str, site: &str| Screen { app: app.into(), title: title.into(), site: site.into(), ..Default::default() };
        assert!(!too_private(&front("Safari", "Play 2048", "play2048.co")));
        for s in [front("\u{200e}WhatsApp", "", ""), front("Safari", "Inbox (3)", ""), front("Safari", "x", "mail.google.com/gmail"), front("Mail", "", "com.apple.mail")] {
            assert!(too_private(&s), "{}", s.app);
        }
        let login = Screen { elements: vec![Element { secure: true, ..Default::default() }], ..front("Safari", "Game", "") };
        assert!(too_private(&login));
        assert!(too_private(&Screen { cut: true, ..front("Safari", "Game", "") }));
        assert!(Picture::fake(9).looks_like(&Picture::fake(12)) && !Picture::fake(9).looks_like(&Picture::fake(90)));
    }

    #[test]
    fn spots() {
        let spot = |names: &[&str], button, dialog| Spot { names: names.iter().map(|n| n.to_string()).collect(), button, dialog }.risk();
        assert_eq!(spot(&["8", "Board"], false, false), None);
        assert_eq!(spot(&["New Game"], true, false), None);
        assert_eq!(spot(&[&format!("{} Buy", "x ".repeat(90))], false, false), None, "a headline");
        assert!(spot(&[&format!("Buy {}", "x ".repeat(90))], false, false).is_some() && spot(&["8", "Pay"], false, false).is_some());
        assert_eq!(spot(&[], true, false), None);
        assert_eq!(spot(&["Continue"], true, true), Some("click Continue".into()));
        assert_eq!(spot(&["Continue"], true, false), None);
    }

    #[test]
    fn keys_never_pressed() {
        for bad in ["command tab", "cmd+space", "control left", "ctrl+cmd+q", "option+cmd+esc"] {
            assert!(refused(&parse_keys(bad).unwrap().name).is_some(), "{bad}");
        }
        for good in ["tab", "space", "cmd+t", "left", "cmd+left", "cmd+q"] {
            assert!(refused(&parse_keys(good).unwrap().name).is_none(), "{good}");
        }
    }

    #[test]
    fn who_moved_the_mouse() {
        let at = |x, y| CGPoint { x, y };
        let later = Duration::from_secs(1);
        assert!(moved(at(0.0, 0.0), at(30.0, 40.0), later));
        assert!(!moved(at(0.0, 0.0), at(20.0, 20.0), later), "a bump");
        assert!(!moved(at(0.0, 0.0), at(500.0, 0.0), Duration::from_millis(50)), "Si's own move, still on its way");
    }

    #[test]
    fn front_app() {
        let info = "\"Visual Studio Code\" ASN:0x0-0x1: (in front) \n    bundleID=\"com.microsoft.VSCode\"\n    bundle path=[ NULL ] \n    pid = 42 !signalled type=[ NULL ]";
        let f = parse_front(info).unwrap();
        assert_eq!((f.name.as_str(), f.bundle.as_str(), f.pid), ("Visual Studio Code", "com.microsoft.VSCode", 42));
        assert!(parse_front("").is_none());
    }

    #[test]
    fn long_text_is_cut_between_characters() {
        assert_eq!(tidy("héé  llo", 3), "héé…");
        assert_eq!(tidy(" a\n b ", 9), "a b");
    }
}
