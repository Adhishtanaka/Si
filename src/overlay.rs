//! The pill: one line at the bottom of the screen that shows what Dex hears and does.

use crate::voice::{HEARD, SPOKEN};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{AnyThread, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::*;
use objc2_core_foundation::CGPoint;
use objc2_foundation::*;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const HEIGHT: f64 = 40.0;
const MAX_TEXT: f64 = 440.0;
const BARS: usize = 5;
const BAR: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mood {
    /// Waiting for "Hey Dex".
    Ready,
    /// The microphone is closed.
    Off,
    Hearing,
    Busy,
    Ask,
    Good,
    Bad,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Button {
    Stop,
    /// Closes the microphone, or opens it again.
    Pause,
    Yes,
    No,
    /// Open the file with the facts, or today's log.
    Memory,
    Log,
    Settings,
    Quit,
}

#[derive(Clone, Debug)]
pub struct View {
    pub mood: Mood,
    pub text: String,
    /// Shown while the pointer rests on the pill.
    pub tip: String,
    /// Pictures of the window go to the language model.
    pub camera: bool,
    /// Private details were hidden.
    pub lock: bool,
    /// Then the pill goes back to Ready or Off.
    pub lasts: Option<Duration>,
}

impl View {
    pub fn new(mood: Mood, text: impl Into<String>) -> Self {
        Self { mood, text: text.into(), tip: String::new(), camera: false, lock: false, lasts: None }
    }
}

type OnPress = Box<dyn Fn(Button) + Send + Sync>;
/// Set once there is a pill. Without one, for example for --text, showing does nothing.
static ON_PRESS: OnceLock<OnPress> = OnceLock::new();

thread_local! {
    static PILL: RefCell<Option<Pill>> = const { RefCell::new(None) };
}

fn with_pill(f: impl FnOnce(&mut Pill) + Send + 'static) {
    if ON_PRESS.get().is_some() {
        DispatchQueue::main().exec_async(move || PILL.with_borrow_mut(|p| p.as_mut().map(f).unwrap_or(())));
    }
}

pub fn show(view: View) {
    with_pill(|p| p.show(view));
}

/// Someone started to speak. Leaves a result or a question in place.
pub fn hearing() {
    with_pill(|p| {
        if p.view.mood == Mood::Ready {
            p.show(View::new(Mood::Hearing, "Listening…"));
        }
    });
}

/// It was nothing for Dex.
pub fn not_for_me() {
    with_pill(|p| {
        if p.view.mood == Mood::Hearing {
            p.show(p.resting.clone());
        }
    });
}

/// Moves Dex's tag to a place on the screen, measured from the top left, and shows it
/// there before Dex acts. Takes 0.15 to 0.3 seconds, also with "Reduce motion": the user wants
/// to see where it goes.
pub fn point_at(at: CGPoint, what: &str) {
    if ON_PRESS.get().is_none() {
        return;
    }
    let what: String = what.chars().take(40).collect();
    let mut way = 0.0;
    DispatchQueue::main().exec_sync(|| {
        way = PILL.with_borrow_mut(|p| p.as_mut().map_or(0.0, |p| p.tag.aim(at, &format!("Dex · {}", what.trim()))));
    });
    let time = glide_time(way);
    let start = Instant::now();
    while start.elapsed() < time {
        let part = start.elapsed().as_secs_f64() / time.as_secs_f64();
        with_pill(move |p| p.tag.glide(part));
        std::thread::sleep(Duration::from_millis(16));
    }
    with_pill(|p| p.tag.glide(1.0));
}

/// Nothing when the tag is there already, so that games stay fast.
fn glide_time(way: f64) -> Duration {
    if way < 2.0 { Duration::ZERO } else { Duration::from_millis((150.0 + way / 5.0).min(300.0) as u64) }
}

/// While this lives, clicks go through the pill to what lies under it.
pub struct LetClicksThrough;

impl LetClicksThrough {
    pub fn new() -> Self {
        if ON_PRESS.get().is_some() {
            DispatchQueue::main().exec_sync(|| {
                PILL.with_borrow(|p| p.iter().for_each(|p| p.panel.setIgnoresMouseEvents(true)));
            });
            std::thread::sleep(Duration::from_millis(20)); // until the window server knows
        }
        Self
    }
}

impl Drop for LetClicksThrough {
    fn drop(&mut self) {
        // The click itself is still on its way.
        if ON_PRESS.get().is_some() {
            std::thread::sleep(Duration::from_millis(20));
        }
        with_pill(|p| p.panel.setIgnoresMouseEvents(false));
    }
}

/// Runs the pill on the main thread until the program ends.
pub fn run(on_press: impl Fn(Button) + Send + Sync + 'static) {
    let mtm = MainThreadMarker::new().expect("the pill needs the main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory); // no Dock icon
    app.setMainMenu(Some(&edit_menu(mtm)));
    PILL.set(Some(Pill::new(mtm)));
    let _ = ON_PRESS.set(Box::new(on_press));
    show(View::new(Mood::Busy, "Loading voice…"));
    app.run();
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct Handler;

    impl Handler {
        #[unsafe(method(stop:))]
        fn stop(&self, _: Option<&AnyObject>) {
            press(Button::Stop);
        }
        #[unsafe(method(pause:))]
        fn pause(&self, _: Option<&AnyObject>) {
            press(Button::Pause);
        }
        #[unsafe(method(yes:))]
        fn yes(&self, _: Option<&AnyObject>) {
            press(Button::Yes);
        }
        #[unsafe(method(no:))]
        fn no(&self, _: Option<&AnyObject>) {
            press(Button::No);
        }
        #[unsafe(method(memory:))]
        fn memory(&self, _: Option<&AnyObject>) {
            press(Button::Memory);
        }
        #[unsafe(method(log:))]
        fn log(&self, _: Option<&AnyObject>) {
            press(Button::Log);
        }
        #[unsafe(method(settings:))]
        fn settings(&self, _: Option<&AnyObject>) {
            press(Button::Settings);
        }
        #[unsafe(method(quit:))]
        fn quit(&self, _: Option<&AnyObject>) {
            press(Button::Quit);
        }
        /// A click anywhere on the pill opens a closed microphone.
        #[unsafe(method(resume:))]
        fn resume(&self, _: Option<&AnyObject>) {
            if PILL.with_borrow(|p| p.as_ref().is_some_and(|p| p.view.mood == Mood::Off)) {
                press(Button::Pause);
            }
        }
        #[unsafe(method(tick:))]
        fn tick(&self, _: Option<&AnyObject>) {
            PILL.with_borrow_mut(|p| p.as_mut().map(Pill::tick).unwrap_or(()));
        }
    }
);

fn press(button: Button) {
    if let Some(on_press) = ON_PRESS.get() {
        on_press(button);
    }
}

fn menu_item(mtm: MainThreadMarker, title: &str, action: objc2::runtime::Sel, key: &str) -> Retained<NSMenuItem> {
    unsafe { NSMenuItem::initWithTitle_action_keyEquivalent(NSMenuItem::alloc(mtm), &NSString::from_str(title), Some(action), &NSString::from_str(key)) }
}

/// Never seen, but without it Command-V does nothing in the settings.
fn edit_menu(mtm: MainThreadMarker) -> Retained<NSMenu> {
    let edit = NSMenu::new(mtm);
    for (title, action, key) in [
        ("Cut", sel!(cut:), "x"), ("Copy", sel!(copy:), "c"), ("Paste", sel!(paste:), "v"), ("Select All", sel!(selectAll:), "a"), ("Close", sel!(performClose:), "w"),
    ] {
        edit.addItem(&menu_item(mtm, title, action, key));
    }
    let (menu, first) = (NSMenu::new(mtm), NSMenuItem::new(mtm));
    first.setSubmenu(Some(&edit));
    menu.addItem(&first);
    menu
}

/// A panel that never takes the focus, on all desktops and above all windows.
fn floating_panel(mtm: MainThreadMarker) -> Retained<NSPanel> {
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
        NSPanel::alloc(mtm),
        NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(200.0, HEIGHT)),
        // Never takes the keyboard from the app in front.
        NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
        NSBackingStoreType::Buffered,
        false,
    );
    panel.setLevel(NSStatusWindowLevel);
    panel.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    panel.setHidesOnDeactivate(false);
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    // It can show private text, so it stays out of recordings and shared screens.
    panel.setSharingType(NSWindowSharingType::None);
    panel
}

const RING: f64 = 22.0;
const TAG: f64 = 22.0;

/// The small sign that shows where Dex clicks and types: a ring with a label at its lower right.
struct Tag {
    panel: Retained<NSPanel>,
    ring: Retained<NSView>,
    back: Retained<NSView>,
    label: Retained<NSTextField>,
    from: NSPoint,
    to: NSPoint,
    fading: bool,
}

impl Tag {
    fn new(mtm: MainThreadMarker) -> Self {
        let panel = floating_panel(mtm);
        panel.setIgnoresMouseEvents(true);
        let content = NSView::new(mtm);
        panel.setContentView(Some(&content));
        let layered = |radius: f64| {
            let view = NSView::new(mtm);
            view.setWantsLayer(true);
            if let Some(layer) = view.layer() {
                layer.setCornerRadius(radius);
            }
            content.addSubview(&view);
            view
        };
        let coral = NSColor::colorWithSRGBRed_green_blue_alpha(1.0, 0.42, 0.24, 1.0).CGColor(); // as the app icon
        let ring = layered(RING / 2.0);
        if let Some(layer) = ring.layer() {
            layer.setBorderWidth(3.0);
            layer.setBorderColor(Some(&coral));
        }
        let back = layered(TAG / 2.0);
        if let Some(layer) = back.layer() {
            layer.setBackgroundColor(Some(&coral));
        }
        let label = NSTextField::labelWithString(ns_string!(""), mtm);
        label.setFont(Some(&NSFont::systemFontOfSize_weight(12.0, unsafe { NSFontWeightSemibold })));
        label.setTextColor(Some(&NSColor::blackColor())); // white is hard to read on it
        back.addSubview(&label);
        Self { panel, ring, back, label, from: NSPoint::ZERO, to: NSPoint::ZERO, fading: false }
    }

    /// Sets the text and the goal, and returns how far it is. `at` counts from the top left of the first screen.
    fn aim(&mut self, at: CGPoint, text: &str) -> f64 {
        let mtm = MainThreadMarker::from(&*self.panel);
        self.label.setStringValue(&NSString::from_str(text));
        self.label.sizeToFit();
        let words = self.label.frame().size;
        let width = words.width + 16.0;
        let size = NSSize::new(RING + width, RING + TAG);
        let screens = NSScreen::screens(mtm);
        let Some(first) = screens.firstObject() else { return 0.0 };
        let point = NSPoint::new(at.x, first.frame().size.height - at.y);
        let right = screens
            .iter()
            .map(|s| s.frame())
            .find(|f| point.x >= f.origin.x && point.x < f.origin.x + f.size.width)
            .map_or(f64::MAX, |f| f.origin.x + f.size.width);
        // At the right edge the label goes to the left of the ring.
        let left_side = point.x + RING / 2.0 + width > right;
        let (ring_x, back_x) = if left_side { (width, 0.0) } else { (0.0, RING) };
        self.ring.setFrame(NSRect::new(NSPoint::new(ring_x, TAG), NSSize::new(RING, RING)));
        self.back.setFrame(NSRect::new(NSPoint::new(back_x, 0.0), NSSize::new(width, TAG)));
        self.label.setFrameOrigin(NSPoint::new(8.0, (TAG - words.height) / 2.0));
        self.to = NSPoint::new(point.x - ring_x - RING / 2.0, point.y - TAG - RING / 2.0);
        // It starts where it was; the first time at the pointer.
        self.from = if self.panel.isVisible() && !self.fading {
            self.panel.frame().origin
        } else {
            let pointer = NSEvent::mouseLocation();
            NSPoint::new(pointer.x - ring_x - RING / 2.0, pointer.y - TAG - RING / 2.0)
        };
        self.fading = false;
        self.panel.setAlphaValue(1.0);
        self.panel.setFrame_display(NSRect::new(self.from, size), true);
        self.panel.orderFrontRegardless();
        (self.to.x - self.from.x).hypot(self.to.y - self.from.y)
    }

    /// `part` of the way to the goal, slowing down at the end.
    fn glide(&self, part: f64) {
        let done = 1.0 - (1.0 - part).powi(3);
        let between = |a: f64, b: f64| a + (b - a) * done;
        self.panel.setFrameOrigin(NSPoint::new(between(self.from.x, self.to.x), between(self.from.y, self.to.y)));
    }
}

/// The task is over.
fn fade_tag() {
    std::thread::spawn(|| {
        for step in (0..12).rev() {
            with_pill(move |p| {
                if p.tag.fading {
                    p.tag.panel.setAlphaValue(f64::from(step) / 12.0);
                    if step == 0 {
                        p.tag.panel.orderOut(None);
                        p.tag.fading = false;
                    }
                }
            });
            std::thread::sleep(Duration::from_millis(20));
        }
    });
}

/// The height of the pill's lower edge: above the Dock, and also clear of one that is hidden
/// and slides in when the pointer comes near.
fn lower_edge(screen: f64, visible: f64) -> f64 {
    (visible + 24.0).max(screen + 76.0) // 76 points are about 1.5 cm
}

struct Pill {
    tag: Tag,
    panel: Retained<NSPanel>,
    glass: Retained<NSGlassEffectView>,
    content: Retained<NSView>,
    bars: Vec<Retained<NSView>>,
    camera: Retained<NSImageView>,
    lock: Retained<NSImageView>,
    label: Retained<NSTextField>,
    yes: Retained<NSButton>,
    no: Retained<NSButton>,
    pause: Retained<NSButton>,
    stop: Retained<NSButton>,
    /// The icon in the menu bar, and the line in its menu that turns the microphone on and off.
    status: Retained<NSStatusItem>,
    listens: Retained<NSMenuItem>,
    handler: Retained<Handler>,
    timer: Option<Retained<NSTimer>>,
    view: View,
    since: Instant,
    /// The last Ready or Off view.
    resting: View,
    /// The height of the bars, which follows the sound smoothly.
    level: f64,
}

impl Pill {
    fn new(mtm: MainThreadMarker) -> Self {
        let handler: Retained<Handler> = unsafe { msg_send![super(Handler::alloc(mtm).set_ivars(())), init] };
        let target: &AnyObject = &handler;
        let panel = floating_panel(mtm);
        panel.setBecomesKeyOnlyIfNeeded(true);
        panel.setAllowsToolTipsWhenApplicationIsInactive(true);
        panel.setHasShadow(true);

        let glass = NSGlassEffectView::new(mtm);
        glass.setCornerRadius(HEIGHT / 2.0);
        let content = NSView::new(mtm);
        glass.setContentView(Some(&content));
        panel.setContentView(Some(&glass));

        let bars: Vec<_> = (0..BARS)
            .map(|_| {
                let bar = NSView::new(mtm);
                bar.setWantsLayer(true);
                if let Some(layer) = bar.layer() {
                    layer.setCornerRadius(BAR / 2.0);
                }
                content.addSubview(&bar);
                bar
            })
            .collect();
        let icon = |symbol: &str, name: &str, color: &NSColor| {
            let name = NSString::from_str(name);
            let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(symbol), Some(&name));
            let view = NSImageView::new(mtm);
            view.setImage(image.as_deref());
            view.setContentTintColor(Some(color));
            view.setToolTip(Some(&name));
            content.addSubview(&view);
            view
        };
        let camera = icon("camera.fill", "Pictures of this window go to the language model", &NSColor::systemOrangeColor());
        let lock = icon("lock.fill", "Private details are hidden from the language model", &NSColor::secondaryLabelColor());

        let label = NSTextField::labelWithString(ns_string!(""), mtm);
        label.setFont(Some(&NSFont::systemFontOfSize_weight(13.0, unsafe { NSFontWeightMedium })));
        label.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        label.setUsesSingleLineMode(true);
        content.addSubview(&label);

        let text_button = |title: &str, action| {
            let button = unsafe { NSButton::buttonWithTitle_target_action(&NSString::from_str(title), Some(target), Some(action), mtm) };
            content.addSubview(&button);
            button
        };
        let yes = text_button("Yes", sel!(yes:));
        yes.setBezelColor(Some(&NSColor::controlAccentColor()));
        let no = text_button("No", sel!(no:));
        let icon_button = |symbol: &str, name: &str, action| {
            let button = unsafe { NSButton::buttonWithTitle_target_action(ns_string!(""), Some(target), Some(action), mtm) };
            button.setBordered(false);
            set_icon(&button, symbol, name);
            content.addSubview(&button);
            button
        };
        let pause = icon_button("pause.fill", "Stop listening", sel!(pause:));
        let stop = icon_button("xmark", "Stop the task", sel!(stop:));

        let click = unsafe { NSClickGestureRecognizer::initWithTarget_action(NSClickGestureRecognizer::alloc(mtm), Some(target), Some(sel!(resume:))) };
        click.setDelaysPrimaryMouseButtonEvents(false);
        content.addGestureRecognizer(&click);
        let menu = NSMenu::new(mtm);
        let item = |title: &str, action, key: &str| {
            let item = menu_item(mtm, title, action, key);
            unsafe { item.setTarget(Some(target)) };
            menu.addItem(&item);
            item
        };
        let listens = item("Listen for “Hey Dex”", sel!(pause:), "");
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        item("Settings…", sel!(settings:), ",");
        item("Open memory", sel!(memory:), "");
        item("Open log", sel!(log:), "");
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        item("Quit Dexter", sel!(quit:), "q");
        let status = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
        status.setMenu(Some(&menu));
        let icon = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(include_bytes!("../app/menubar.png")));
        if let (Some(button), Some(icon)) = (status.button(mtm), icon) {
            icon.setTemplate(true); // black or white, as the menu bar needs it
            icon.setSize(NSSize::new(32.0, 32.0 * 44.0 / 96.0));
            icon.setAccessibilityDescription(Some(ns_string!("Dexter")));
            button.setImage(Some(&icon));
        }
        unsafe {
            content.setMenu(Some(&menu));
            label.setMenu(Some(&menu));
        }

        let view = View::new(Mood::Busy, "");
        Self {
            tag: Tag::new(mtm), panel, glass, content, bars, camera, lock, label, yes, no, pause, stop, status, listens, handler,
            timer: None, resting: view.clone(), view, since: Instant::now(), level: 0.0,
        }
    }

    fn show(&mut self, view: View) {
        if matches!(view.mood, Mood::Ready | Mood::Off) {
            self.resting = view.clone();
        }
        self.view = view;
        self.since = Instant::now();
        let mood = self.view.mood;
        // The tag stays while Dex thinks, asks or listens in the middle of a task.
        if !matches!(mood, Mood::Busy | Mood::Ask | Mood::Hearing) && self.tag.panel.isVisible() && !self.tag.fading {
            self.tag.fading = true;
            fade_tag();
        }

        self.label.setStringValue(&NSString::from_str(&self.view.text.replace('\n', " ")));
        let tip = Some(&self.view.tip).filter(|t| !t.is_empty()).map(|t| NSString::from_str(t));
        self.label.setToolTip(tip.as_deref());
        let color = match mood {
            Mood::Ready => NSColor::secondaryLabelColor(),
            Mood::Off => NSColor::tertiaryLabelColor(),
            Mood::Hearing => NSColor::systemBlueColor(),
            Mood::Busy => NSColor::controlAccentColor(),
            Mood::Ask => NSColor::systemOrangeColor(),
            Mood::Good => NSColor::systemGreenColor(),
            Mood::Bad => NSColor::systemRedColor(),
        };
        for bar in &self.bars {
            if let Some(layer) = bar.layer() {
                layer.setBackgroundColor(Some(&color.CGColor()));
            }
        }
        let (symbol, name) = if mood == Mood::Off { ("play.fill", "Listen again") } else { ("pause.fill", "Stop listening") };
        set_icon(&self.pause, symbol, name);
        let on = self.resting.mood == Mood::Ready;
        self.listens.setState(if on { NSControlStateValueOn } else { NSControlStateValueOff });
        if let Some(button) = self.status.button(MainThreadMarker::from(&*self.panel)) {
            button.setAppearsDisabled(!on);
            button.setToolTip(Some(if on { ns_string!("Dexter is listening") } else { ns_string!("Dexter is not listening") }));
        }
        self.layout();
        self.panel.orderFrontRegardless();
        self.tick();
        if self.moves() && self.timer.is_none() {
            let target: &AnyObject = &self.handler;
            let timer = unsafe { NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(1.0 / 30.0, target, sel!(tick:), None, true) };
            // Common modes: also while a menu is open.
            unsafe { NSRunLoop::mainRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes) };
            self.timer = Some(timer);
        }
    }

    /// Ready and Off stand still and cost nothing.
    fn moves(&self) -> bool {
        !matches!(self.view.mood, Mood::Ready | Mood::Off)
    }

    fn layout(&self) {
        let mood = self.view.mood;
        self.label.sizeToFit();
        let text = self.label.frame().size;
        let width = text.width.min(MAX_TEXT);
        let mut x = 16.0 + BARS as f64 * BAR * 2.0 + 8.0;
        for (icon, visible) in [(&self.camera, self.view.camera), (&self.lock, self.view.lock)] {
            icon.setHidden(!visible);
            if visible {
                icon.setFrame(NSRect::new(NSPoint::new(x, (HEIGHT - 18.0) / 2.0), NSSize::new(20.0, 18.0)));
                x += 25.0;
            }
        }
        self.label.setFrame(NSRect::new(NSPoint::new(x, (HEIGHT - text.height) / 2.0), NSSize::new(width, text.height)));
        x += width + 10.0;
        let working = matches!(mood, Mood::Busy | Mood::Good | Mood::Bad) && self.view.lasts.is_none() && self.resting.mood != Mood::Busy;
        for (button, visible, size) in [
            (&self.yes, mood == Mood::Ask, 52.0),
            (&self.no, mood == Mood::Ask, 52.0),
            (&self.pause, mood != Mood::Ask && self.resting.mood != Mood::Busy, 24.0),
            (&self.stop, working || mood == Mood::Ask, 24.0),
        ] {
            button.setHidden(!visible);
            if visible {
                button.setFrame(NSRect::new(NSPoint::new(x, (HEIGHT - 24.0) / 2.0), NSSize::new(size, 24.0)));
                x += size + 4.0;
            }
        }
        let size = NSSize::new((x + 8.0).round(), HEIGHT);
        let mtm = MainThreadMarker::from(&*self.panel);
        if let Some(screen) = NSScreen::mainScreen(mtm) {
            let area = screen.visibleFrame();
            let origin = NSPoint::new((area.origin.x + (area.size.width - size.width) / 2.0).round(), lower_edge(screen.frame().origin.y, area.origin.y));
            self.panel.setFrame_display(NSRect::new(origin, size), true);
        }
        let all = NSRect::new(NSPoint::new(0.0, 0.0), size);
        self.glass.setFrame(all);
        self.content.setFrame(all);
    }

    fn tick(&mut self) {
        if self.view.lasts.is_some_and(|l| self.since.elapsed() > l) {
            return self.show(self.resting.clone());
        }
        let spoken = SPOKEN.get();
        let target = if spoken > 0.0 {
            spoken * 5.0
        } else if self.view.mood == Mood::Hearing {
            HEARD.get() * 12.0
        } else {
            0.0
        };
        // Up at once, down slowly, as a voice sounds.
        self.level = f64::from(target.min(1.0)).max(self.level * 0.85);
        let time = self.since.elapsed().as_secs_f64();
        let still = NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion();
        let working = self.view.mood == Mood::Busy;
        for (i, bar) in self.bars.iter().enumerate() {
            let height = bar_height(i, time, self.level, working && !still);
            // With "Reduce motion" on, the dots fade in turn instead of moving.
            bar.setAlphaValue(if working && still { 0.6 + 0.4 * (time * 4.0 - i as f64 * 0.9).sin() } else { 1.0 });
            let x = 16.0 + i as f64 * BAR * 2.0;
            bar.setFrame(NSRect::new(NSPoint::new(x, (HEIGHT - height) / 2.0), NSSize::new(BAR, height)));
        }
        if !self.moves()
            && let Some(timer) = self.timer.take()
        {
            timer.invalidate();
        }
    }
}

/// The middle bars are the tallest. While Dex works in silence, a small wave runs through them.
fn bar_height(i: usize, time: f64, level: f64, working: bool) -> f64 {
    const SHAPE: [f64; BARS] = [0.5, 0.8, 1.0, 0.7, 0.45];
    let phase = i as f64 * 0.9;
    let voice = level * SHAPE[i] * (0.75 + 0.25 * (time * 14.0 + phase * 2.0).sin()) * 20.0;
    let wave = if working { 3.5 * (1.0 + (time * 5.0 - phase).sin()) } else { 0.0 };
    (BAR + voice.max(wave)).min(24.0)
}

fn set_icon(button: &NSButton, symbol: &str, name: &str) {
    let name = NSString::from_str(name);
    let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(symbol), Some(&name));
    button.setImage(image.as_deref());
    button.setToolTip(Some(&name));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stays_clear_of_the_dock() {
        assert_eq!(lower_edge(0.0, 0.0), 76.0, "a hidden Dock");
        assert_eq!(lower_edge(0.0, 90.0), 114.0, "a visible Dock");
        assert_eq!(lower_edge(-900.0, -900.0), -824.0, "a screen below the first one");
    }

    #[test]
    fn the_tag_is_quick() {
        assert_eq!([0.0, 100.0, 5000.0].map(|way| glide_time(way).as_millis()), [0, 170, 300]);
    }

    #[test]
    fn bars_follow_the_sound() {
        for i in 0..BARS {
            assert_eq!(bar_height(i, 1.0, 0.0, false), BAR, "silence stands still");
            assert!(bar_height(i, 1.0, 1.0, false) > bar_height(i, 1.0, 0.2, false));
            assert!((0..100).all(|t| (BAR..=24.0).contains(&bar_height(i, f64::from(t) / 10.0, 1.0, true))));
        }
    }
}
