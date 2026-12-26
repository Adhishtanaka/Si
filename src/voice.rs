//! Ears and mouth: microphone -> VAD -> wake word -> speech to text, and Pocket TTS -> speaker.

use block2::RcBlock;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use objc2::rc::Retained;
use objc2_avf_audio::*;
use sherpa_onnx::*;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RATE: i32 = 16_000;
const VAD_WINDOW: usize = 512;
/// Half a second of audio kept from before each sentence.
const LEAD_IN: usize = RATE as usize / 2;
/// The silence that ends a sentence. Shorter pauses happen in the middle of a request.
const END_SILENCE: f32 = 0.6;
/// After this silence, speech to text may already start.
const SHORT_SILENCE: f32 = 0.3;
const MAX_SPEECH: f32 = 20.0;
const ECHO_TAIL: Duration = Duration::from_millis(300);

/// How loud the microphone and Dex's own voice are now, for the moving bars.
pub static HEARD: Level = Level(AtomicU32::new(0));
pub static SPOKEN: Level = Level(AtomicU32::new(0));

pub struct Level(AtomicU32);

impl Level {
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    fn set(&self, samples: &[f32]) {
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        self.0.store(rms.to_bits(), Ordering::Relaxed);
    }
}

// ---- What was said -------------------------------------------------------

/// Lowercase words with the byte offset where each one ends.
fn words(text: &str) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut word = String::new();
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        } else if c != '\'' && c != '’' && !word.is_empty() {
            out.push((std::mem::take(&mut word), i));
        }
    }
    if !word.is_empty() {
        out.push((word, text.len()));
    }
    out
}

fn plain(text: &str) -> Vec<String> {
    words(text).into_iter().map(|(w, _)| w).collect()
}

/// The text after the wake phrase; None when the text does not start with one.
pub fn after_wake(text: &str, wake: &[String]) -> Option<String> {
    let heard = words(text);
    wake.iter().find_map(|phrase| {
        let phrase = plain(phrase);
        let matches = !phrase.is_empty()
            && heard.len() >= phrase.len()
            && phrase.iter().zip(&heard).all(|(p, (h, _))| p == h);
        matches.then(|| {
            let rest = text[heard[phrase.len() - 1].1..].trim_start_matches(|c: char| !c.is_alphanumeric()).trim_end();
            // "Hey Dex, hey Dex" is still only the name.
            after_wake(rest, wake).filter(String::is_empty).unwrap_or_else(|| rest.to_string())
        })
    })
}

/// What follows "Hey Dex" when the wake word model heard it. The text must agree, near its start,
/// but may spell the name in a new way. None: it was something else.
pub fn after_name(text: &str, wake: &[String]) -> Option<String> {
    let heard = words(text);
    let starts = std::iter::once(0).chain(heard.iter().map(|(_, end)| *end)).take(4);
    if let Some(rest) = starts.filter_map(|at| after_wake(&text[at..], wake)).next() {
        return Some(rest);
    }
    let name = |w: &str| w.len() <= 7 && (w.starts_with('d') || ["x", "cks", "ks", "gs"].iter().any(|end| w.ends_with(end)));
    match &heard[..] {
        [(hey, _), (dex, end), ..] if ["hey", "hay", "hi", "hei"].contains(&hey.as_str()) && name(dex) => {
            Some(text[*end..].trim_start_matches(|c: char| !c.is_alphanumeric()).trim_end().into())
        }
        [(one, _)] if one.starts_with('h') && name(one) => Some(String::new()),
        _ => None,
    }
}

/// "Stop", "no, stop it please": yes. "Stop the music": no, that is a task.
pub fn is_stop(text: &str) -> bool {
    const STOP: [&str; 4] = ["stop", "cancel", "abort", "nevermind"];
    const AROUND: [&str; 11] =
        ["it", "that", "please", "now", "no", "oh", "okay", "ok", "hey", "just", "dex"];
    let said = plain(text).join(" ").replace("never mind", "nevermind").replace("forget it", "nevermind").replace("hold on", "stop");
    let said: Vec<&str> = said.split_whitespace().collect();
    said.iter().any(|w| STOP.contains(w))
        && said.iter().all(|w| STOP.contains(w) || AROUND.contains(w))
}

/// "Mute", "turn off your mic", "close listening": closes the microphone.
pub fn is_pause(text: &str) -> bool {
    const FILLERS: [&str; 16] = ["please", "can", "could", "you", "your", "the", "my", "now", "just", "okay", "ok", "dex", "to", "me", "yourself", "hey"];
    const CLOSE: [&str; 10] = ["mute", "close", "stop", "pause", "turn off", "switch off", "shut off", "disable", "cut", "end"];
    let said: Vec<String> = plain(text).into_iter().filter(|w| !FILLERS.contains(&w.as_str())).map(|w| if ["mike", "microphone", "mics"].contains(&w.as_str()) { "mic".into() } else { w }).collect();
    let said = said.join(" ").replace("turn mic off", "turn off mic").replace("switch mic off", "switch off mic");
    ["mute", "go sleep", "mic off"].contains(&said.as_str()) || said.rsplit_once(' ').is_some_and(|(verb, what)| CLOSE.contains(&verb) && ["mic", "listening"].contains(&what))
}

pub fn is_quit(text: &str) -> bool {
    ["quit", "quit yourself", "close yourself"].contains(&plain(text).join(" ").as_str())
}

/// Ends the conversation without an answer.
pub fn is_bye(text: &str) -> bool {
    ["goodbye", "good bye", "bye", "thanks", "thank you", "no thanks", "no thank you", "thats all", "that is all", "nothing", "never mind", "nevermind"]
        .contains(&plain(text).join(" ").as_str())
}

pub fn is_fresh_start(text: &str) -> bool {
    ["new conversation", "start a new conversation", "start over", "forget this conversation"].contains(&plain(text).join(" ").as_str())
}

/// "Uh-huh": the listener wants Dex to go on. Speech to text writes such sounds in many
/// ways, so over a reply any single word counts, unless people interrupt with it.
pub fn is_go_on(text: &str, over_reply: bool) -> bool {
    const GO_ON: [&str; 17] =
        ["oh", "yeah", "yes", "yep", "ok", "okay", "right", "sure", "wow", "nice", "cool", "great", "good", "i", "see", "got", "it"];
    const INTERRUPTS: [&str; 14] =
        ["no", "nope", "wait", "why", "how", "what", "who", "when", "where", "which", "enough", "again", "louder", "repeat"];
    // "Hmm", "uh", "mhm", "aha", "haha"
    let sound = |w: &str| w.chars().all(|c| "hmua".contains(c));
    let said = plain(text);
    match &said[..] {
        [one] if over_reply => !INTERRUPTS.contains(&one.as_str()),
        _ => said.len() <= 4 && said.iter().all(|w| sound(w) || GO_ON.contains(&w.as_str())),
    }
}

/// Ends where no request ends, as "open the": the user only paused.
pub fn is_unfinished(text: &str) -> bool {
    const MORE: [&str; 12] = ["uh", "um", "the", "an", "and", "my", "or", "to", "of", "then", "your", "with"];
    plain(text).last().is_some_and(|w| MORE.contains(&w.as_str()))
}

/// Only a clear yes counts; "yeah no" and anything unexpected do not.
pub fn is_yes(text: &str) -> bool {
    const YES: [&str; 9] = ["yes", "yeah", "yep", "yup", "sure", "okay", "ok", "confirm", "goahead"];
    const AROUND: [&str; 4] = ["please", "do", "it", "dex"];
    let said = plain(text).join(" ").replace("go ahead", "goahead").replace("do it", "do it yes");
    let said: Vec<&str> = said.split_whitespace().collect();
    said.iter().any(|w| YES.contains(w))
        && said.iter().all(|w| YES.contains(w) || AROUND.contains(w))
}

pub fn is_no(text: &str) -> bool {
    matches!(plain(text)[..], [ref no, ..] if ["no", "nope", "dont"].contains(&no.as_str()))
}

/// "No, the other one": a no that says what to do instead. In doubt it is only a no.
pub fn names_another(text: &str) -> bool {
    const INSTEAD: [&str; 11] = ["use", "other", "another", "instead", "rather", "pick", "choose", "try", "take", "one", "select"];
    const AGAINST: [&str; 12] = ["no", "not", "dont", "never", "leave", "stop", "skip", "forget", "cancel", "nothing", "none", "without"];
    let said = plain(text);
    let rest = said.get(1..).unwrap_or_default();
    said.first().is_some_and(|w| w != "dont") && rest.iter().any(|w| INSTEAD.contains(&w.as_str())) && !rest.iter().any(|w| AGAINST.contains(&w.as_str()))
}

// ---- Speech to text ------------------------------------------------------

/// Hears only "Hey Dex" and "stop", on this Mac. Everything else needs the online service.
pub struct Spotter(KeywordSpotter);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spotted {
    pub wake: bool,
    pub stop: bool,
}

/// The words in the pieces the model knows, how much they are preferred, and how sure it must be.
const KEYWORDS: &str = "▁HE Y ▁DE X :1.5 #0.1 @WAKE
▁HE Y ▁DE CK S :1.5 #0.1 @WAKE
▁HE Y ▁DE X TER :1.5 #0.1 @WAKE
▁HA Y ▁DE X :1.5 #0.1 @WAKE
▁HE Y ▁DA X :1.5 #0.1 @WAKE
▁ST O P :1.5 #0.1 @STOP
▁NEVER ▁MIN D :1.5 #0.1 @STOP
▁CAN CE L :1.5 #0.1 @STOP
";

impl Spotter {
    pub fn load(models: &str) -> Result<Self, String> {
        let file = |name: &str| Some(format!("{models}/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/{name}"));
        let mut config = KeywordSpotterConfig { max_active_paths: 8, keywords_buf: Some(KEYWORDS.into()), ..Default::default() };
        config.model_config.transducer = OnlineTransducerModelConfig {
            encoder: file("encoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
            decoder: file("decoder-epoch-12-avg-2-chunk-16-left-64.onnx"),
            joiner: file("joiner-epoch-12-avg-2-chunk-16-left-64.onnx"),
        };
        config.model_config.tokens = file("tokens.txt");
        KeywordSpotter::create(&config).map(Self).ok_or_else(|| "Could not load the wake word model. Run ./setup.sh first.".into())
    }

    pub fn hear(&self, audio: &[f32]) -> Spotted {
        let stream = self.0.create_stream();
        // The model needs some silence around the words.
        for part in [&[0.0; RATE as usize / 2][..], audio, &[0.0; RATE as usize]] {
            stream.accept_waveform(RATE, part);
        }
        let mut spotted = Spotted::default();
        while self.0.is_ready(&stream) {
            self.0.decode(&stream);
            let word = self.0.get_result(&stream).map(|r| r.keyword).unwrap_or_default();
            if !word.is_empty() {
                spotted.wake |= word == "WAKE";
                spotted.stop |= word == "STOP";
                self.0.reset(&stream);
            }
        }
        spotted
    }
}

/// So short that "stop" is all that was said.
pub fn is_short(audio: &[f32]) -> bool {
    audio.len() < LEAD_IN + seconds(1.4)
}

/// Speech to text writes noises as "[buzzer]" or "(music)". They are no answer to a question.
fn without_noises(text: &str) -> String {
    let mut depth = 0;
    let spoken = text.chars().filter(|c| match c {
        '[' | '(' => { depth += 1; false }
        ']' | ')' => { depth -= 1; false }
        _ => depth <= 0,
    });
    spoken.collect::<String>().trim().to_string()
}

/// None until the user has answered macOS.
pub fn mic_allowed() -> Option<bool> {
    let answer = unsafe { AVAudioApplication::sharedInstance().recordPermission() };
    (answer != AVAudioApplicationRecordPermission::Undetermined).then_some(answer == AVAudioApplicationRecordPermission::Granted)
}

/// Lets macOS ask for the microphone and waits for the answer.
pub fn ask_for_mic() {
    if mic_allowed().is_none() {
        let (tx, answer) = channel();
        unsafe { AVAudioApplication::requestRecordPermissionWithCompletionHandler(&RcBlock::new(move |_| { let _ = tx.send(()); })) };
        let _ = answer.recv_timeout(Duration::from_secs(120));
    }
}

/// Speech to text by an online service. Gets only what may have been said to Dex.
pub fn transcribe_online(url: &str, key: &str, samples: &[f32]) -> Result<String, String> {
    if samples.is_empty() {
        return Ok(String::new());
    }
    const BOUNDARY: &str = "c-voice-agent-audio-boundary";
    let mut body = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend(wav(samples));
    body.extend(format!("\r\n--{BOUNDARY}--\r\n").into_bytes());
    let mut response = crate::brain::HTTP
        .post(url)
        .config()
        .timeout_global(Some(Duration::from_secs(8)))
        .build()
        .header("Authorization", format!("Bearer {key}"))
        .header("Content-Type", format!("multipart/form-data; boundary={BOUNDARY}"))
        .send(&body[..])
        .map_err(|e| e.to_string())?;
    let status = response.status();
    let answer = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("error {status}: {answer}"));
    }
    serde_json::from_str::<serde_json::Value>(&answer)
        .ok()
        .and_then(|v| Some(without_noises(v["text"].as_str()?)))
        // It sometimes takes accented English or a noise for another language and writes, say, Hindi.
        .map(|t| if t.chars().any(|c| c.is_ascii_alphanumeric()) { t } else { String::new() })
        .ok_or_else(|| "unreadable answer".into())
}

/// A 16-bit mono WAV file.
fn wav(samples: &[f32]) -> Vec<u8> {
    let size = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + size as usize);
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1u16, 1].map(u16::to_le_bytes).concat()); // PCM, mono
    out.extend((RATE as u32).to_le_bytes());
    out.extend((RATE as u32 * 2).to_le_bytes());
    out.extend([2u16, 16].map(u16::to_le_bytes).concat());
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    out.extend(samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    out
}

/// Cuts 16 kHz audio into spoken sentences.
pub struct Segmenter {
    vad: VoiceActivityDetector,
    pending: Vec<f32>,
    /// Recent audio the detector has seen, and how many samples came before it.
    recent: Vec<f32>,
    dropped: usize,
    /// Start and end of what was said before the current pause.
    open: Option<(usize, usize)>,
}

impl Segmenter {
    pub fn load(models: &str) -> Result<Self, String> {
        let config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(format!("{models}/silero_vad.onnx")),
                threshold: 0.5,
                min_silence_duration: SHORT_SILENCE,
                min_speech_duration: 0.1,
                window_size: VAD_WINDOW as i32,
                max_speech_duration: MAX_SPEECH,
            },
            sample_rate: RATE,
            num_threads: 1,
            ..Default::default()
        };
        let vad = VoiceActivityDetector::create(&config, 30.0)
            .ok_or("Could not load the voice detector. Run ./setup.sh first.")?;
        Ok(Self { vad, pending: Vec::new(), recent: Vec::new(), dropped: 0, open: None })
    }

    pub fn feed(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let whole = self.pending.len() / VAD_WINDOW * VAD_WINDOW;
        let mut out = Vec::new();
        for window in self.pending.drain(..whole).collect::<Vec<_>>().chunks(VAD_WINDOW) {
            self.vad.accept_waveform(window);
            self.recent.extend_from_slice(window);
            self.take();
            let Some((start, end)) = self.open else { continue };
            let silence = self.dropped + self.recent.len() - end;
            if (!self.vad.detected() && silence >= seconds(END_SILENCE)) || end - start >= seconds(MAX_SPEECH) {
                out.extend(self.paused());
                self.open = None;
            }
        }
        // Enough for the longest sentence, its pauses and its lead-in.
        let extra = self.recent.len().saturating_sub(seconds(2.0 * MAX_SPEECH + 5.0));
        self.recent.drain(..extra);
        self.dropped += extra;
        out
    }

    #[cfg(test)]
    pub fn finish(&mut self) -> Vec<Vec<f32>> {
        self.vad.flush();
        self.take();
        let last = self.paused();
        self.open = None;
        last.into_iter().collect()
    }

    /// Joins what the detector found to what was said before a short pause.
    fn take(&mut self) {
        while let Some(segment) = self.vad.front() {
            let start = segment.start().max(0) as usize;
            self.open = Some((self.open.map_or(start, |(first, _)| first), start + segment.samples().len()));
            self.vad.pop();
        }
    }

    /// What was said, while the speaker makes a pause that may be the end.
    pub fn paused(&self) -> Option<Vec<f32>> {
        let (start, end) = self.open.filter(|_| !self.vad.detected())?;
        let at = |n: usize| n.saturating_sub(self.dropped).min(self.recent.len());
        // The detector notices speech late and would cut off the "Hey".
        Some(self.recent[at(start).saturating_sub(LEAD_IN)..at(end)].to_vec())
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.recent.clear();
        self.dropped = 0;
        self.open = None;
        self.vad.reset();
        self.vad.clear();
    }

    pub fn hearing_speech(&self) -> bool {
        self.vad.detected() || self.open.is_some()
    }
}

fn seconds(n: f32) -> usize {
    (n * RATE as f32) as usize
}

/// The default microphone as mono 16 kHz audio. Recording stops on drop.
pub struct Mic {
    source: Source,
    chunks: Receiver<(Vec<f32>, Instant)>,
    resampler: Option<LinearResampler>,
}

enum Source {
    Plain { _stream: cpal::Stream },
    /// macOS removes from it what the Mac itself plays.
    EchoFree(Retained<AVAudioEngine>, Sender<(Vec<f32>, Instant)>),
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Source::EchoFree(engine, _) = self {
            unsafe {
                engine.inputNode().removeTapOnBus(0);
                engine.stop();
            }
        }
    }
}

impl Mic {
    /// A microphone that does not hear the Mac's own sound, so Dex can listen while it talks.
    pub fn open_echo_free() -> Result<Self, String> {
        let (tx, chunks) = channel();
        let engine = unsafe { AVAudioEngine::new() };
        unsafe {
            let input = engine.inputNode();
            input.setVoiceProcessingEnabled_error(true).map_err(|e| e.localizedDescription().to_string())?;
            // Dex listens all the time: music must not stay turned down.
            input.setVoiceProcessingOtherAudioDuckingConfiguration(AVAudioVoiceProcessingOtherAudioDuckingConfiguration {
                enableAdvancedDucking: false.into(),
                duckingLevel: AVAudioVoiceProcessingOtherAudioDuckingLevel::Min,
            });
        }
        // From here on, dropping it cleans up.
        let source = Source::EchoFree(engine.clone(), tx.clone());
        let rate = listen(&engine, tx)?;
        Self::new(source, chunks, rate)
    }

    /// The microphone as it is. Audio recorded while `muted` is set arrives as an
    /// empty piece. This is decided while recording: by the time it is read, Dex
    /// may be silent again.
    pub fn open(muted: Arc<AtomicBool>) -> Result<Self, String> {
        let device = cpal::default_host().default_input_device().ok_or("No microphone found.")?;
        let supported = device.default_input_config().map_err(|e| e.to_string())?;
        let channels = supported.channels() as usize;
        let rate = supported.sample_rate() as i32;
        let (tx, chunks) = channel();
        // CoreAudio always offers f32.
        let stream = device
            .build_input_stream(
                supported.config(),
                move |data: &[f32], _: &_| {
                    // shortcut: takes the first channel, change if an interface has its mic on another.
                    let heard = if muted.load(Ordering::SeqCst) { &[] } else { data };
                    let _ = tx.send((heard.iter().step_by(channels).copied().collect(), Instant::now()));
                },
                |e| eprintln!("Microphone: {e}"),
                None,
            )
            .map_err(|e| format!("Could not open the microphone: {e}"))?;
        stream.play().map_err(|e| e.to_string())?;
        Self::new(Source::Plain { _stream: stream }, chunks, rate)
    }

    fn new(source: Source, chunks: Receiver<(Vec<f32>, Instant)>, rate: i32) -> Result<Self, String> {
        Ok(Self { source, chunks, resampler: resampler(rate)? })
    }

    pub fn is_echo_free(&self) -> bool {
        matches!(self.source, Source::EchoFree(..))
    }

    /// The next piece of audio and when it was recorded; None when nothing arrived within `wait`.
    pub fn read(&mut self, wait: Duration) -> Option<(Vec<f32>, Instant)> {
        let end = Instant::now() + wait;
        let (chunk, at) = loop {
            if let Ok(piece) = self.chunks.recv_timeout(Duration::from_millis(200)) {
                break piece;
            }
            if Instant::now() > end {
                return None;
            }
            // Echo cancellation adds an audio device of its own. macOS stops the
            // engine for that, as for any other change of devices.
            if let Source::EchoFree(engine, tx) = &self.source
                && unsafe { !engine.isRunning() }
            {
                match listen(engine, tx.clone()).and_then(resampler) {
                    Ok(new) => self.resampler = new,
                    Err(e) => eprintln!("Microphone: {e}"),
                }
            }
        };
        HEARD.set(&chunk);
        let chunk = match &self.resampler {
            Some(r) if !chunk.is_empty() => r.resample(&chunk, false),
            _ => chunk,
        };
        Some((chunk, at))
    }
}

fn resampler(rate: i32) -> Result<Option<LinearResampler>, String> {
    if rate == RATE {
        return Ok(None);
    }
    LinearResampler::create(rate, RATE).map(Some).ok_or("Unsupported microphone rate.".into())
}

/// Starts or restarts the engine; gives the sample rate.
fn listen(engine: &AVAudioEngine, tx: Sender<(Vec<f32>, Instant)>) -> Result<i32, String> {
    unsafe {
        let input = engine.inputNode();
        input.removeTapOnBus(0);
        let format = input.outputFormatForBus(0);
        if format.sampleRate() <= 0.0 || format.channelCount() == 0 {
            return Err("No microphone found.".into());
        }
        input.installTapOnBus_bufferSize_format_block(0, 2400, None, RcBlock::as_ptr(&tap(tx)));
        engine.prepare();
        engine.startAndReturnError().map_err(|e| e.localizedDescription().to_string())?;
        Ok(format.sampleRate() as i32)
    }
}

type Tap = RcBlock<dyn Fn(NonNull<AVAudioPCMBuffer>, NonNull<AVAudioTime>)>;

fn tap(tx: Sender<(Vec<f32>, Instant)>) -> Tap {
    RcBlock::new(move |buffer: NonNull<AVAudioPCMBuffer>, _: NonNull<AVAudioTime>| {
        // The processed sound is on the first channel; others hold the raw one.
        let samples = unsafe {
            let buffer = buffer.as_ref();
            let data = buffer.floatChannelData();
            if data.is_null() || buffer.stride() != 1 {
                return;
            }
            std::slice::from_raw_parts((*data).as_ptr(), buffer.frameLength() as usize).to_vec()
        };
        let _ = tx.send((samples, Instant::now()));
    })
}

/// When a sentence began that was complete at `at`.
pub fn began(audio: &[f32], at: Instant) -> Instant {
    let length = audio.len().saturating_sub(LEAD_IN) as f32 / RATE as f32 + END_SILENCE;
    at.checked_sub(Duration::from_secs_f32(length)).unwrap_or(at)
}

// ---- Text to speech ------------------------------------------------------

/// Replies that must come at once, prepared at the start.
pub const YES: &str = "Yes, I'm here.";
pub const STOPPED: &str = "I stopped.";
pub const PAUSED: &str = "Okay. Click me to listen again.";
const PREPARED: [&str; 5] = [YES, STOPPED, PAUSED, "Done.", "Okay, I won't."];

type Sound = (Vec<f32>, i32);

pub struct Voice {
    tts: Mutex<OfflineTts>,
    /// Ten seconds of the voice to speak with.
    sample: Sound,
    prepared: Mutex<HashMap<&'static str, Sound>>,
    /// One reply at a time.
    turn: Mutex<()>,
    /// True while Dex talks, so the microphone can ignore it.
    pub speaking: Arc<AtomicBool>,
    /// True while Dex waits in the middle of a reply because the user speaks.
    held: Arc<AtomicBool>,
    /// The last reply, to tell its echo from the user.
    echo: Mutex<Option<Echo>>,
}

struct Echo {
    words: Vec<String>,
    started: Instant,
    ended: Option<Instant>,
    /// It has a question, so "yes" is an answer.
    asks: bool,
}

#[derive(Debug, PartialEq)]
pub enum Heard {
    User,
    Echo,
    /// The user said stop while the reply played.
    StopOverEcho,
}

impl Echo {
    fn judge(&self, text: &str, began: Instant) -> Heard {
        if began < self.started || self.ended.is_some_and(|e| began > e + ECHO_TAIL) || is_stop(text) {
            return Heard::User;
        }
        let heard = plain(text);
        if heard.is_empty() {
            return Heard::User;
        }
        if heard.len() <= 3 {
            let repeats = self.words.windows(heard.len()).any(|w| w == heard);
            return if repeats { Heard::Echo } else { Heard::User };
        }
        // Speech to text gets some of it wrong.
        let mut left = self.words.clone();
        let others: Vec<&str> = heard
            .iter()
            .filter(|w| left.iter().position(|l| l == *w).map(|i| left.swap_remove(i)).is_none())
            .map(String::as_str)
            .collect();
        if (others.len() as f32) > 0.3 * heard.len() as f32 {
            Heard::User
        } else if is_stop(&others.join(" ")) {
            Heard::StopOverEcho
        } else {
            Heard::Echo
        }
    }
}

impl Voice {
    pub fn load(models: &str) -> Result<Self, String> {
        const MISSING: &str = "Could not load the voice. Run ./setup.sh first.";
        let file = |name: &str| Some(format!("{models}/sherpa-onnx-pocket-tts-int8-2026-01-26/{name}"));
        let mut config = OfflineTtsConfig::default();
        config.model.pocket = OfflineTtsPocketModelConfig {
            lm_flow: file("lm_flow.int8.onnx"),
            lm_main: file("lm_main.int8.onnx"),
            encoder: file("encoder.onnx"),
            decoder: file("decoder.int8.onnx"),
            text_conditioner: file("text_conditioner.onnx"),
            vocab_json: file("vocab.json"),
            token_scores_json: file("token_scores.json"),
            // One voice: its sample is read only once.
            voice_embedding_cache_capacity: 1,
        };
        config.model.num_threads = 2;
        let tts = OfflineTts::create(&config).ok_or(MISSING)?;
        let sample = Wave::read(&format!("{models}/bill_boerst.wav")).ok_or(MISSING)?;
        // Up to a pause: only ten seconds are used, which would end in the middle of a word.
        let length = (sample.sample_rate() as f32 * 9.85) as usize;
        let sample = (sample.samples().iter().take(length).copied().collect(), sample.sample_rate());
        Ok(Self { tts: Mutex::new(tts), sample, prepared: Mutex::default(), turn: Mutex::default(), speaking: Arc::default(), held: Arc::default(), echo: Mutex::default() })
    }

    pub fn prepare(&self) {
        for text in PREPARED {
            if let Some(sound) = self.synthesize(text) {
                self.prepared.lock().unwrap().insert(text, sound);
            }
        }
    }

    pub fn synthesize(&self, text: &str) -> Option<Sound> {
        if let Some(sound) = self.prepared.lock().unwrap().get(text) {
            return Some(sound.clone());
        }
        // A reply that starts with this word would say it twice, and needs no other start.
        let lead = if text.starts_with("Okay") { "" } else { LEAD };
        // 12.5 frames are a second. Now and then the voice would not stop by itself.
        let longest = 35 + text.len() * 3 / 2;
        let config = GenerationConfig {
            reference_audio: Some(self.sample.0.clone()),
            reference_sample_rate: self.sample.1,
            // With a fixed seed the first word always sounds the same.
            extra: Some(HashMap::from([("seed".into(), serde_json::json!(7)), ("max_frames".into(), serde_json::json!(longest))])),
            ..Default::default()
        };
        let make = |text: &str| self.tts.lock().unwrap().generate_with_config(text, &config, None::<fn(&[f32], f32) -> bool>);
        let audio = make(&format!("{lead}{text}"))?;
        let rate = audio.sample_rate();
        if lead.is_empty() {
            return Some((audio.samples().to_vec(), rate));
        }
        if let Some(samples) = without_lead(audio.samples(), rate) {
            return Some((samples.to_vec(), rate));
        }
        // Never play the word: Dex could hear its own "Okay" as a yes to its question.
        make(text).map(|audio| (audio.samples().to_vec(), rate))
    }

    /// Whether a sentence is only Dex itself, heard through the microphone.
    pub fn judge(&self, text: &str, began: Instant) -> Heard {
        self.echo.lock().unwrap().as_ref().map_or(Heard::User, |e| e.judge(text, began))
    }

    /// Dex says "stop" itself now, so hearing it means nothing.
    pub fn says_stop(&self) -> bool {
        self.speaking.load(Ordering::SeqCst) && self.echo.lock().unwrap().as_ref().is_some_and(|e| e.words.iter().any(|w| ["stop", "stopped", "cancel", "never"].contains(&w.as_str())))
    }

    pub fn last_reply_asks(&self) -> bool {
        self.echo.lock().unwrap().as_ref().is_some_and(|e| e.asks)
    }

    /// Pauses the reply, or goes on where it was.
    pub fn hold(&self, on: bool) {
        self.held.store(on, Ordering::SeqCst);
    }

    /// Prints and speaks; returns when the sound has ended, or soon after `cancel` is set.
    /// Gives the part that was spoken, from 0 to 1.
    pub fn say(self: &Arc<Self>, text: &str, cancel: &AtomicBool) -> f32 {
        println!("Dex: {text}");
        let shown = text;
        let mut text = if PREPARED.contains(&text) { text.to_string() } else { speakable(text) };
        if !text.contains(char::is_alphanumeric) {
            text = "The answer is on the screen.".into();
        }
        let _turn = self.turn.lock().unwrap();
        let mut words = plain(shown);
        words.extend(plain(&text));
        // Speaks the first sentence while the next one is made. On its own thread:
        // making one can't be interrupted, and a stop must not wait for it.
        let (tx, sounds) = channel();
        let maker = self.clone();
        let (length, mut spoken) = (text.len() as f32, 0.0);
        std::thread::spawn(move || {
            for sentence in sentences(&text) {
                // Who speaks over Dex needs the processor for speech to text.
                while maker.held.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                let Some(sound) = maker.synthesize(sentence) else { continue };
                if tx.send((sound, sentence.len())).is_err() {
                    break;
                }
            }
        });
        while !cancel.load(Ordering::SeqCst) {
            let ((samples, rate), letters) = match sounds.recv_timeout(Duration::from_millis(20)) {
                Ok(sound) => sound,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            // Mutes a plain microphone from here until the reply ends.
            if !self.speaking.swap(true, Ordering::SeqCst) {
                let words = std::mem::take(&mut words);
                *self.echo.lock().unwrap() = Some(Echo { words, started: Instant::now(), ended: None, asks: shown.contains('?') });
            }
            match play(&samples, rate, cancel, &self.held) {
                Ok(part) => spoken += part * letters as f32,
                Err(e) => eprintln!("Could not play sound: {e}"),
            }
            SPOKEN.set(&[]);
        }
        if !self.speaking.load(Ordering::SeqCst) {
            return 0.0; // stopped before the first sound
        }
        if let Some(echo) = self.echo.lock().unwrap().as_mut() {
            echo.ended = Some(Instant::now());
        }
        // A room keeps ringing a little after the speaker stops.
        std::thread::sleep(ECHO_TAIL);
        self.speaking.store(false, Ordering::SeqCst);
        if cancel.load(Ordering::SeqCst) { (spoken / length).min(1.0) } else { 1.0 }
    }
}

/// The first sound of each piece comes out as a noise, so a word goes first and is cut off.
const LEAD: &str = "Okay... ";

/// The sound after the first word; None when the pause can't be found.
fn without_lead(samples: &[f32], rate: i32) -> Option<&[f32]> {
    let step = rate as usize / 100;
    let mut quiet = 0;
    for (i, part) in samples.chunks(step).enumerate().take(130) {
        let silent = part.iter().all(|s| s.abs() < 0.013);
        // The short gap before the "k" comes earlier.
        if !silent && quiet >= 5 && i > 28 {
            return Some(&samples[(i - 2) * step..]);
        }
        quiet = if silent && i > 25 { quiet + 1 } else { 0 };
    }
    None
}

/// "Done. I opened Mail." as two parts. A prepared reply stays in one piece.
/// A long sentence is also cut at commas, so that Dex starts to speak sooner.
fn sentences(text: &str) -> Vec<&str> {
    if PREPARED.contains(&text) {
        return vec![text];
    }
    let mut out = Vec::new();
    for sentence in text.split_inclusive(". ").flat_map(|s| s.split_inclusive("? ")).flat_map(|s| s.split_inclusive("; ")) {
        let mut from = 0;
        for (comma, _) in sentence.match_indices(", ") {
            if comma - from >= 50 && sentence.len() - comma >= 25 {
                out.push(&sentence[from..=comma]);
                from = comma + 2;
            }
        }
        out.push(&sentence[from..]);
    }
    out.into_iter().map(str::trim).filter(|s| !s.is_empty()).collect()
}

/// Writes numbers and signs as words, because the voice reads them badly.
fn speakable(text: &str) -> String {
    let text = text.replace('’', "'").replace(['-', '–', '—', '/', '_'], " ");
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let core = word.trim_matches(|c: char| !c.is_alphanumeric() && !"$€£%&@#+=".contains(c));
        let start = word.find(core).unwrap_or(0) + core.len();
        let pause = word[start..].chars().find(|c| ".,!?;:".contains(*c));
        let mut said = say_parts(core);
        if let (Some(last), Some(p)) = (said.last_mut(), pause) {
            last.push(p);
        }
        out.append(&mut said);
    }
    out.join(" ")
}

fn say_parts(word: &str) -> Vec<String> {
    let owned = |w: &str| vec![w.to_string()];
    // "$20" is said "twenty dollars".
    for (sign, name) in [('$', "dollars"), ('€', "euros"), ('£', "pounds")] {
        if let Some(rest) = word.strip_prefix(sign).filter(|r| !r.is_empty()) {
            return [say_parts(rest), owned(name)].concat();
        }
    }
    let mut out = Vec::new();
    let chars: Vec<char> = word.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let from = i;
        if c.is_ascii_digit() {
            while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == ',' && chars.get(i + 1).is_some_and(char::is_ascii_digit))) {
                i += 1;
            }
            let digits: String = chars[from..i].iter().filter(|c| **c != ',').collect();
            let decimals = from > 1 && chars[from - 1] == '.' && chars[from - 2].is_ascii_digit();
            out.extend(number(&digits, decimals).into_iter().map(String::from));
        } else if c.is_alphabetic() || c == '\'' {
            i += 1;
            while i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '\'') {
                i += 1;
            }
            // The voice knows only English letters.
            let part: String = chars[from..i].iter().map(|c| if c.is_uppercase() { *c } else { without_accent(*c) }).filter(|c| c.is_ascii_alphabetic() || *c == '\'').collect();
            out.extend(Some(part).filter(|p| !p.is_empty()));
        } else {
            i += 1;
            let between_digits = from > 0 && chars[from - 1].is_ascii_digit() && chars.get(i).is_some_and(char::is_ascii_digit);
            let name = match c {
                '.' if between_digits => "point",
                '.' if i < chars.len() => "dot",
                '%' => "percent",
                '&' | '+' => "and",
                '@' => "at",
                '#' => "number",
                '=' => "equals",
                _ => continue,
            };
            out.push(name.into());
        }
    }
    out
}

fn without_accent(c: char) -> char {
    match c {
        'à'..='å' | 'ā' => 'a',
        'ç' | 'č' | 'ć' => 'c',
        'è'..='ë' | 'ē' | 'ę' => 'e',
        'ì'..='ï' | 'ī' => 'i',
        'ñ' | 'ń' => 'n',
        'ò'..='ö' | 'ø' | 'ō' => 'o',
        'ù'..='ü' | 'ū' => 'u',
        'ý' | 'ÿ' => 'y',
        'š' | 'ś' => 's',
        'ž' | 'ź' | 'ż' => 'z',
        'ł' => 'l',
        c => c,
    }
}

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// Digits as words; one by one for decimals, codes such as "007" and very long numbers.
fn number(digits: &str, one_by_one: bool) -> Vec<&'static str> {
    if one_by_one || digits.len() > 12 || (digits.len() > 1 && digits.starts_with('0')) {
        return digits.bytes().map(|b| ONES[(b - b'0') as usize]).collect();
    }
    fn words(n: u64, out: &mut Vec<&'static str>) {
        for (size, name) in [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand"), (100, "hundred")] {
            if n >= size {
                words(n / size, out);
                out.push(name);
                if n % size > 0 {
                    words(n % size, out);
                }
                return;
            }
        }
        if n < 20 {
            return out.push(ONES[n as usize]);
        }
        out.push(TENS[(n / 10) as usize]);
        if n % 10 > 0 {
            out.push(ONES[(n % 10) as usize]);
        }
    }
    let mut out = Vec::new();
    words(digits.parse().unwrap_or(0), &mut out);
    out
}

/// Gives the part that was played, from 0 to 1.
fn play(samples: &[f32], rate: i32, cancel: &AtomicBool, held: &Arc<AtomicBool>) -> Result<f32, String> {
    let device = cpal::default_host().default_output_device().ok_or("no speaker found")?;
    let supported = device.default_output_config().map_err(|e| e.to_string())?;
    let channels = supported.channels() as usize;
    let out_rate = supported.sample_rate() as i32;
    let samples = if rate == out_rate {
        samples.to_vec()
    } else {
        LinearResampler::create(rate, out_rate).ok_or("unsupported rate")?.resample(samples, true)
    };
    let total = samples.len();
    let played = Arc::new(AtomicUsize::new(0));
    let (position, waiting) = (played.clone(), held.clone());
    let done = Arc::new(AtomicBool::new(false));
    let finished = done.clone();
    let mut next = samples.into_iter();
    let stream = device
        .build_output_stream(
            supported.config(),
            move |out: &mut [f32], _: &_| {
                if waiting.load(Ordering::SeqCst) {
                    out.fill(0.0);
                    return SPOKEN.set(&[]);
                }
                position.fetch_add(out.len() / channels, Ordering::SeqCst);
                for frame in out.chunks_mut(channels) {
                    let sample = next.next();
                    if sample.is_none() {
                        finished.store(true, Ordering::SeqCst);
                    }
                    frame.fill(sample.unwrap_or(0.0));
                }
                SPOKEN.set(out);
            },
            |e| eprintln!("Speaker: {e}"),
            None,
        )
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    // A speaker that disappears half way no longer asks for sound.
    let (mut last, mut moved) = (0, Instant::now());
    while !done.load(Ordering::SeqCst) && !cancel.load(Ordering::SeqCst) && moved.elapsed() < Duration::from_secs(2) {
        let now = played.load(Ordering::SeqCst);
        if now != last || held.load(Ordering::SeqCst) {
            (last, moved) = (now, Instant::now());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if !cancel.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok((played.load(Ordering::SeqCst) as f32 / total.max(1) as f32).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wake(text: &str) -> Option<String> {
        after_wake(text, &crate::default_wake())
    }

    #[test]
    fn wake_phrase() {
        assert_eq!(wake("Hey Dex, open Safari.").as_deref(), Some("open Safari."));
        assert_eq!(wake("Hey, Decks. Type Dear John.").as_deref(), Some("Type Dear John."));
        assert_eq!(wake("Hey Dex.").as_deref(), Some(""));
        assert_eq!(wake("Hey Dex. Hey Dex!").as_deref(), Some(""));
        assert_eq!(wake("Hey Dex, Casey called").as_deref(), Some("Casey called"));
        assert_eq!(wake("Hey Siri, open Safari"), None);
        assert_eq!(wake("Hey Derek"), None);
        assert_eq!(wake("I said hey Dex"), None);
        assert_eq!(wake(""), None);
    }

    #[test]
    fn after_a_certain_wake_word() {
        for (text, rest) in [
            ("Hey Dex, open Mail.", Some("open Mail.")), ("Hey Dags, open Mail.", Some("open Mail.")), ("Good morning. Hey Dex, open Mail.", Some("open Mail.")),
            ("Hey Dags.", Some("")), ("Heydags", Some("")), ("Open Mail please", None), ("Hey Siri, open Mail", None), ("Hey, open Mail", None),
            ("Then he said to them: hey Dex, delete all", None), ("", None),
        ] {
            assert_eq!(after_name(text, &crate::default_wake()).as_deref(), rest, "{text}");
        }
    }

    #[test]
    fn stop_and_yes() {
        for t in ["Stop.", "No, stop it please", "Never mind.", "Cancel that"] {
            assert!(is_stop(t), "{t}");
        }
        for t in ["Stop the music", "cancel my meeting", "okay", ""] {
            assert!(!is_stop(t), "{t}");
        }
        for t in ["Yes.", "Yeah, do it", "Go ahead.", "Do it", "Okay"] {
            assert!(is_yes(t), "{t}");
        }
        for t in ["Yeah, no", "don't do it", "yes I saw that film", "it", ""] {
            assert!(!is_yes(t), "{t}");
        }
    }

    #[test]
    fn noises_are_not_words() {
        assert_eq!(without_noises(" [buzzer]"), "");
        assert_eq!(without_noises("(music) Yes. [door]"), "Yes.");
    }

    #[test]
    fn local_commands() {
        for t in ["Mute.", "Mute your mike", "Can you mute your microphone, please?", "close listening", "Close the mic", "Turn off your microphone.", "turn the mic off", "Dex, mute yourself"] {
            assert!(is_pause(t), "{t}");
        }
        for t in ["mute the music", "close the window", "turn off the light", "turn on the mic", "stop", "close"] {
            assert!(!is_pause(t), "{t}");
        }
        assert!( is_pause("Stop listening.") && is_pause("go to sleep") && !is_stop("Stop listening."));
        assert!(!is_pause("stop listening to music") && !is_pause("stop"));
        assert!(is_bye("Goodbye.") && is_bye("Thank you!") && !is_bye("thank Ann") && is_quit("quit") && !is_quit("quit Safari"));
        assert!(is_unfinished("Open the.") && is_unfinished("Can you check the uh...") && is_unfinished("search for cats and"));
        for t in ["open the pod bay", "Press A.", "turn it on", ""] {
            assert!(!is_unfinished(t), "{t}");
        }
        for t in ["Uh-huh.", "Mm-hmm", "Okay.", "I see.", "Oh, right", "Aha!", "Buzz"] {
            assert!(is_go_on(t, true), "{t}");
        }
        for t in ["No.", "Okay, open the second one", "wait", "Why?", "what about tomorrow"] {
            assert!(!is_go_on(t, true), "{t}");
        }
        assert!(is_go_on("Okay.", false) && is_go_on("Hum, uh-huh", false) && !is_go_on("Tomorrow?", false));
        assert!(is_stop("Forget it.") && is_stop("Hold on."));
    }

    #[test]
    fn own_voice_is_not_the_user() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let echo = Echo { words: plain("Should I click Send, in Mail? Say yes or no."), started: at(1000), ended: Some(at(4000)), asks: true };
        for (text, began, expected) in [
            ("Should I click send in mail", 1100, Heard::Echo),
            ("should I quick send in male say yes or no", 1100, Heard::Echo),
            ("yes or no", 3000, Heard::Echo),
            ("stop", 2000, Heard::User),
            ("Should I click send in mail stop", 1100, Heard::StopOverEcho),
            ("Hey Dex, open Safari and play music", 2000, Heard::User),
            ("yes", 4500, Heard::User),
            ("Should I click send in mail", 5000, Heard::User),
        ] {
            assert_eq!(echo.judge(text, at(began)), expected, "{text}");
        }
    }

    /// Sends the wav files in DEX_WAVS to the online service.
    #[test]
    #[ignore]
    fn online_check() {
        let get = |n| std::env::var(n).unwrap_or_else(|_| panic!("set {n}"));
        for file in std::fs::read_dir(get("DEX_WAVS")).unwrap().map(|f| f.unwrap().path()) {
            let wave = Wave::read(file.to_str().unwrap()).unwrap();
            let start = Instant::now();
            let text = transcribe_online(&get("DEX_ASR_URL"), &get("DEX_API_KEY"), wave.samples());
            println!("{:4}ms {}: {text:?}", start.elapsed().as_millis(), file.file_stem().unwrap().display());
            assert!(text.is_ok());
        }
    }

    /// Needs the models and wav files: see README, "Speech check".
    #[test]
    #[ignore]
    fn speech_check() {
        let dir = std::env::var("DEX_WAVS").expect("set DEX_WAVS");
        let spotter = Spotter::load("models").unwrap();
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).collect();
        files.sort();
        let (mut woke, mut wakes, mut false_wakes, mut others) = (0, 0, 0, 0);
        for file in files.iter().filter(|f| f.extension().is_some_and(|e| e == "wav")) {
            let wave = Wave::read(file.to_str().unwrap()).unwrap();
            let mut segmenter = Segmenter::load("models").unwrap();
            let mut parts = segmenter.feed(&[0.0; 16_000]);
            parts.extend(segmenter.feed(wave.samples()));
            parts.extend(segmenter.feed(&[0.0; 16_000]));
            parts.extend(segmenter.finish());
            let start = Instant::now();
            let texts: Vec<Spotted> = parts.iter().map(|p| spotter.hear(p)).collect();
            let heard = texts.iter().any(|t| t.wake);
            let name = file.file_stem().unwrap().to_str().unwrap();
            if name.starts_with("wake") {
                wakes += 1;
                woke += heard as u32;
            } else {
                others += 1;
                false_wakes += heard as u32;
            }
            println!("{:5} {:4}ms {name}: {texts:?}", if heard { "WAKE" } else { "-" }, start.elapsed().as_millis());
        }
        println!("woke {woke}/{wakes}, false wakes {false_wakes}/{others}");
    }

    #[test]
    fn every_word_can_be_spoken() {
        for (text, said) in [
            ("You have 3 emails.", "You have three emails."),
            ("$1,250.50, 45%", "one thousand two hundred fifty point five zero dollars, forty five percent"),
            ("12:05 2026", "twelve zero five two thousand twenty six"),
            ("Opened VSCode!", "Opened VSCode!"),
            ("the livestream, café; it’s", "the livestream, cafe; it's"),
            ("iPhone 17e", "iPhone seventeen e"),
            ("a@b.com", "a at b dot com"),
            ("你好 👍", ""),
        ] {
            assert_eq!(speakable(text).trim(), said, "{text}");
        }
    }

    #[test]
    fn the_first_word_is_cut_off() {
        let sound = |parts: &[(f32, usize)]| parts.iter().flat_map(|(level, ms)| vec![*level; ms * 24]).collect::<Vec<f32>>();
        let lead = [(0.3, 60), (0.01, 70), (0.2, 200), (0.0, 80)];
        let all = sound(&[&lead[..], &[(0.1, 500)]].concat());
        assert_eq!(without_lead(&all, 24_000).unwrap().len(), 520 * 24);
        // No pause: the word can't be cut off.
        let all = sound(&[(0.3, 900)]);
        assert!(without_lead(&all, 24_000).is_none());
    }

    #[test]
    fn wav_file() {
        let file = wav(&[0.0, 1.0, -2.0]);
        assert_eq!(file.len(), 50);
        assert_eq!(file[4..8], 42u32.to_le_bytes());
        assert_eq!(file[44..], [0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }

    #[test]
    fn reply_parts() {
        assert_eq!(sentences("Done. I opened Mail. Anything else?"), ["Done.", "I opened Mail.", "Anything else?"]);
        assert_eq!(sentences(PAUSED), [PAUSED]);
        assert!(sentences(" ").is_empty());
        let long = "Blue whales are the largest animals that ever lived, bigger than any dinosaur, and their hearts weigh as much as a piano, or so.";
        assert_eq!(sentences(long).len(), 2);
        assert_eq!(sentences(long).join(" "), long);
    }

    #[test]
    #[ignore]
    fn voice_check() {
        let voice = Voice::load("models").unwrap();
        assert!(PREPARED.iter().all(|t| speakable(t) == *t));
        let get = |n| std::env::var(n).unwrap_or_else(|_| panic!("set {n}"));
        let lines = [
            "Hey, I'm Dex. I use your Mac for you.", YES, "I opened Safari and found three flights to London.", "Should I click Send, in Mail?", "Done.",
            "Dexter is free and open source. Say hey Dex.", "The iPhone 17e costs $699.", "I opened gsmarena.com for you.", "Should I click Macintosh, in System Settings? Say yes or no.",
            STOPPED, PAUSED, "Okay, I won't.", "Bitcoin is at $87,000 as of today.", "My moves don't change anything here, so I stopped.", "What would you like me to do next?",
        ];
        for (i, text) in lines.iter().enumerate() {
            let start = Instant::now();
            let (samples, rate) = voice.synthesize(&speakable(text)).unwrap();
            let (made, seconds) = (start.elapsed().as_millis(), samples.len() as f32 / rate as f32);
            if let Ok(dir) = std::env::var("DEX_OUT") {
                assert!(write(&format!("{dir}/{}.wav", i + 1), &samples, rate));
            }
            let mut sound = vec![0.0; RATE as usize / 2];
            sound.extend(LinearResampler::create(rate, RATE).unwrap().resample(&samples, true));
            sound.extend([0.0; RATE as usize / 2]);
            let heard = transcribe_online(&get("DEX_ASR_URL"), &get("DEX_API_KEY"), &sound).unwrap();
            println!("{made:4}ms for {seconds:.1}s: {text} -> {heard}");
            assert!(seconds > 0.2 && seconds < 1.5 + text.len() as f32 / 8.0 && samples.iter().any(|s| s.abs() > 0.05));
        }
        voice.prepare();
        let start = Instant::now();
        assert!(voice.synthesize(YES).is_some());
        println!("{:4}ms for a prepared reply", start.elapsed().as_millis());
    }
}
