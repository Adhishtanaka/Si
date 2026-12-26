# Dexter

Dexter, or Dex for short, is a voice agent for macOS 26 or later on Apple silicon. Say "Hey Dex, open Safari and search for flights to London" and it does it.

A small model listens for "Hey Dex" on the Mac. What you say to Dex then goes to an online speech-to-text service, such as DeepSeek's. Pocket TTS speaks the replies, also on the Mac. A language model you choose decides the actions. It reads the front window through the accessibility tree. Only games, drawings and pages without readable text need a picture of the window, and for that the model must understand images.

## Start

```sh
./setup.sh       # downloads the speech models, about 220 MB
./make-app.sh    # builds dist/Dexter.app; needs Rust
```

Drag `dist/Dexter.app` to Applications and open it. Dexter has no window of its own, only an icon in the menu bar and the pill at the bottom of the screen.

1. **Permissions:** allow **Accessibility** and **Microphone** when macOS asks. Games also need **Screen Recording**. After a new build macOS asks again, and Screen Recording may need to be removed and added by hand, unless you sign the app with your own certificate (see `make-app.sh`).
2. **Settings** opens by itself the first time: paste your API key and press Save. The defaults are for DeepSeek. Any OpenAI-compatible service works if its model supports tool calling.

The menu bar icon turns listening on and off, opens the settings, the memory and the log, and quits Dexter. The app keeps its files in `~/Library/Application Support/Dexter`. The API keys are there in `.env`, not encrypted, and only your user account can read the file.

## Use

| Say | What happens |
|---|---|
| "Hey Dex, ..." | Runs the request |
| "Hey Dex" | Answers "Yes, I'm here" and takes the next sentence |
| Anything, within 10 seconds after a reply | Goes on with the conversation, without "Hey Dex" |
| "Uh-huh", "okay" while Dex talks | Dex waits a moment and goes on |
| Anything else while Dex talks | Dex stops talking and answers you, without "Hey Dex" |
| "Hey Dex, ..." while it works | Drops the current request and starts the new one |
| "Remember that ...", "forget that ..." | Changes Dex's memory |
| "What do you know about me?", "What did I ask you yesterday?" | Looks in the memory and the log |
| "New conversation" | Forgets what was just talked about, but not the memory |
| "Thanks", "goodbye" | Ends the conversation; Dex waits for "Hey Dex" again |
| "Stop" | Ends the running request, also while Dex talks |
| "Yes" / "No" | Answers a question; no answer within 8 seconds means no |
| "Use the blue one" as the answer | Corrects the step, and Dex goes on with the same task |
| "Mute", "turn off your mic", "stop listening" | Closes the microphone; click the pill or use the menu bar to open it again |
| "Hey Dex, quit" | Closes Dex |

**Moving the mouse** while Dex works also stops it. What is already done stays done.

The pill at the bottom of the screen shows what Dex heard, the current step and the result. Its bars follow your voice and Dex's voice. Rest the pointer on it for the whole to-do list, press ⏸ to close the microphone and ✕ to stop the task, or right-click it to open the memory or the log, or to quit. While Dex works, an orange tag such as `Dex · Click Send` shows where it clicks and types. Both stay out of screen recordings.

Dex remembers the last 10 exchanges of a conversation, for up to 10 minutes after the last one.

For prices, news and other things that change, Dex searches the web first: with DeepSeek's search when the language model is DeepSeek's, otherwise on Wikipedia.

Clear commands such as "open Safari", "go to github.com", "scroll down", "new tab" and "press command T" run without the language model.

Without the app, for development. The settings then come from `.env` in this folder (see `.env.example`), and the permissions belong to the app you start it from, such as Terminal:

```sh
cargo run --release
cargo run --release -- --text "open Notes and write a shopping list"
cargo run --release -- --muted    # starts with the microphone off; click the pill to open it
cargo run --release -- --look     # prints what Dex sees in the front window
```

## Memory and log

- **`memory.md`** holds what Dex knows about you, one fact per line. Dex also saves lasting facts you mention, and the pill then shows `Saved: ...`. Edit the file as you like. The newest facts, about 600 tokens, go along with every request; Dex searches for older ones when it needs them.
- **`log/`** has one text file per day with each request, action, answer, and the tokens used. Emails, numbers and passwords are left out. Files are deleted after 30 days.

Dex doesn't save passwords, card numbers or keys, or facts that only a web page told it.

## Safety

Dex asks for a spoken yes before it:

- clicks buttons such as Send, Delete, Buy or Allow, buttons without a name, and buttons in dialogs
- presses Return outside a search or address field
- types into password fields, or types line breaks
- opens a site that you did not name and that is not well known, or an address or search with much that you did not say
- opens a web address that contains one of your private details, or types a hidden card number, key or password
- does anything except scroll in terminals, code editors, System Settings and password apps

These checks work on names and rules, so they can miss something. A web page can also try to mislead the language model. Don't leave Dex working alone on anything you can't afford to lose.

Dex never types into a password field that got the focus by surprise, and never locks the Mac, logs out or force quits.

**What leaves the Mac:** your request as text, the conversation, the facts Dex knows about you, the text of the front window and the text you highlighted go to the language model you set up. Password field contents are left out. For games and drawings a picture of the front window goes along, and the pill shows a camera icon. Private details in a picture can't be hidden, so Dex asks first, once for each app or site in a request. Say "without the camera" and it takes none; arrow keys still work. No picture is taken of known mail, chat, bank and password apps or sites, terminals, code editors, or a window where it finds a password field. Search words go to DeepSeek or Wikipedia. The audio of sentences said to Dex goes to the speech-to-text service. In the 10 seconds after a reply, while Dex talks and while a question waits for an answer, that can be anyone in the room. All other audio stays on the Mac.

**Private details are hidden first.** The language model gets `[EMAIL_1]` instead of an email address. The same goes for phone and card numbers, API keys, and values after words like "password:" or "PIN:". The real values come back only on your Mac, in what Dex types, says and shows. A lock icon on the pill shows it, and resting the pointer on the pill gives the number. This is not perfect: unusual formats, or a value cut in two on screen, can be missed. Names and all other text are sent. Private things you say aloud are in the audio sent to speech to text.

## Limits

- Playing games with pictures is new and has not been tried in real games yet. Each look takes a second or more, so fast games are out of reach.
- Dex hears you while it speaks because macOS removes the Mac's own sound from the microphone. Where that doesn't work, Dex says so in its log and doesn't listen while it speaks.
- In a code editor, highlighted text is only found if the editor shares it with Accessibility.
- Dex searches its memory by words, not by meaning: "car" doesn't find "Toyota".
- The voice speaks English only, and can say unusual names wrong.
- Without internet Dex understands only its name and "stop".
- While Dex works, a short word that sounds like "stop" can stop it.
- English only. Shortcuts assume a US keyboard layout.

## Tests

```sh
cargo test --release
```

Speech check: make 16 kHz wav files, named `wake...` when they contain the wake phrase, then run

```sh
DEX_WAVS=/path/to/wavs cargo test --release speech_check -- --ignored --nocapture
```

## License

Dexter's code is under the [MIT license](LICENSE). The models are downloaded separately and keep their own licenses:

- Voice model: [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) by Kyutai, CC BY 4.0, converted to ONNX by [KevinAHM](https://huggingface.co/KevinAHM/pocket-tts-onnx)
- Voice: Bill Boerst from [Voice-Zero](https://github.com/OwenTyme/voice-zero), LibriVox recordings, CC0
- Wake word: [Zipformer keyword model](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) from the sherpa-onnx project, Apache 2.0; speech detection: [Silero VAD](https://github.com/snakers4/silero-vad), MIT; all run with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache 2.0
