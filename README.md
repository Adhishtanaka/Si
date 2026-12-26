# Si

Si is a voice agent for macOS 26 or later on Apple silicon. Say "Hey Si" (like "hey see"), as in "Hey Si, open Safari and search for flights to London" and it does it.

A small model listens for "Hey Si" on the Mac. What you say to Si then goes to an online speech-to-text service, such as DeepSeek's. Kokoro speaks the replies, also on the Mac. A language model you choose decides the actions. It reads the front window through the accessibility tree. Only games, drawings and pages without readable text need a picture of the window, and for that the model must understand images.

## Start

```sh
./setup.sh       # downloads the speech models, about 320 MB
./make-app.sh    # builds dist/Si.app; needs Rust
```

Drag `dist/Si.app` to Applications and open it. Si has no window of its own, only an icon in the menu bar and the pill at the bottom of the screen.

1. **Permissions:** allow **Accessibility** and **Microphone** when macOS asks. Games also need **Screen Recording**. After a new build macOS asks again, and Screen Recording may need to be removed and added by hand, unless you sign the app with your own certificate (see `make-app.sh`).
2. **Settings** opens by itself the first time: paste your API key and press Save. The defaults are for DeepSeek. Any OpenAI-compatible service works if its model supports tool calling.

The menu bar icon turns listening on and off, opens the settings, the memory and the log, and quits Si. The app keeps its files in `~/Library/Application Support/Si`. The API keys are there in `.env`, not encrypted, and only your user account can read the file.

## Use

| Say | What happens |
|---|---|
| "Hey Si, ..." | Runs the request |
| "Hey Si" | Answers "Yes?" and takes the next sentence |
| Anything, within 10 seconds after a reply | Goes on with the conversation, without "Hey Si" |
| "Uh-huh", "okay" while Si talks | Si waits a moment and goes on |
| Anything else while Si talks | Si stops talking and answers you, without "Hey Si" |
| "Hey Si, ..." while it works | Drops the current request and starts the new one |
| "Remember that ...", "forget that ..." | Changes Si's memory |
| "What do you know about me?", "What did I ask you yesterday?" | Looks in the memory and the log |
| "New conversation" | Forgets what was just talked about, but not the memory |
| "Thanks", "goodbye" | Ends the conversation; Si waits for "Hey Si" again |
| "Stop" | Ends the running request, also while Si talks |
| "Yes" / "No" | Answers a question; no answer within 8 seconds means no |
| "Use the blue one" as the answer | Corrects the step, and Si goes on with the same task |
| "Mute", "turn off your mic", "stop listening" | Closes the microphone; click the pill or use the menu bar to open it again |
| "Hey Si, quit" | Closes Si |

**Moving the mouse** while Si works also stops it. What is already done stays done.

The pill at the bottom of the screen shows what Si heard, the current step and the result. Its bars follow your voice and Si's voice. Rest the pointer on it for the whole to-do list, press ⏸ to close the microphone and ✕ to stop the task, or right-click it to open the memory or the log, or to quit. While Si works, an orange tag such as `Si · Click Send` shows where it clicks and types. Both stay out of screen recordings.

Si remembers the last 10 exchanges of a conversation, for up to 10 minutes after the last one.

For questions about prices, news and other things that change, Si searches the web first: with DeepSeek's search when the language model is DeepSeek's, otherwise on Wikipedia. To open or find a page it uses your browser instead, where you can watch.

Clear commands such as "open Safari", "go to github.com", "scroll down", "new tab" and "press command T" run without the language model.

Without the app, for development. The settings then come from `.env` in this folder (see `.env.example`), and the permissions belong to the app you start it from, such as Terminal:

```sh
cargo run --release
cargo run --release -- --text "open Notes and write a shopping list"
cargo run --release -- --muted    # starts with the microphone off; click the pill to open it
cargo run --release -- --look     # prints what Si sees in the front window
```

## Memory and log

- **`memory.md`** holds what Si knows about you, one fact per line. Si also saves lasting facts you mention, and the pill then shows `Saved: ...`. Edit the file as you like. The newest facts, about 600 tokens, go along with every request; Si searches for older ones when it needs them.
- **`log/`** has one text file per day with each request, action, answer, and the tokens used. Emails, numbers and passwords are left out. Files are deleted after 30 days.

Si doesn't save passwords, card numbers or keys, or facts that only a web page told it.

## Safety

Si opens sites, types and clicks without asking. It asks for a yes, spoken or clicked, before it:

- clicks buttons such as Send, Delete, Submit, Buy or Allow, the button that confirms a dialog, or a button without a name in mail and chat apps
- presses Return where that may send a message, submit a form or run a command
- clicks anything in password apps, or in settings about privacy, passwords, users and the network
- uses most shortcuts in terminals, code editors and System Settings, or clicks Run there
- takes the first picture of a window; that yes counts until you quit Si

Some things it refuses without a question: web addresses that the language model made up, and passwords, keys, card numbers, or private details in an address or a search, that you did not say yourself.

These checks work on names and rules, so they can miss something. A web page can also try to mislead the language model. Don't leave Si working alone on anything you can't afford to lose.

Si never types into a password field that got the focus by surprise, and never locks the Mac, logs out or force quits.

**What leaves the Mac:** your request as text, the conversation, the facts Si knows about you, the text of the front window and the text you highlighted go to the language model you set up. Password field contents are left out. For games and drawings a picture of the front window goes along, and the pill shows a camera icon. Private details in a picture can't be hidden, so Si asks first. Say "without the camera" and it takes none; arrow keys still work. No picture is taken of known mail, chat, bank and password apps or sites, terminals, code editors, or a window where it finds a password field. Search words go to DeepSeek or Wikipedia. The audio of sentences said to Si goes to the speech-to-text service. In the 10 seconds after a reply, while Si talks and while a question waits for an answer, that can be anyone in the room. All other audio stays on the Mac.

**Private details are hidden first.** The language model gets `[EMAIL_1]` instead of an email address. The same goes for phone and card numbers, API keys, and values after words like "password:" or "PIN:". The real values come back only on your Mac, in what Si types, says and shows. A lock icon on the pill shows it, and resting the pointer on the pill gives the number. This is not perfect: unusual formats, or a value cut in two on screen, can be missed. Names and all other text are sent. Private things you say aloud are in the audio sent to speech to text.

## Limits

- Playing games with pictures is new and has not been tried in real games yet. Each look takes a second or more, so fast games are out of reach.
- Si hears you while it speaks because macOS removes the Mac's own sound from the microphone. Where that doesn't work, Si says so in its log and doesn't listen while it speaks.
- In a code editor, highlighted text is only found if the editor shares it with Accessibility.
- Si searches its memory by words, not by meaning: "car" doesn't find "Toyota".
- "Hey Si" is short. Similar words, such as "Hey, see this" or "Hey Siri", also reach the speech-to-text service, which then tells them apart.
- The voice speaks English only. It says unknown words in parts or spells them.
- Without internet Si understands only its name and "stop".
- While Si works, a short word that sounds like "stop" can stop it.
- English only. Shortcuts assume a US keyboard layout.

## Tests

```sh
cargo test --release
```

Speech check: make 16 kHz wav files, named `wake...` when they contain the wake phrase, then run

```sh
SI_WAVS=/path/to/wavs cargo test --release speech_check -- --ignored --nocapture
```

## License

Si's code is under the [MIT license](LICENSE). The models are downloaded separately and keep their own licenses:

- Voice: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) v0.19, Nicole, Apache 2.0
- Logo font: [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono), SIL Open Font License 1.1
- Wake word: [Zipformer keyword model](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) from the sherpa-onnx project, Apache 2.0; speech detection: [Silero VAD](https://github.com/snakers4/silero-vad), MIT; all run with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache 2.0
