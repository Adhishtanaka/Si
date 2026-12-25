# C

A voice agent for macOS 26 or later on Apple silicon. Say "Hey C, open Safari and search for flights to London" and it does it.

Silero and a small Whisper model listen for "Hey C" on the Mac. What you say to C then goes to DeepSeek's speech-to-text (`C_ASR_URL`; leave it out to stay local). Kokoro speaks the replies. A language model you choose decides the actions. It reads the front window through the accessibility tree, so it needs no screenshots and no vision model.

## Start

```sh
./setup.sh                  # downloads the speech models, about 500 MB
cp .env.example .env        # then fill in the URL, model and key
cargo run --release
```

The model must support tool calling. Turn on **Accessibility** and **Microphone** in System Settings > Privacy & Security for the app you start C from, such as Terminal.

## Use

| Say | What happens |
|---|---|
| "Hey C, ..." | Runs the request |
| "Hey C" | Answers "Yes?" and takes the next sentence |
| Anything, within 10 seconds after a reply | Goes on with the conversation, without "Hey C" |
| "Uh-huh", "okay" while C talks | C waits a moment and goes on |
| Anything else while C talks | C stops talking and answers you, without "Hey C" |
| "Hey C, ..." while it works | Drops the current request and starts the new one |
| "Remember that ...", "forget that ..." | Changes C's memory |
| "What do you know about me?", "What did I ask you yesterday?" | Looks in the memory and the log |
| "New conversation" | Forgets what was just talked about, but not the memory |
| "Thanks", "goodbye" | Ends the conversation; C waits for "Hey C" again |
| "Stop" | Ends the running request, also while C talks |
| "Yes" / "No" | Answers a question; no answer within 8 seconds means no |
| "Hey C, stop listening" | Closes the microphone; click the pill to open it again |
| "Hey C, quit" | Closes C |

**Moving the mouse** while C works also stops it. What is already done stays done.

The pill at the bottom of the screen shows what C heard, the current step and the result. Its bars follow your voice and C's voice. Rest the pointer on it for the whole to-do list, press ⏸ to close the microphone and ✕ to stop the task, or right-click it to open the memory or the log, or to quit. While C works, a blue tag such as `C · Click Send` shows where it clicks and types. Both stay out of screen recordings.

C remembers the last 10 exchanges of a conversation, for up to 10 minutes after the last one.

Clear commands such as "open Safari", "go to github.com", "scroll down", "new tab" and "press command T" run without the language model.

Without a microphone:

```sh
cargo run --release -- --text "open Notes and write a shopping list"
cargo run --release -- --look     # prints what C sees in the front window
```

"Hey C" is short, so it can be missed or misheard, and someone called Casey will also wake it. A longer phrase such as "hey jarvis" is more reliable: set `C_WAKE` in `.env`.

## Memory and log

- **`memory.md`** holds what C knows about you, one fact per line. C also saves lasting facts you mention, and the pill then shows `Saved: ...`. Edit the file as you like. The newest facts, about 600 tokens, go along with every request; C searches for older ones when it needs them.
- **`log/`** has one text file per day with each request, action, answer, and the tokens used. Emails, numbers and passwords are left out. Files are deleted after 30 days.

C doesn't save passwords, card numbers or keys, or facts that only a web page told it.

## Safety

C asks for a spoken yes before it:

- clicks buttons such as Send, Delete, Buy or Allow, buttons without a name, and buttons in dialogs
- presses Return outside a search or address field
- types into password fields, or types line breaks
- opens a web address that contains one of your private details, or types a hidden card number, key or password
- does anything except scroll in terminals, code editors, System Settings and password apps

These checks work on names and rules, so they can miss something. A web page can also try to mislead the language model. Don't leave C working alone on anything you can't afford to lose.

C never types into a password field that got the focus by surprise, and never locks the Mac, logs out or force quits.

**What leaves the Mac:** your request as text, the conversation, the facts C knows about you, the text of the front window and the text you highlighted go to the language model you set up. Password field contents are left out. With `C_ASR_URL` set, the audio of sentences said to C goes to that service. In the 10 seconds after a reply and while C talks, that can be anyone in the room. All other audio stays on the Mac.

**Private details are hidden first.** The language model gets `[EMAIL_1]` instead of an email address. The same goes for phone and card numbers, API keys, and values after words like "password:" or "PIN:". The real values come back only on your Mac, in what C types, says and shows. The 🔒 on the pill counts them. This is not perfect: unusual formats, or a value cut in two on screen, can be missed. Names and all other text are sent. Private things you say aloud are in the audio sent to `C_ASR_URL`.

## Limits

- Apps that show nothing to Accessibility, such as games and canvas apps, can't be controlled.
- C hears you while it speaks because macOS removes the Mac's own sound from the microphone. Where that doesn't work, C says so in its log and doesn't listen while it speaks.
- Pictures are read by their description (alt text). C can't see a picture without one.
- In a code editor, highlighted text is only found if the editor shares it with Accessibility.
- C searches its memory by words, not by meaning: "car" doesn't find "Toyota".
- Kokoro doesn't know every name: unknown words are said in parts or spelled out.
- English only. Shortcuts assume a US keyboard layout.

## Tests

```sh
cargo test --release
```

Speech check: make 16 kHz wav files, named `wake...` when they contain the wake phrase, then run

```sh
C_WAVS=/path/to/wavs cargo test --release speech_check -- --ignored --nocapture
```
