<h3 align="center">Gemma Translator</h3>
<p align="center">
    <strong>Version: </strong> WIP
    <br />
    <br />
    <img src="https://img.shields.io/badge/macOS-purple.svg">
    <img src="https://img.shields.io/badge/llama.cpp🦙-yellow">
    <img src="https://img.shields.io/badge/Rust-🦀-blue.svg">
    <img src="https://img.shields.io/badge/Objective-C-gold.svg">
    <br />
    <br />
  </p>
</p>

<img width="1103" height="837" src="https://github.com/user-attachments/assets/606a7c8a-d0aa-4c11-8fe7-8fc3fbae743a" />

## Setup 📦

1. Clone the repository:
   ```bash
   git clone https://github.com/EETagent/gemma-translator.git
   cd gemma-translator
   ```

2. For local inference, download a model compatible with `llama.cpp` and place it in the `models/` directory (and update the path in the code if necessary):
- [translategemma-12b-it-GGUF](https://huggingface.co/mradermacher/translategemma-12b-it-GGUF)
- [translategemma-4b-it-GGUF](https://huggingface.co/mradermacher/translategemma-4b-it-GGUF)

The remote API backend does not require a local model.

The main window accepts both EPUB and SRT files through the same Open button or
drag-and-drop area. Multiple files of either type can be mixed in one FIFO
translation queue.

## Translation backends

Open **Settings...** from the application menu (`Command-,`) to choose a
backend and configure it:

- **Local** runs the bundled GGUF model through `llama.cpp` and Metal.
- **OpenAI-compatible** works with standard chat-completion providers and uses
  translation instructions appropriate for EPUB or subtitles.
- **TranslateGemma (vLLM)** sends the TranslateGemma delimiter input format to an
  OpenAI-compatible `/v1/chat/completions` endpoint.
- **TranslateGemma (SGLang)** sends the native structured TranslateGemma
  content format.

If you do not have a backend yet, this app talks to the deployment layout in
[translategemma-modal](https://github.com/EETagent/translategemma-modal). It ships
both vLLM and SGLang endpoints on the same project, with the same `/v1/chat/completions`
pattern used by this client.

Remote settings accept either a base URL, a URL ending in `/v1`, or the full
`/v1/chat/completions` URL. Set the served model name and the backend's context
window (2K through 128K tokens) in Settings. The context value controls
conservative long-text chunking; it must match the limit configured by the API
provider. Requests use deterministic decoding, four globally concurrent
requests, bounded responses, and deadline-limited retries for transient startup
failures.

Modal deployments may need several minutes to wake from zero containers. The
default startup retry deadline is 20 minutes. While waiting for the first
completed unit, the main window shows an animated indeterminate progress
indicator; it switches to percentage progress after the first result arrives.

Choose `No auth`, `Modal`, or `Bearer` in Settings, add the values, and click
**Apply**. The backend configuration and credentials are then saved in the
macOS Keychain via `keyring`.

If you leave the credential fields empty, the app falls back to environment
variables when they exist (`MODAL_PROXY_TOKEN_ID`, `MODAL_PROXY_TOKEN_SECRET`,
`OPENAI_API_KEY`), so you can keep secrets out of the UI and run from scripts.

```bash
export MODAL_PROXY_TOKEN_ID='wk-...'
export MODAL_PROXY_TOKEN_SECRET='ws-...'
```

For bearer authentication, use `OPENAI_API_KEY`. Modal credentials are only sent
to HTTPS hosts ending in `.modal.direct` or `.modal.run`, and HTTP redirects are
disabled to prevent credentials from being forwarded.

The standard OpenAI-compatible backend receives surrounding subtitle context
for ambiguous cues. Native TranslateGemma API templates do not provide a
separate instruction channel, so those formats receive only the current cue.


## Unified memory presets

The app selects a preset from the Mac's installed unified memory on first
launch. It can be changed in Settings; the choice is saved and the model reloads
automatically when Local is active.

| Preset | Context | Parallel translations |
| --- | ---: | ---: |
| 16 GB | 8K | 3 |
| 24 GB | 16K | 7 |
| 32 GB | 32K | 15 |
| 48 GB | 64K | 31 |

## Recovery and performance

EPUB and SRT translation progress is written after every completed unit to a
hidden `.<output>.translation.partial.jsonl` file beside the output. Opening the
same source file with the same language pair and backend configuration resumes
automatically. SRT checkpoints contain parsed and formatted translated cue
lines. Checkpoints are removed only after the completed output has been synced
and atomically installed.

Inference uses continuous multi-sequence batching on Metal. Set
`GEMMA_TRANSLATOR_PERF=1` when launching from a terminal to print aggregate
generated tokens/second and average active sequence occupancy without logging
book text.

## Build 🔨

1. Build the Rust backend:
   ```bash
   cargo build --release
   ```

2. Or bundle using `cargo-bundle` for macOS:
   ```bash
   cargo install cargo-bundle
   cargo bundle --release
   ```

## Run 🚀

1. Run the application:
   ```bash
   ./target/release/gemma-translator
   ```
