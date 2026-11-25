# EduTech Offline for Android

EduTech Offline is a development prototype for generating grounded explanations
from a small set of bundled science passages. It includes a native Android
launcher and a local WebView interface. The application sends prompts only
to `127.0.0.1:8080`, where a separate llama.cpp process runs on the same
Android device. The WebView blocks network requests. The solver uses one
resident checkpoint for every role.

## Build

Install an Android SDK with Platform 35, Build Tools 35.0.0, and Platform Tools.
Use a JDK with Java 11 support. Set `ANDROID_SDK_ROOT` and, if needed,
`JAVA_HOME`. Then run:

```sh
./build.sh "$PWD/EduTech-Offline.apk"
adb install -r EduTech-Offline.apk
```

This APK is development-signed, targets Android 14, and requires Android 9 or
later. The tested runtime setup targets ARM64. Android 15 ARM64 is recommended
for an emulator. The APK contains the interface, passages, retrieval, and
orchestration. The runtime binary and model are provisioned separately.

## Provision the on-device model

Obtain the Android arm64 CPU build from the
[llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
and the [Llama 3.2 1B Instruct Q4_K_M GGUF](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF).
The commands assume one selected ARM64 Android device. Set `ANDROID_SERIAL`
if multiple devices are connected.

```sh
runtime=/path/to/extracted/llama-b12676
model=/path/to/Llama-3.2-1B-Instruct-Q4_K_M.gguf
device=/data/local/tmp/edutech
adb shell mkdir -p "$device"
adb push "$runtime/." "$device/"
adb push "$model" "$device/model.gguf"
adb shell "cd $device && LD_LIBRARY_PATH=. ./llama-server -m model.gguf \
  --host 127.0.0.1 --port 8080 --alias local -c 2048 -t 4 -np 1 -ngl 0"
```

Keep the server running. In a second terminal, open the app. Once the runtime
and assets are installed, Android can run the workflow with Wi-Fi and mobile
data disabled. The runtime uses the device's loopback interface.

```sh
adb shell am start -n org.edutech.offline/.MainActivity
```

## Run the pilot

Use an emulator or a dedicated test device. The following commands enable
airplane mode, disable Wi-Fi and mobile data, and launch the built-in timing
pilot. It runs the same workflow as the UI, with a warm-up call followed by
three paired questions and an out-of-scope question. It updates a private JSON
file after each result and presents a final answer in the app.

```sh
adb shell cmd connectivity airplane-mode enable
adb shell cmd wifi set-wifi-enabled disabled
adb shell svc data disable
adb shell cmd wifi status
adb shell dumpsys connectivity | grep 'Active default network'
adb shell am force-stop org.edutech.offline
adb shell run-as org.edutech.offline rm -f files/pilot.json
adb shell am start -n org.edutech.offline/.MainActivity --ez pilot true
adb shell run-as org.edutech.offline cat files/pilot.json
```

Wait for Wi-Fi to report disabled and connectivity to report
`Active default network: none`. The emulator run used these two additional
rules on the disposable AOSP guest to reject non-loopback egress for both
address families:

```sh
adb shell su 0 iptables -I OUTPUT '!' -o lo -j REJECT
adb shell su 0 ip6tables -I OUTPUT '!' -o lo -j REJECT
```

The final report has `status: "complete"`. It includes elapsed time, per-call
input and output token counts, retrieved passage IDs, and raw answers.
`Quick` makes one call. `Adaptive` adds planning when a simple question-text
heuristic detects a comparison or compound question. `Five roles` runs all
five stages serially. All modes share the same retrieval step, and a question
with zero lexical matches returns a coverage message without invoking the model.

This is a functionality and latency pilot. The small corpus, scripted questions,
and differing call caps do not support an inference about educational efficacy
or the advantage of orchestration under a matched compute budget. Emulator
timings do not estimate physical handset latency or battery use.

## Compare the workflows on an Android emulator

The expanded benchmark uses 30 questions over the nine bundled passages.
Twelve questions target a single explanation, twelve require a comparison or
multiple steps, and six lack sufficient evidence. Three of the six have
overlapping vocabulary with a local passage. Question and mode order are
deterministically shuffled. All modes use the same retrieved passages for
each question.

```sh
adb shell am force-stop org.edutech.offline
adb shell run-as org.edutech.offline rm -f files/benchmark.json
adb shell am start -n org.edutech.offline/.MainActivity --ez benchmark true
adb exec-out run-as org.edutech.offline cat files/benchmark.json > results.json
```

Wait for `"status":"complete"` before archiving the results. To resume an
interrupted run, keep the existing `benchmark.json` and relaunch with
`--ez benchmark true`. The runner skips saved question/mode pairs. Use the same
radio and firewall checks as for the pilot. The draft-and-revise comparison
runs on the same questions that trigger planning, with the same per-call caps
(88 intermediate tokens and 160 final tokens). Caps match across the two
methods. Actual context and generated lengths may differ. The application
measures sequential end-to-end latency after one warm-up, with the server's
usual prompt caching enabled.

Prepare the grading sheet and summarize completed ratings as follows:

```sh
python3 benchmark_report.py results.json --blind
python3 benchmark_report.py results.json --ratings ratings.csv > summary.json
```

See [the scoring rubric](benchmark-rubric.md) for grade definitions and
expected facts. The grading CSV uses the columns `blind_id,grade`.

## Source sentences mode and held-out validation

Source sentences is the default. It checks that the bundled passages cover
the question's normalized content terms, then asks the local model to select
numbered excerpts in constrained JSON. Adjacent sentences can share an excerpt
when a sentence begins with a reference to the preceding context. The app displays the selected text
verbatim and attaches their passage IDs. Uncovered terms, an empty selection,
and invalid selection IDs each produce a coverage message. The term check is
conservative. Paraphrases may be rejected, and shared terms provide limited
evidence of relevance. Quick, Adaptive, and Five Roles remain available.

Provision the emulator and the model as above. With emulator networking
isolated, install the current build and launch validation:

```sh
adb shell am force-stop org.edutech.offline
adb shell run-as org.edutech.offline rm -f files/validation.json
adb shell am start -n org.edutech.offline/.MainActivity --ez validation true
adb exec-out run-as org.edutech.offline cat files/validation.json > validation.json
```

The app compares Quick and Source sentences on 20 new question phrasings
against the same nine-passage corpus. Twelve are answerable and eight lack
sufficient evidence. The two modes alternate order after a warm-up for each.
Wait for a complete status before exporting, and keep the file when resuming
an interrupted run. The scorer accepts `blind_id,grade` using the same
[rubric](benchmark-rubric.md). Each validation question includes an expected
answer or abstention label. The archived `corpus.json` contains the exact
bundled source passages used to check the displayed excerpts.

```sh
python3 validation_report.py validation.json
python3 validation_report.py validation.json --ratings ratings.csv --corpus corpus.json > summary.json
```
