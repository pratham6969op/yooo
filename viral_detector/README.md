# Viral Moment Detector - Phase 1 (Twitch chat)

## Setup (Windows, PowerShell)
    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
    pip install -r requirements.txt

## Test without internet (do this first)
    python tests\test_synthetic.py

## Run on a live channel
    python main.py https://www.twitch.tv/CHANNELNAME
    python main.py CHANNELNAME --warmup 120                       # short warm-up for a quick trial
    python main.py CHANNELNAME --stream-start 2026-12-05T10:30:00Z # times = VOD seconds

Stop with Ctrl+C. Output goes to the data\ folder:
- moments.jsonl   one JSON line per detected moment (your downloader reads this)
- metrics.sqlite  per-second metrics + z-scores + raw chat (tables: metrics, messages, notices)
- detector.log    structured JSON log; every flag/rejection records the values that caused it

## Tuning
Edit config.yaml. Good first knobs: z_threshold, min_signals, score_threshold, chat_lag_s,
warmup_s. Rejected events are logged as "event_rejected" with their scores.

# Phase 2 (clips + viewers + events fusion)

## Get free Twitch API credentials (once)
1. Turn on two-factor authentication on your Twitch account (required for developer apps).
2. Go to https://dev.twitch.tv/console -> "Register Your Application".
3. Name: anything unique. OAuth Redirect URL: http://localhost . Category: Application Integration. Client Type: Confidential.
4. Open the app -> copy the Client ID -> click "New Secret" and copy the secret.
5. Never paste the secret in chat/GitHub. Set it as environment variables (PowerShell):
       $env:TWITCH_CLIENT_ID="your_id"
       $env:TWITCH_CLIENT_SECRET="your_secret"
   (this window only; use `setx TWITCH_CLIENT_ID "..."` to keep them, then reopen PowerShell)

## Run
    python tests\test_phase2.py                       # offline test
    python main.py CHANNELNAME                        # now also polls Helix
Without credentials it still runs chat-only, exactly like Phase 1.

## What Phase 2 adds
- Real stream start time from Helix, so trigger_time_s / clip_start_s / vod_offset_s become real VOD seconds.
- Viewer-delta z-score (fraction of audience gained per minute).
- Clip polling. A moment is held for fusion.clip_wait_s, then bonuses are added for viewer clips made around it,
  gifted-sub/bit surges, raids and viewer jumps. Output gains chat_score, bonuses, clip_confirmed.
- SQLite tables stream_stats and clips (vod_offset is filled in later by re-polling; Twitch leaves it null while live).

# Phase 3 (audio + lag-aware fusion)

## Install the audio tools (Windows, once)
1. `pip install -r requirements.txt`   (adds librosa and streamlink)
2. Install ffmpeg:  `winget install Gyan.FFmpeg`   then CLOSE and reopen PowerShell.
3. Check:  `ffmpeg -version`  and  `streamlink --version`  both must print a version.
If either is missing, the program logs `audio_tools_missing` and keeps running chat-only.

## Run
    python tests\test_phase3.py                 # offline test (uses your real ffmpeg)
    python main.py CHANNELNAME
Watch for `audio_started` in the log, then `audio_z` and `lag_est_s` in the 30-second status lines.
If audio dies at once, read data\audio_tools.log (streamlink/ffmpeg error messages).
To disable audio: set audio.enabled: false in config.yaml.

## How the audio-then-chat pattern works
- Each second of audio -> loudness (dB), loudest 32 ms frame, and 2-5 kHz energy share.
- Each is z-scored against that stream's own baseline. A "spike" = loudness z >= 3.
  Labelled silence_burst (quiet just before) and/or scream_like (lots of 2-5 kHz energy).
- When chat flags a moment, we look for an audio spike whose peak is lag.min_s..lag.max_s BEFORE the chat peak.
  Found  -> bonus, label "reaction", trigger_time_s = spike start - audio.capture_delay_s.
  Not found -> chat-only trigger (chat peak minus the measured lag, else timing.chat_lag_s).
- lag_est_s in the log is measured by cross-correlating audio loudness with chat rate every 60 s.
- fusion.require_lag_pattern: true keeps only moments that have an audio lead.

## Honest limits
- audio.capture_delay_s (how far behind live your audio is) is an ESTIMATE. Phase 5's calibrate_delay.py measures it from the VOD (their vod_offset). If clips cut from your timestamps start too late/early, adjust it.
- Games with loud music/effects hide voice spikes; a "reaction" label means "loud audio then chat burst", not proof of a scream.
- Audio is analysed locally in memory and never saved. Keep it that way (Twitch ToS / capture for local analysis only).

# Phase 4 (speech: Whisper transcript signals)

## Install / run
    pip install -r requirements.txt            # adds faster-whisper and vaderSentiment
    python tests\test_phase4.py                # offline test (stand-in model, no download)
    python main.py CHANNELNAME
The FIRST run downloads the Whisper model (base.en is ~150 MB) and logs `whisper_loading` then `whisper_ready`.
If you see "DLL load failed" on Windows, install the Microsoft Visual C++ Redistributable (x64) and retry.

## Is my PC fast enough?
Watch the log. `transcriber_slow` or `transcriber_dropped_block` means Whisper cannot keep up with real time.
Fix: in config.yaml set speech.model: "tiny.en". Non-English stream: model "base" (or "small") and language null.
To switch speech off: speech.enabled: false. Transcript text is stored locally in SQLite (speech.log_transcript).

## What it detects (each becomes a speech event with a weight; see the speech_events table)
- keyword: surprise phrases from speech.lexicon ("no way", "oh my god", "clip that" ...). Edit the list freely.
  When phrases overlap ("oh no way") the highest-weight one wins.
- repeat ("wait wait wait"), exclaim (sentence ends with !), laugh (haha/lol/lmao)
- sentiment_swing: big jump in VADER sentiment between consecutive sentences
- qa_punchline: a question followed within 8 s by an excited / funny / strongly-felt sentence
- fast_speech: words-per-second far above this streamer's normal

## How it joins the fusion
Speech events from 20 s before to 8 s after the chat peak add a bonus (fusion.bonus.speech, scaled by total weight / speech.cap).
If a keyword/punchline/repeat/exclaim came before the chat peak and there is no audio spike, it becomes the lead:
trigger_time_s = that word's time - audio.capture_delay_s, label "reaction". The moment lists speech_hits.
fusion.require_lag_pattern: true now accepts an audio lead OR a speech lead.

## Honest limits
- Whisper mishears gameplay noise and music; low-confidence words are dropped, but errors remain. Treat speech as a bonus, not proof.
- Whisper output arrives several seconds after the words were spoken; times are corrected using the word timestamps.
- Sentiment (VADER) is English-only and rough on gaming slang. Tune speech.swing_delta or ignore it.

# Phase 4b (visual signals)

## Run
    pip install -r requirements.txt
    python tests\test_phase4b.py
    python main.py CHANNELNAME
Look for `video_started` in the log. It opens a SECOND, small video stream (360p, ~1 MB/s) next to the audio one,
analysed in memory (2 frames/s, 640x360 grey) and never saved. Turn off with visual.enabled: false.

## What it measures (per second, vs this stream's own baseline, like everything else)
- motion: average pixel change     - cut: share of pixels that changed a lot (scene cut / big screen change)
- flash: overall brightness jump (explosions, white-outs)
A visual SPIKE (z >= 3.5) is a possible "something happened on screen" lead. Spikes longer than 15 s are ignored (constant action).

## Optional on-screen text (OCR)
Set visual.ocr.enabled: true. Every 3 s one frame is read with RapidOCR (pure pip, runs on CPU) and matched against
visual.ocr.keywords (VICTORY, ELIMINATED, WASTED, MISSION PASSED ...). Edit that list for the game you watch.

## How it joins the fusion
- A visual spike 1-18 s before the chat peak = visual lead (+fusion.bonus.visual_lead). OCR hits from 20 s before to 10 s after
  the peak add fusion.bonus.ocr, scaled by weight.
- trigger_time_s now uses the EARLIEST lead among audio, speech, visual and OCR (each minus its own capture delay).
- Labels: audio/speech lead -> "reaction"; only visual/OCR lead -> "gameplay"; nothing -> "chat-hype".
- New output fields: visual_lead, ocr_hits, signals.visual_z / visual_lag_s / ocr_score.

## Honest limits
- Not included: facecam expression change (needs a face model; can be a later add-on) and vision-model scoreboard reading.
- The video stream may sit at a slightly different delay than the audio stream. visual.capture_delay_s is separate for that reason;
  Phase 5 calibrates both against real clips.
- Fast games and busy overlays have constant motion, so only large jumps above THIS stream's baseline count.

# Phase 5 (evaluation, calibration, optional model)

Collect data first: run the detector for a few hours on a channel where viewers clip (bigger channel = more clips).
Keep ONE data folder per channel (`paths.data_dir` in config.yaml).  Try everything on fake data first:

    python tools\demo_data.py --out demo_data
    python evaluate.py --data-dir demo_data
    python train_model.py --data-dir demo_data
    python tests\test_phase5.py

## 1. evaluate.py - do flagged moments match what viewers clipped?
    python evaluate.py --channel CHANNELNAME --refresh-clips
(--refresh-clips re-downloads the clips from Twitch; vod_offset is still null while live, so matching is only approximate until you do this.)
It prints, and saves data\eval_report.json and data\eval_moments.csv (one row per moment: hit or miss):
- precision@k: of your top k moments (ranked with the CLIP BONUS REMOVED, because that bonus is built from the clips
  we grade against), how many overlap a real viewer clip. "Lift" = how much better than picking moments at random.
- recall: how many of the moments viewers clipped did you flag (and the stricter 2+ clips version).
- ablation: ranks the same moments using chat only, chat + each signal family, and all-minus-one. If adding audio
  raises average precision, audio helps on THIS channel. If a family does nothing, lower its bonus.
- padding advice: pre_roll_s / post_roll_s that would fully contain 80% of the viewer clips.
Small samples lie: under ~30 moments or ~20 clips the tables are anecdotes (the report warns you).
A "match" = at least --min-overlap (5 s) of overlap. Approximate matching assumes viewers are --viewer-latency (5 s) behind live.

## 2. calibrate_delay.py - measure audio.capture_delay_s exactly
Viewer clips cannot tell us this number. The VOD can: it lines up the loudness curve you logged live with the same stretch of the VOD.
After the stream, once the VOD exists:
    python calibrate_delay.py --channel CHANNELNAME --vod https://www.twitch.tv/videos/123456789 --start 00:30:00 --minutes 10
Pick a start inside your run, with some loud and quiet variety. Accuracy about +-2 s. Then set audio.capture_delay_s
(the video delay is usually similar; visual.capture_delay_s). Subscriber-only or deleted VODs cannot be read.

## 3. train_model.py - optional gradient-boosted model
    python train_model.py --data-dir data
One row per second; label = a viewer clipped within -10..+20 s; trained on the first 70% of the stream, tested on the last 30%.
It reports AUC / average precision / top-k peak precision against a "chat only" baseline plus permutation importance,
and saves data\model.joblib. It is analysis: use the importance list to re-weight bonuses in config.yaml.
The live detector does not load the model. Refuses to report when there are too few clip-positive seconds.

## Honest limits
- Viewer clips are an imperfect answer key: viewers miss good moments (lower recall than reality) and clip drama you may not want.
- A small channel makes few clips. Evaluate on the biggest channel you are allowed to monitor.
- Hit rate and precision depend on how many weak moments you flag; changing detector.z_threshold changes them.
- The model learns from YOUR data only; with a few hours it can overfit. Trust the held-out (test) numbers, not training.
