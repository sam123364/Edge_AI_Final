# Team 16 Demo Runbook (Windows)

**Course Project:** The Complete Smart Doorbell (AI255TBD Edge AI)
**Team:** 16 — Team MH (Rachit Mittal, Sambhav Badaya, Rishi Agarwal, Samith D)
**Board:** ESP32-S3-DevKitC-1 N16R8 (`240 MHz`, `OPI PSRAM`, `USB CDC On Boot: Enabled`, `espnn=yes`)
**Python Environment:** `$HOME\Desktop\edge_ai\.venv\Scripts\python.exe` (Python 3.11)

---

## 1. Frozen Team 16 Configuration

Do not retune settings on demo day. Every run uses the frozen configuration selected on Day 1:

| Component | Frozen Value | Details |
|---|---|---|
| **Word model** | `qat8` (`int8`, 8-bit) | Architecture `637 -> 64 -> 32 -> 6`, `43,416` weight+bias bytes (`doorbell_system/word_model.h`) |
| **Gesture model** | `qat8` (`int8`, 8-bit) | Architecture `600 -> 64 -> 32 -> 6`, `41,048` weight+bias bytes (`doorbell_system/gesture_model.h`) |
| **Placement (`PLACE`)** | `word: sram`, `gesture: sram` | Copies both models from flash into internal SRAM (~`696 us` word, ~`643 us` gesture) |
| **Kernel (`KERNEL`)** | `word: simd`, `gesture: simd` | Runs int8 hidden layers via ESP-NN ESP32-S3 SIMD (`esp_nn_fully_connected_s8_esp32s3`) |
| **Detection & door (`SET`)** | `word_hop=10 word_thr=0.70 word_need=2 word_cool=1.00` `gest_hop=10 gest_thr=0.75 gest_need=3 gest_cool=2.00 awake=6.00` | `door_logic.h` uses 2 matching windows for short `knock` gestures and 3 for `wave` and other gestures |
| **Battery model (A1)** | Team 16 `BatteryNet` (`5 -> 16 -> 16 -> 1`) | Real Assignment 1 PyTorch model (`385` params, `val_mae=4.97`), never `A1_MOCK=1` |
| **Hub reply mode** | `HUB_LM=none` (default in `hub/reply.py`) | Deterministic factual templates (<1 ms, no localhost Ollama timeout) |

### Why Reset Verification Is Mandatory

In `doorbell_system/mlp.h`, `MlpRun` initialises in RAM to `place="flash"` and `kernel="c"` whenever the ESP32-S3 powers up, reconnects over USB, or resets. Runtime `SET` overrides also live only in RAM. Always re-apply and verify `PLACE`, `KERNEL`, and `SET` after plugging in or resetting the board, and pass `--place sram --kernel simd --set ...` to `play_scene.py` so the active serial session enforces them immediately before `STREAM`.

### Keep the reply path local

Use IPv4 loopback for the hub and A1. Keep `HUB_LM=none` to skip optional model requests. The earlier logs contain multi-second stalls. Replaying the five action logs against the local A1 server with templates gave mean hub processing times of 13–24 ms per run. Measure full decision-to-reply latency again on the board.

## 2. Pre-Demo Setup (Three PowerShell Terminals)

Close Arduino IDE Serial Monitor, VS Code Serial Monitor, and any other serial terminal before starting so nothing contends for the COM port.

### Terminal 1 — Start Team 16 Real Assignment 1 Server (`127.0.0.1:8001`)

`app/main.py` loads `model/config.json` and `model/model.pt` relative to its working directory, so `Set-Location` into the Assignment 1 folder first:

```powershell
$PY = "$HOME\Desktop\edge_ai\.venv\Scripts\python.exe"
Set-Location "$HOME\Desktop\edge_ai"
& $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

*(If running from the repository bundle where `A1\` sits next to `Final\`, `Set-Location "<repo-root>\A1"` runs the identical Team 16 model.)*

### Terminal 2 — Start Home Hub (`127.0.0.1:8000`)

Run from the `Final` project directory:

```powershell
$PY = "$HOME\Desktop\edge_ai\.venv\Scripts\python.exe"
Set-Location "<path-to-Final>"
$env:A1_URL = "http://127.0.0.1:8001"
Remove-Item Env:A1_DIR -ErrorAction SilentlyContinue
Remove-Item Env:A1_MOCK -ErrorAction SilentlyContinue
$env:HUB_LM = "none"
& $PY -m uvicorn hub.app:app --host 127.0.0.1 --port 8000
```

> **Fallback if port 8001 cannot be bound (`A1_DIR` in-process real model):**
> Never set `A1_MOCK=1` for the demo. If a single server process is needed, load Team 16's real PyTorch model directly inside the hub:
> ```powershell
> $PY = "$HOME\Desktop\edge_ai\.venv\Scripts\python.exe"
> Set-Location "<path-to-Final>"
> $env:A1_DIR = "$HOME\Desktop\edge_ai"
> Remove-Item Env:A1_MOCK -ErrorAction SilentlyContinue
> $env:HUB_LM = "none"
> & $PY -m uvicorn hub.app:app --host 127.0.0.1 --port 8000
> ```

### Terminal 3 — Verify Servers, Serial Port, and Frozen Board State After Reset

Run from `Final`:

```powershell
$PY = "$HOME\Desktop\edge_ai\.venv\Scripts\python.exe"
Set-Location "<path-to-Final>"

# 1. Verify real Team 16 A1 server and Hub health
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected health checks:
- Port `8001`: `status = ok`, `team = 16`, `params = 385`, `val_mae = 4.97`
- Port `8000`: `ok = True`, `a1 = http://127.0.0.1:8001` (must **not** say `MOCK`)

Now find the ESP32-S3 COM port, apply the frozen `PLACE` / `KERNEL` / `SET` commands, and verify after reset:

```powershell
# 2. List serial ports and set $PORT to the ESP32-S3 USB CDC device
& $PY board_link.py ports
$PORT = Read-Host "ESP32-S3 USB COM port"

# 3. Apply frozen placement, SIMD kernel, and tuned settings
& $PY board_link.py --port $PORT send "PLACE word sram"
& $PY board_link.py --port $PORT send "PLACE gesture sram"
& $PY board_link.py --port $PORT send "KERNEL word simd"
& $PY board_link.py --port $PORT send "KERNEL gesture simd"
& $PY board_link.py --port $PORT send "SET word_hop=10 word_thr=0.70 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.75 gest_need=3 gest_cool=2.00 awake=6.00"

# 4. Verify active board configuration
& $PY board_link.py --port $PORT info
& $PY board_link.py --port $PORT send "GET"
```

Expected verification output before running the scene:
- `PLACE` responses: `OK word place=sram bytes=43416` and `OK gesture place=sram bytes=41048`
- `KERNEL` responses: `OK word kernel=simd` and `OK gesture kernel=simd`
- `info` fields:
  - `word_model = qat8`, `word_type = int8`, `word_bits = 8`, `word_bytes = 43416`, `word_place = sram`, `word_kernel = simd`
  - `gesture_model = qat8`, `gesture_type = int8`, `gesture_bits = 8`, `gesture_bytes = 41048`, `gesture_place = sram`, `gesture_kernel = simd`
  - `espnn = yes`, `cpu_mhz = 240`, `psram_size = 8388608`
- `GET` response:
  - `SETTINGS word_hop=10 word_thr=0.700 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.750 gest_need=3 gest_cool=2.00 awake=6.00`

---

### Evidence for the final firmware

Already collected on 19 December: valid day 1 and day 2 runs (`final_v2`) and a 2/2 stress pass. Repeat the steps below only if the sketch or the board changes.

Use the committed headers. Upload the sketch with USB CDC on boot enabled, 16 MB flash and OPI PSRAM. After verifying the port and servers above, run the following in terminal 3. The stress command replaces board_check.json, so save its previous contents first. Record any failed attempts separately.

```powershell
$stamp = Get-Date -Format yyyyMMdd_HHmmss
Copy-Item board_check.json "board_check_before_$stamp.json"
& $PY door_scene.py --team 16 --day 1
& $PY board_check.py --team 16 --port $PORT --stress 2
(Get-Content board_check.json -Raw | ConvertFrom-Json).stress
foreach ($N in 1,2) {
    & $PY door_scene.py --team 16 --day $N
    if ($LASTEXITCODE) { break }
    & $PY play_scene.py --team 16 --port $PORT --day $N --place sram --kernel simd --set word_thr=0.70 gest_thr=0.75 gest_need=3 --hub http://127.0.0.1:8000 --tag final_knock --note "Two-window knock rule"
    if ($LASTEXITCODE) { break }
}
```

Check that the new runs are valid, each decision has a real battery estimate and the log shows both models in SRAM with SIMD. Keep earlier runs separate. Only use fresh hardware numbers for the revised sketch.

## 3. Running the Live Unseen Day Demo

When the instructor announces the unseen day number `<N>` (for example `9`), run in **Terminal 3**:

```powershell
$DAY = [int](Read-Host "Instructor day number")

# Step 1: Generate Team 16's unseen day audio + IMU stream and ground truth
& $PY door_scene.py --team 16 --day $DAY

# Step 2: Stream the 5-minute day live (1.0x real time) through the ESP32-S3 and Home Hub
& $PY play_scene.py --team 16 --port $PORT --day $DAY --place sram --kernel simd --set word_hop=10 word_thr=0.70 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.75 gest_need=3 gest_cool=2.00 awake=6.00 --hub http://127.0.0.1:8000 --tag demo
```

### What to Check Live During the 5-Minute Run

1. **Startup banner:**
   - `word model qat8 (int8, sram, simd) | gesture model qat8 (int8, sram, simd)`
   - `SETTINGS word_hop=10 word_thr=0.700 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.750 gest_need=3 gest_cool=2.00 awake=6.00`
   - `hub: team 16: battery model via A1 server http://127.0.0.1:8001; days left at the start of the day: ...` (no `WARNING` and no `MOCK`).
2. **Board decisions & hub replies (0–300 s):**
   - `wave` or `knock` wakes the doorbell (`ACTION VISITOR`), increments today's visitor count (`rings_per_day`), updates the A1 `days_left` estimate, and prints `Visitor #k today. Battery: about X days left.`
   - Within the `6.00 s` awake window: `"go"` -> `RING`, `"on"` or `circle` -> `MESSAGE`, `"stop"` or `"off"` -> `CANCEL`, `shake` -> `URGENT`. Words spoken while asleep (passers-by / chatter) produce no action.
   - `tilt` toggles `ACTION DND` (`Do not disturb is ON...` / `Do not disturb is OFF.`). While DND is ON:
     - `ring` and `message` are still detected and logged, with reply `A visitor triggered '...' (...), but do not disturb is on: held for later.` (`notified=false`).
     - `urgent` (`shake`) always passes through DND immediately (`URGENT: a visitor needs you at the door now...`, `notified=true`).
3. **Completion summary (at 300 s):**
   - Board stage timing breakdown (~`25.5%` total CPU busy; ~`10,170,013` bytes in; ~`1.6–1.9 KB` detections/decisions out; zero audio/IMU bytes leave the board).
   - Hub summary: every action has a reply, record mean and maximum latency, no `hub problem:` lines.
   - Scorer table printed and final line reads:
     `VALID run, saved run_16_day<N>_demo.json`

*(To inspect the full hub event log after the run: `Invoke-RestMethod http://127.0.0.1:8000/log | ConvertTo-Json -Depth 5`.)*

---

## 4. Retry Protocol If `RUN INVALID` Happens

Per Section 5 and Section 8 of the project brief, a run is marked `RUN INVALID` only on infrastructure loss (missing samples, bad CRC/frame length, dropped return frames, or serial disconnect/reset before `why=end`). **An invalid run is never marked down, and up to two retries are permitted.**

If `RUN INVALID` prints:

1. **Do not regenerate the scene and do not delete files.** `scene_16_day<N>.npz` is already on disk, and `play_scene.py` never overwrites existing `run_*.json` logs (it appends `_HHMMSS.json` automatically).
2. **Check the USB link and close port hogs:**
   - Ensure no Serial Monitor or background tool opened `$PORT`, and ensure the laptop is plugged into AC power with sleep disabled.
   - Reseat the USB data cable directly into a laptop USB port (avoid loose hubs).
   - Re-check the COM port name in case Windows re-enumerated USB CDC after a cable bump:
     ```powershell
     & $PY board_link.py ports
     ```
     Update `$PORT` if the COM number changed.
3. **Re-apply and verify frozen board settings after any reset:**
   ```powershell
   & $PY board_link.py --port $PORT send "PLACE word sram"
   & $PY board_link.py --port $PORT send "PLACE gesture sram"
   & $PY board_link.py --port $PORT send "KERNEL word simd"
   & $PY board_link.py --port $PORT send "KERNEL gesture simd"
   & $PY board_link.py --port $PORT send "SET word_hop=10 word_thr=0.70 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.75 gest_need=3 gest_cool=2.00 awake=6.00"
   & $PY board_link.py --port $PORT info
   ```
4. **Confirm A1 and Hub are still up:**
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   ```
   (`play_scene.py` calls `POST /start` automatically at the beginning of the retry, resetting `visitors=0`, `dnd=false`, `held=0`, and `log=[]`.)
5. **Re-run the live demo command (Retry 1, and Retry 2 if required):**
   ```powershell
   & $PY play_scene.py --team 16 --port $PORT --day $DAY --place sram --kernel simd --set word_hop=10 word_thr=0.70 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.75 gest_need=3 gest_cool=2.00 awake=6.00 --hub http://127.0.0.1:8000 --tag demo
   ```

---

## 5. Live Narration Cue Sheet (While the 5-Minute Stream Plays)

- **Ears & Word Model (A2 + A3):** Laptop streams 16 kHz audio (`320` int16 samples every `20 ms`) over USB at `921600` baud. The ESP32-S3 computes 13 MFCCs per frame on-board (~`1.78 ms` per frame) and runs the 8-bit QAT word MLP (`637 -> 64 -> 32 -> 6`) every `word_hop=10` frames (`5 Hz`, ~`696 us` in SRAM + ESP-NN SIMD) with `word_thr=0.70`, `word_need=2`, `word_cool=1.0 s`.
- **Gestures & Door Rules (A4 + Streaming Logic):** Laptop streams 6-axis IMU at `50 Hz` (`1` sample every `20 ms`). The 8-bit QAT gesture MLP (`600 -> 64 -> 32 -> 6`) runs every `gest_hop=10` samples (`5 Hz`, ~`643 us` in SRAM + SIMD) with `gest_thr=0.75`, `gest_cool=2.0 s`, requiring 2 consecutive windows for short `knock` gestures and 3 for `wave` and other gestures. `wave`/`knock` opens a `6.0 s` `awake` window for one visitor command; `tilt` toggles DND at any time.
- **Hardware Placement, Kernels & Privacy Cost:** Moving both int8 models to internal SRAM with ESP-NN `simd` cuts inference from ~`4.32 ms` / `4.06 ms` (`flash` + `c`) to ~`0.69 ms` / `0.62 ms` (~6.3x–6.5x speedup). Total board busy time is ~`76.4 s` out of `300 s` (~`25.5%` of one core, dominated by MFCCs and USB framing). Roughly `10.17 MB` enters the board per day, while only ~`1.7 KB` of symbolic detections and decisions leaves—raw audio never leaves the device.
- **Home Hub, Battery Brain & Responsible AI (A1 + Hub):** For every decision, the FastAPI hub feeds today's cumulative `visitors` as `rings_per_day` to Team 16's Assignment 1 `BatteryNet`, enforces DND (`ring`/`message` held, `urgent` passes through), and emits deterministic factual templates with accurate battery days and no hallucinated claims or external network traffic.
