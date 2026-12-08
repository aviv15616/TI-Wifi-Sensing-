# TI-Wifi Sensing AI Agent

WiFi CSI (Channel State Information)-based human presence sensing on the TI
CC35X1, trained on two scenarios:

- **In-room** — presence detection within the same room as the WiFi AP.
- **Out-of-room / NLOS** — through-wall / non-line-of-sight presence
  detection ("out 1" = target behind a wall from the AP).

A small CNN (`SimpleCNN2D_BN`) is trained on windowed CSI amplitude/FFT
features, quantized (QAT) and compiled with TVM into C source, then linked
into CC35X1 firmware for on-device inference.

## Repository layout

```
Dataset/                 (presence/no_presence .npy windows)
  InRoom/                 Labeled in-room sessions 
  OutRoom/                Labeled out-of-room sessions 

Scripts/
  training/               Preprocessing, model, training, and TVM/QAT pipeline
  recording/
    RecordInterface/        The live CSI Dataset Recorder + UART Terminal GUI

network_terminal_LP_EM_CC35X1_freertos_ticlang/
                          CC35X1 firmware project (CCS/Theia). Runs the
                          TVM-compiled model on-device; see its README.html.

environment.yml           Conda env spec (name: ti-quant)
requirements.txt          Pinned pip requirements (alternative to conda)
```

## Pipeline

1. **Record** — `Scripts/recording/RecordInterface/main_record.py` runs a
   GUI that connects to the LaunchPad over UART, starts a broadcast.py
   traffic generator, and saves CSI packets to CSV under
   `Dataset/RawRecordings/`, optionally alongside a webcam+YOLO
   ground-truth CSV (`camera_yolo.py`) for automatic presence labeling.
   `outside_yolo_recorder.py` is a standalone variant for outdoor/NLOS
   ground-truth capture without the full recorder GUI.

2. **Preprocess** — `Scripts/training/preprocessing.py` reads raw recording
   CSVs + their `*_camera_yolo.csv` labels, slides a 1s window over each
   session, and writes labeled `.npy` window tensors (log-magnitude
   time/subcarrier FFT) to `Dataset/YoloLabeled/<session>/{presence,no_presence}/`.
   `Scripts/training/visualize_csi.py` helps pick per-session variance
   thresholds before labeling; `session_movie.py` is an interactive viewer
   for reviewing a single session's labeling.

3. **Train** — `Scripts/training/main.py` trains `SimpleCNN2D_BN`
   (`define_model_wifi.py`) on a `Dataset/InRoom` or `Dataset/OutRoom`-shaped
   folder (`define_dataloader_wifi.py` builds the index/splits/loaders),
   in float or QAT mode, and exports `model.onnx`. See `main.py --help` for
   the full flag list (scheduler, QAT calibration, SE attention, etc.).

4. **Compile / quantize** — the ONNX model is quantized via TI's TINIE
   quantization library (not included — see
   [below](#third-party--ti-provided-code)), then compiled
   with `tvmc` into C source (`lib0.c`, `lib1.c`, `devc.c`,
   `tvmgen_default.h`) targeting `cortex-m33`:

   ```
   tvmc compile --target="c, ti-npu type=soft" --target-c-mcpu=cortex-m33 model.onnx -o artifacts.tar
   ```

   then extract the tar to get `lib0.c`/`lib1.c`/`devc.c` for the next step.

5. **Deploy** — the compiled model files are copied into
   `network_terminal_LP_EM_CC35X1_freertos_ticlang/tvm_model/` (in-room) or
   `tvm_model_outroom/` (out-of-room, with TVM symbols renamed to avoid
   collisions between the two models), and **both** are built into the same
   firmware image — the board isn't flashed with one or the other, it
   carries both models at once and picks between them at runtime (see
   "Running the deployed models" below).

### Which QAT run is currently deployed

| | run | dataset (current path) | epochs (best) | test acc. after conversion |
|---|---|---|---|---|
| **In-room** (`tvm_model/`) | `results_conv2d_qat/20260610_013026` | `Dataset/InRoom` | 200 (6) | 0.988527 |
| **Out-of-room** (`tvm_model_outroom/`) | `results_conv2d_qat/20260719_180716` | `Dataset/OutRoom` | 150 (119) | 0.985395 |

To reproduce either one: `python main.py --mode qat` with that run's
`metrics.txt` hyperparameters (scheduler, lr, weight-decay, etc.) against
the corresponding `Dataset/InRoom` or `Dataset/OutRoom` folder, then
quantize + `tvmc compile` as in step 4.

### Running the deployed models

Not documented anywhere else in this repo or in the firmware's own
`README.html` — traced from `gui.py` and `wlan_cmd.c`/`str.c`. Live
inference needs the same network setup as recording (the board isn't
useful in isolation — it needs RF traffic to sample CSI from, generated
by the PC's broadcaster):

1. **The PC must be on the same WiFi network as the LaunchPad** — CSI is
   sampled from real traffic between them; without a live link there's
   nothing to run inference on.
2. Run the recorder GUI (`RecordInterface/main_record.py`) and connect its
   UART to the LaunchPad. This isn't optional tooling — it's what actually
   drives the correct startup sequence, which has a real timing dependency
   (documented in `gui.py`'s `send_post_connect_commands`): sending
   `csi_get_results` too early collides with the WiFi connection manager's
   state machine and disconnects the board.
3. Pressing **Start** in the GUI runs, in order:
   - `wlan_connect -s "<ssid>" -t <sectype> [-p "<password>"]` (skipped if
     the device already auto-connected to a saved profile)
   - waits for the device to report it has an IP
   - starts `broadcast.py` on the PC, targeting the LaunchPad's IP — this
     is the actual RF traffic CSI gets extracted from
   - `iperf -s -u -p 5004` on the device
   - `csi_enable <pc_ip>` — note this needs the PC's IP as an argument,
     not bare `csi_enable`
   - waits for the device's IP *reconfirmation* (a second, distinct UART
     message) before proceeding — this is the race-condition guard above
   - `csi_get_results`, which then prompts on UART: `Inference mode? (in/out): `
     — `in` runs the in-room model (`presence_inference.c`), `out` runs
     the out-of-room model (`out_presence_inference.c`)
4. `csi_disable` stops capture and resets both models' state.

`csi_get_results` sets the mode for that session only — every incoming CSI
packet is routed to one model or the other (`g_inference_mode` in
`wlan_cmd.c`) until you run `csi_get_results` again. To switch models,
run `csi_get_results` again and answer the prompt differently — no need
to redo the WiFi/broadcast setup.

Recording happens to a CSV as a side effect of this same flow; if you only
want to watch live inference output on the UART terminal, that's fine to
ignore.

## Setup

Conda (recommended, matches the pinned environment used for training):

```
conda env create -f environment.yml
conda activate ti-quant
```

or pip:

```
pip install -r requirements.txt
```

## Third-party / TI-provided code

The CC35X1 SDK/firmware base (`network_terminal_LP_EM_CC35X1_freertos_ticlang/`)
was provided to us by Texas Instruments and has been modified by this
project's authors for our specific model architecture and use case. All
original TI copyright and licensing notices in those files have been
preserved as-is.

**The TINIE quantization library is not included in this repository.** It
is proprietary Texas Instruments software. QAT training
(`main.py --mode qat`) needs it: **contact Texas Instruments to obtain it**,
then place it in `Scripts/training/tinie_quantization_utd_092025/` (see the
README in that folder). Float training does not need it.

## Limitations

The current model detects presence from *motion* in the CSI signal — it
does not detect a person who is present but stationary (static presence).
Distinguishing static presence from an empty room would need a more
advanced model (and likely different features, since the CSI signature of
a motionless person is much closer to the static/no-presence baseline than
a moving one).

## Notes

- `Dataset/RawRecordings` is gitignored — it's not meant to be committed (it's large raw
  data). create it via the recording gui
  steps above, or copy it in from wherever your recordings live.
- Every script under `Scripts/` has a module docstring describing its role
  and how it's invoked — start there before diving into any one file.
- The firmware project has its own `README.html` with CCS-specific build
  instructions.

## Demo
The image below is a link to a youtube demo video for an integrated version of the recording gui, using csi solicitation instead of an external computer broadcasting packets to the device, in order to light a bulb on the device (Green for Out of Room presence, red for no presence) the integrated version of the sdk and recording gui appears in https://github.com/OrBibi/tuya_csi

[![Demo](https://img.youtube.com/vi/0rebiQb_me8/hqdefault.jpg)](https://youtu.be/0rebiQb_me8)

## Authors

Aviv Neeman, Noa Shalom, Meir Shuker
