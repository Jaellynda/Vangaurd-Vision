# Vanguard Vision: construction-site safety auditor

![tests](https://github.com/Jaellynda/Vangaurd-Vision/actions/workflows/tests.yml/badge.svg)

**Live app:** https://vangaurd-vision.streamlit.app/

Vanguard Vision checks a construction-site photo for two kinds of risk:

1. **PPE compliance:** missing hearing protection, detected by a YOLO11n model I fine-tuned (`best.pt`).
2. **Person–vehicle proximity:** people too close to trucks, buses, and other vehicles, using the stock YOLO11n COCO detector plus a scale-independent distance rule.

An optional LLM step turns the audit into a three-sentence incident note for a supervisor.

It's the proactive companion to [Sentinel Dispatch](https://github.com/Jaellynda/Sentinel_Dispatch): Sentinel helps after an emergency is called, and Vanguard aims to catch hazards before one happens.

## How it works

```
image ─┬─► best.pt (custom YOLO11n)  ─► earplug / no-earplug / wearpack ─┐
       └─► yolo11n.pt (COCO)         ─► person, truck, bus, car, ...     ─┤
                                                                          ▼
                       safety.py: PPE counts + proximity breaches ─► status
                                                                          │
                                         optional: Groq Llama 3.3 report ◄┘
```

**Proximity in person-heights.** A fixed pixel threshold means something different in a close-up than in a wide CCTV frame. `safety.py` measures the shortest gap between a person's box and a vehicle's box and divides it by that person's height in pixels. A threshold of `1.0` means "closer than about one body length", whatever the image resolution. The tests check that scaling an image 3× doesn't change the verdict.

**Edge gap, not centre distance.** Measuring centre to centre makes a person standing next to a 10 m truck look far away. Measuring between box edges doesn't.

**Grounded LLM reports.** The model receives only the structured telemetry (counts, breach distances, status), is told not to invent details, and is told to note that a person should confirm the automated detections. The dashboard works fully without an API key.

## PPE model

Fine-tuned from `yolo11n.pt` on the *Construction-Site-Safety* dataset (Roboflow), 25 epochs at 640 px, batch 16.

| Metric (validation set) | Value |
|---|---|
| Precision | 0.787 |
| Recall | 0.829 |
| mAP@50 | 0.849 |
| mAP@50–95 | 0.672 |
| Classes | `earplug`, `no-earplug`, `wearpack` |
| Inference | ~56 ms per image on a laptop CPU (Apple Silicon), 5.4 MB weights |

These numbers are read directly from the training checkpoint (`best.pt`).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py               # optional: export GROQ_API_KEY=...
pytest -q                          # safety-logic tests, no GPU or weights needed
```

`yolo11n.pt` downloads automatically the first time the app runs.

## Repository

```
app.py            Streamlit dashboard: upload, detect, annotate, audit, report
safety.py         Detection dataclass, edge-gap distance, audit + telemetry (pure Python)
best.pt           Fine-tuned YOLO11n PPE weights
tests/            Unit tests for the safety rules
```

## Limitations

- **2D images can't measure depth.** A worker standing in front of a bus overlaps it in the image even when they're metres away. Real deployment would need depth estimation, multiple cameras, or ground-plane calibration.
- The PPE model covers hearing protection and coveralls only. Hard hats and high-visibility vests would need more labelled data.
- 25 epochs is a short training run, and more data augmentation and epochs would likely improve mAP.
- Automated detections support a safety inspection and should never replace one.

## Roadmap

- Add hard-hat and vest classes, and report per-class precision and recall
- Video and RTSP stream support with per-track alerts (ByteTrack)
- Export to ONNX/TensorRT and benchmark on a Jetson-class edge device

## Tech stack

Ultralytics YOLO11 · OpenCV · Streamlit · Groq (Llama 3.3 70B) · Python
