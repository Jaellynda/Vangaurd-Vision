"""Vanguard Vision — Streamlit safety auditor.

Run:  streamlit run app.py      (optional: export GROQ_API_KEY=...)
"""

import json
import os

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from safety import COMPLIANT_CLASSES, VIOLATION_CLASSES, Detection, audit

HERE = os.path.dirname(os.path.abspath(__file__))
PPE_WEIGHTS = os.path.join(HERE, "best.pt")
SCENE_WEIGHTS = "yolo11n.pt"  # stock COCO model; ultralytics downloads it on first run

st.set_page_config(page_title="Vanguard Vision", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_models():
    return YOLO(PPE_WEIGHTS), YOLO(SCENE_WEIGHTS)


def get_groq_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml locally
        key = None
    return key or os.getenv("GROQ_API_KEY")


def to_detections(result) -> list[Detection]:
    names = result.names
    return [Detection(names[int(b.cls)], tuple(b.xyxy[0].tolist()), float(b.conf)) for b in result.boxes]


def draw(image: np.ndarray, scene, ppe, audit_result) -> np.ndarray:
    img = image.copy()
    colours = {"person": (255, 160, 0)}
    for d in scene:
        x1, y1, x2, y2 = map(int, d.box)
        c = colours.get(d.label, (0, 200, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, f"{d.label} {d.conf:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    for d in ppe:
        x1, y1, x2, y2 = map(int, d.box)
        c = (0, 0, 255) if d.label in VIOLATION_CLASSES else (0, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, d.label, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    for b in audit_result.breaches:
        p = tuple(map(int, b.person.center))
        v = tuple(map(int, b.vehicle.center))
        cv2.line(img, p, v, (0, 0, 255), 3)
    return img


st.title("🛡️ Vanguard Vision: construction-site safety auditor")
st.caption(
    "Two detectors: a YOLO11n model fine-tuned for hearing protection and coveralls (earplug / no-earplug / wearpack), "
    "plus the stock YOLO11n COCO model for people and vehicles. Proximity is measured in person-heights."
)

st.sidebar.header("Control panel")
threshold = st.sidebar.slider("Proximity alert (gap in person-heights)", 0.1, 3.0, 1.0, 0.1,
                              help="Alert when the gap between a person's box and a vehicle's box is smaller than this.")
conf = st.sidebar.slider("Detection confidence", 0.05, 0.95, 0.35, 0.05)

uploaded = st.file_uploader("Upload a construction-site image", type=["jpg", "jpeg", "png"])

if uploaded:
    if not os.path.exists(PPE_WEIGHTS):
        st.error("best.pt not found next to app.py.")
        st.stop()
    ppe_model, scene_model = load_models()
    image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)

    with st.spinner("Running detectors..."):
        ppe = to_detections(ppe_model.predict(image, conf=conf, verbose=False)[0])
        scene = to_detections(scene_model.predict(image, conf=conf, verbose=False)[0])
        result = audit(scene, ppe, threshold)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(draw(image, scene, ppe, result), channels="BGR", use_container_width=True)
    with col2:
        st.subheader("Audit")
        if result.status == "CRITICAL":
            st.error(f"Proximity breach: {len(result.breaches)} person–vehicle pair(s) inside the buffer")
        elif result.status == "WARNING":
            st.warning(f"PPE issue: {result.ppe_violations} missing hearing protection")
        else:
            st.success("No proximity breaches or PPE violations detected")

        m1, m2 = st.columns(2)
        m1.metric("People", result.people)
        m2.metric("Vehicles", result.vehicles)
        for b in result.breaches[:5]:
            st.write(f"- person ↔ {b.vehicle.label}: gap {b.distance_person_heights:.2f} person-heights")
        if result.ppe_counts:
            st.markdown("**PPE detections**")
            for label, n in sorted(result.ppe_counts.items()):
                icon = "❌" if label in VIOLATION_CLASSES else "✅" if label in COMPLIANT_CLASSES else "•"
                st.write(f"{icon} {label}: {n}")

        with st.expander("Raw telemetry"):
            st.json(result.telemetry())

        st.divider()
        key = get_groq_key()
        if st.button("Write incident report", disabled=not key, help=None if key else "Set GROQ_API_KEY to enable"):
            from groq import Groq

            prompt = (
                "You are a construction-site safety officer. Using ONLY the detection telemetry below, write a "
                "3-sentence incident note: what was observed, the risk, and one corrective action. "
                "If the status is CLEAR, say no issues were detected. Do not invent details that aren't in the data. "
                "Note that detections are automated and should be confirmed by a person on site.\n\n"
                f"Telemetry: {json.dumps(result.telemetry())}"
            )
            try:
                with st.spinner("Drafting..."):
                    out = Groq(api_key=key).chat.completions.create(
                        model="llama-3.3-70b-versatile", temperature=0,
                        messages=[{"role": "user", "content": prompt}],
                    )
                st.info(out.choices[0].message.content)
            except Exception as exc:
                st.warning(f"Report unavailable ({type(exc).__name__}). The audit above is unaffected.")

st.divider()
st.caption("Automated detections support, and never replace, an on-site safety inspection.")
