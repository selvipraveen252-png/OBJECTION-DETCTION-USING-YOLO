import streamlit as st
import os
import sys
import numpy as np
import cv2
import pandas as pd
from PIL import Image
import plotly.express as px
import time

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# --- CACHED DETECTOR HANDLER ---
@st.cache_resource
def get_detector(model_file, conf, iou):
    try:
        from detector import YOLODetector
        det = YOLODetector(model_path=model_file, conf_threshold=conf, iou_threshold=iou)
        return det
    except Exception as e:
        st.error(f"❌ Initialization Error: {e}")
        return None

# --- CONFIGURATION ---
st.set_page_config(
    page_title="VisionX | Professional Object Intelligence",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
    .stApp { background: #0F1116; color: #E0E0E0; }
    .main-card { background: #1A1D23; border-radius: 15px; border: 1px solid #30363D; padding: 25px; }
    header { visibility: hidden; }
    .status-badge { background: rgba(56, 189, 248, 0.1); color: #38BDF8; padding: 5px 15px; border-radius: 12px; font-weight: bold; border: 1px solid rgba(56, 189, 248, 0.4); }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 👁️ VISION X PRO")
    st.divider()
    
    st.markdown("### Settings")
    model_choice = st.selectbox("Intelligence Core", ["yolov8m.pt", "yolov8n.pt"], index=0)
    conf_level = st.slider("Confidence Limit (%)", 10, 95, 45) / 100.0
    iou_level = st.slider("IOU Sensitivity (%)", 10, 95, 50) / 100.0
    
    st.divider()
    st.markdown("### Engine Status")
    st.write("● Pipeline: Efficient")
    st.write("● Buffer: Optimized")
    
    if st.button("Restart Engine"):
        st.session_state.clear()
        st.rerun()

st.title("👁️ VisionX AI Control Center")
st.markdown("<span class='status-badge'>SYSTEM: ONLINE</span>", unsafe_allow_html=True)
st.write("")

# Check local model files
model_path = os.path.join(BASE_DIR, model_choice)
if not os.path.exists(model_path):
    st.warning(f"⚠️ Model '{model_choice}' not found locally. It will attempt to download on first run.")

detector = get_detector(model_path if os.path.exists(model_path) else model_choice, conf_level, iou_level)

if detector:
    detector.set_config(conf=conf_level, iou=iou_level)
    
    tab1, tab2, tab3 = st.tabs(["🖼️ Image Scan", "🎞️ Video Sequence", "🔭 Live Monitor"])
    
    with tab1:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("#### Input Source")
            u_img = st.file_uploader("Upload Scanning Image", type=["jpg", "png", "jpeg"])
            if u_img:
                img_data = np.asarray(bytearray(u_img.read()), dtype=np.uint8)
                img = cv2.imdecode(img_data, 1)
                st.image(img, channels="BGR", use_container_width=True)
                if st.button("PROCESS FRAME"):
                    with st.spinner("Analyzing..."):
                        # Fix: Ensure img is not None
                        if img is not None:
                            results = detector.detect(img, track=False)
                            p_img, detections = detector.draw_detections(img.copy(), results)
                            st.session_state.scan_res = {"img": p_img, "data": detections}
                        else:
                            st.error("Could not decode image.")
        with c2:
            if "scan_res" in st.session_state:
                res = st.session_state.scan_res
                st.markdown("#### Detection Result")
                st.image(res['img'], channels="BGR", use_container_width=True)
                if res['data']:
                    df = pd.DataFrame(res['data'])
                    counts = df['name'].value_counts().reset_index()
                    counts.columns = ['Object', 'Count']
                    fig = px.bar(counts, x='Object', y='Count', color='Object', template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No significant objects identified.")

    with tab2:
        st.markdown("#### Sequential File Analysis")
        u_vid = st.file_uploader("Upload Scanning Video", type=["mp4", "avi"])
        if u_vid:
            temp_vid = "temp_scan.mp4"
            with open(temp_vid, "wb") as f: f.write(u_vid.getbuffer())
            st.video(u_vid)
            if st.button("RUN DEEP SCAN"):
                cap = cv2.VideoCapture(temp_vid)
                f_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                step = max(1, f_count // 15)
                sum_log = []
                p_bar = st.progress(0)
                for i in range(0, f_count, step):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ret, fr = cap.read()
                    if not ret: break
                    res = detector.detect(fr, track=False)
                    _, det_log = detector.draw_detections(fr, res)
                    for d in det_log: sum_log.append(d['name'])
                    p_bar.progress(min(i / f_count, 1.0))
                cap.release()
                p_bar.empty()
                st.success("✅ Sequence Scan Complete")
                if sum_log:
                    st.write("Classification Summary:")
                    st.table(pd.Series(sum_log).value_counts().reset_index().rename(columns={"index":"Object", 0:"Frequency"}))
                else: st.write("No patterns found.")

    with tab3:
        st.markdown("#### Live Surveillance Module")
        live_btn = st.checkbox("ACTIVATE LIVE FEED")
        f_placeholder = st.empty()
        
        if live_btn:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Camera Error: Source not found or in use.")
            else:
                while live_btn:
                    ret, frame = cap.read()
                    if not ret: break
                    # Resize to 640 for faster UI response
                    frame = cv2.resize(frame, (640, 480))
                    res = detector.detect(frame, track=True)
                    p_frame, d_list = detector.draw_detections(frame, res)
                    f_placeholder.image(p_frame, channels="BGR", use_container_width=True)
                    # We need a small sleep to allow streamlit to process other interactions
                    time.sleep(0.01)
                cap.release()
else:
    st.error("Failed to initialize the Neural Engine. Please check local logs.")
