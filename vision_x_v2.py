import streamlit as st
import os
import sys
import numpy as np
import cv2
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import datetime
import base64

# --- SYSTEM SETUP ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

try:
    from detector import YOLODetector
except ImportError:
    st.error("❌ Could not find 'detector.py'. Please ensure it's in the same directory.")
    st.stop()

# --- THEME & STYLING ---
st.set_page_config(
    page_title="VisionX V2 | Advanced Object Intelligence",
    page_icon="🦾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    :root {
        --primary: #6366f1;
        --secondary: #ec4899;
        --bg-dark: #0f172a;
        --card-bg: rgba(30, 41, 59, 0.7);
        --glass-border: rgba(255, 255, 255, 0.1);
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
        color: #f8fafc;
    }

    /* Glass Panels */
    div[data-testid="stVerticalBlock"] > div > div > div.element-container {
        margin-bottom: 0.5rem;
    }
    
    .main-card {
        background: var(--card-bg);
        backdrop-filter: blur(12px);
        border: 1px solid var(--glass-border);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 1.5rem;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95) !important;
        border-right: 1px solid var(--glass-border);
    }
    
    .stButton>button {
        background: linear-gradient(90deg, var(--primary), var(--secondary)) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
    }

    /* Custom Titles */
    .premium-title {
        background: linear-gradient(90deg, #818cf8, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }

    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        background: rgba(34, 197, 94, 0.1);
        color: #22c55e;
        border: 1px solid rgba(34, 197, 94, 0.2);
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        color: #f8fafc !important;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 10px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- CACHED DETECTOR ---
@st.cache_resource
def load_detector_model(model_name, conf, iou):
    model_path = os.path.join(BASE_DIR, model_name)
    # Use existing weights if they exist, otherwise download automatically
    weights = model_path if os.path.exists(model_path) else model_name
    return YOLODetector(model_path=weights, conf_threshold=conf, iou_threshold=iou)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>🛰️ VisionX V2</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8;'>Enterprise Intelligence Suite</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("### 🔥 Neural Core")
    model_options = ["yolov8m.pt", "yolov8n.pt", "yolov8s.pt", "yolov8l.pt"]
    selected_model = st.selectbox("Intelligence Level", model_options, index=0)
    
    st.markdown("### 🎛️ Sensitivity")
    conf_val = st.slider("Confidence Gate (%)", 1, 100, 45) / 100.0
    iou_val = st.slider("Overlapping (IOU) (%)", 1, 100, 50) / 100.0
    
    st.divider()
    st.markdown("### 📊 Metrics Tracking")
    track_objects = st.toggle("Enable Trajectory Tracking", value=True)
    show_labels = st.toggle("Overlay Identifiers", value=True)
    
    st.divider()
    if st.sidebar.button("♻️ Reset Pipeline"):
        st.session_state.clear()
        st.rerun()

    st.markdown("<br><br><p style='font-size: 0.7rem; color: #64748b;'>Engine V2.0.4 | CUDA Enabled</p>", unsafe_allow_html=True)

# --- HEADER ---
c1, c2 = st.columns([3, 1])
with c1:
    st.markdown("<h1 class='premium-title'>Professional Object Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<div class='status-pill'>SYSTEM ENGINE: ACTIVE</div>", unsafe_allow_html=True)
with c2:
    st.write("")
    st.write("")
    if st.button("📥 EXPORT LOGS"):
        if 'history' in st.session_state and st.session_state.history:
            df = pd.DataFrame(st.session_state.history)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download CSV Report", csv, "detection_report.csv", "text/csv")
        else:
            st.warning("No data to export.")

# --- DETECTOR INITIALIZATION ---
detector = load_detector_model(selected_model, conf_val, iou_val)
detector.set_config(conf=conf_val, iou=iou_val)

# --- MAIN DASHBOARD ---
tab1, tab2, tab3, tab4 = st.tabs(["🖼️ Image Analysis", "🎞️ Video Batch", "🔭 Real-time Feed", "📜 Ops History"])

# Helper: Store detection history
if 'history' not in st.session_state:
    st.session_state.history = []

def update_history(detections):
    ts = datetime.now().strftime("%H:%M:%S")
    for d in detections:
        st.session_state.history.append({
            "Timestamp": ts,
            "Class": d['name'],
            "Confidence": round(d['conf'], 2),
            "Track_ID": d['id'] if d['id'] is not None else "N/A"
        })
    # Keep last 1000 items
    if len(st.session_state.history) > 1000:
        st.session_state.history = st.session_state.history[-1000:]

# TAB 1: IMAGE ANALYSIS
with tab1:
    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.markdown("### 📤 Upload Frame")
        uploaded_file = st.file_uploader("Drop image here...", type=["jpg", "jpeg", "png", "webp"])
        
        if uploaded_file:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            raw_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            st.image(raw_img, channels="BGR", caption="Original Input", use_container_width=True)
            
            if st.button("RUN DEEP INSPECTION"):
                with st.spinner("Analyzing neural patterns..."):
                    results = detector.detect(raw_img, track=False)
                    processed_img, detections = detector.draw_detections(raw_img.copy(), results)
                    st.session_state.img_res = (processed_img, detections)
                    update_history(detections)

    with col_r:
        if 'img_res' in st.session_state:
            res_img, data = st.session_state.img_res
            st.markdown("### 🎯 Detection Mapping")
            st.image(res_img, channels="BGR", use_container_width=True)
            
            if data:
                # Distribution Chart
                df = pd.DataFrame(data)
                counts = df['name'].value_counts().reset_index()
                counts.columns = ['Object', 'Count']
                fig = px.pie(counts, values='Count', names='Object', 
                           title="Distribution Analysis", 
                           color_discrete_sequence=px.colors.qualitative.Prism,
                           hole=0.4)
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                                font_color="#f8fafc", showlegend=True)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No objects detected above threshold.")

# TAB 2: VIDEO BATCH
with tab2:
    st.markdown("### 🎞️ Video Sequence Processing")
    v_file = st.file_uploader("Select video file...", type=["mp4", "avi"])
    
    if v_file:
        t_vid_path = os.path.join(BASE_DIR, "temp_v2_scan.mp4")
        with open(t_vid_path, "wb") as f:
            f.write(v_file.getbuffer())
        
        st.video(v_file)
        
        if st.button("INITIATE SEQUENCE SCAN"):
            v_cap = cv2.VideoCapture(t_vid_path)
            total_f = int(v_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Sampling logic to avoid huge processing time
            sample_step = max(1, total_f // 20)
            all_v_detections = []
            
            preview_placeholder = st.empty()
            
            for i in range(0, total_f, sample_step):
                v_cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = v_cap.read()
                if not ret: break
                
                results = detector.detect(frame, track=False)
                p_v_frame, v_data = detector.draw_detections(frame, results)
                all_v_detections.extend(v_data)
                
                # Show intermittent preview
                preview_placeholder.image(p_v_frame, channels="BGR", width=400, caption=f"Processing Frame {i}")
                
                progress_bar.progress(i / total_f)
                status_text.text(f"Neural Scanning: {int((i/total_f)*100)}%")
            
            v_cap.release()
            progress_bar.empty()
            status_text.success("✅ Sequence Analysis Finished")
            update_history(all_v_detections)
            
            if all_v_detections:
                df_v = pd.DataFrame(all_v_detections)
                fig_v = px.bar(df_v['name'].value_counts(), title="Sequence Composition", labels={'index':'Object', 'value':'Frequency'})
                fig_v.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color="#f8fafc")
                st.plotly_chart(fig_v, use_container_width=True)

# TAB 3: REAL-TIME FEED
with tab3:
    st.markdown("### 🔭 Real-time Surveillance Module")
    live_active = st.toggle("ACTIVATE FEED", key="live_v2")
    
    col1, col2 = st.columns([2, 1])
    
    live_frame_slot = col1.empty()
    live_stats_slot = col2.empty()
    
    if live_active:
        camera = cv2.VideoCapture(0)
        fps_last_time = time.time()
        
        while live_active:
            ret, frame = camera.read()
            if not ret:
                st.error("Camera disconnection detected.")
                break
            
            # Inference
            res = detector.detect(frame, track=track_objects)
            processed, ds = detector.draw_detections(frame, res)
            
            # FPS Stats
            curr_time = time.time()
            fps = 1 / (curr_time - fps_last_time)
            fps_last_time = curr_time
            
            # Display
            live_frame_slot.image(processed, channels="BGR", use_container_width=True)
            
            with live_stats_slot:
                st.markdown(f"""
                <div class='main-card'>
                    <h4 style='margin-top:0'>📡 Live Analytics</h4>
                    <p style='font-size: 0.9rem; color: #94a3b8;'>Stream Performance: <b>{fps:.1f} FPS</b></p>
                    <p style='font-size: 0.9rem; color: #94a3b8;'>Detected Objects: <b>{len(ds)}</b></p>
                    <hr style='border: 0.5px solid rgba(255,255,255,0.1)'>
                """, unsafe_allow_html=True)
                
                if ds:
                    for d in ds[:10]: # Top 10
                        st.markdown(f"🔹 **{d['name']}** ({int(d['conf']*100)}%)")
                else:
                    st.write("Scanning horizon...")
                st.markdown("</div>", unsafe_allow_html=True)
            
            time.sleep(0.01)
        camera.release()

# TAB 4: OPS HISTORY
with tab4:
    st.markdown("### 📜 System Operations Log")
    if st.session_state.history:
        h_df = pd.DataFrame(st.session_state.history).iloc[::-1] # Newest first
        st.dataframe(h_df, use_container_width=True)
        
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No detections logged in this session.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #475569;'>Powered by VisionX AI Core • Ultralytics YOLOv8 • Streamlit Professional</p>", unsafe_allow_html=True)
