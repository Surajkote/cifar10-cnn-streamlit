import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import os
from model import CIFAR10CNN

# ------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------
st.set_page_config(page_title="CIFAR-10 | AI Detector", layout="centered")

# New 3-stop gold gradient background
grad1 = "#7A4E2E"
grad2 = "#A97445"
grad3 = "#C38E53"

neon1 = "#ff33aa"
neon2 = "#00aaff"

# ------------------------------------------------------
# GLOBAL CSS
# ------------------------------------------------------
st.markdown(f"""
<style>

html, body, .stApp, .main, [class*="view-container"] {{
    background: linear-gradient(90deg, {grad1}, {grad2}, {grad3}) !important;
    font-family: 'Courier New', monospace !important;
    text-align: center !important;
}}

h1 {{
    font-size: 70px;
    font-weight: 900;
    margin-bottom: 15px;
    text-shadow: 0 0 14px {neon1};
}}

h2 {{
    font-size: 40px;
    font-weight: bold;
    text-shadow: 0 0 8px {neon2};
}}

h3 {{
    font-size: 30px;
}}

p, label {{
    font-size: 22px !important;
}}

.stTabs [data-baseweb="tab"] {{
    font-size: 34px !important;
    font-weight: 900 !important;
}}

button, .stButton>button {{
    font-size: 22px !important;
}}

.upload-box {{
    border: 3px dashed {neon1};
    border-radius: 18px;
    padding: 18px;
    background: rgba(255,255,255,0.25);
}}

.glass {{
    backdrop-filter: blur(12px);
    background: rgba(255,255,255,0.25);
    border-radius: 18px;
    padding: 25px;
    border: 2px solid rgba(255,255,255,0.4);
    box-shadow: 0 0 20px {neon1};
    width: 70%;
    margin: auto;
}}

.conf-bar {{
    width: 85%;
    height: 28px;
    border-radius: 22px;
    background: rgba(255,255,255,0.3);
    margin: auto;
    overflow: hidden;
}}

.conf-fill {{
    height: 100%;
    background: linear-gradient(90deg, {neon1}, {neon2});
    width: 0%;
    animation: growBar 1.8s ease forwards;
}}

@keyframes growBar {{
    from {{ width: 0%; }}
    to {{ width: VAR_CONF%; }}
}}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------
@st.cache_resource
def load_model():
    model = CIFAR10CNN()
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), "best_model.pth"), map_location="cpu"))
    model.eval()
    return model

model = load_model()

CLASSES = [
    ("Airplane", "🛩"), ("Automobile", "🚗"), ("Bird", "🐦"), ("Cat", "🐱"),
    ("Deer", "🦌"), ("Dog", "🐶"), ("Frog", "🐸"), ("Horse", "🐴"),
    ("Ship", "🚢"), ("Truck", "🚚")
]

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.2435,0.2616)),
])

# ------------------------------------------------------
# SESSION STATE FOR CAMERA LOGIC
# ------------------------------------------------------
if "camera_mode" not in st.session_state:
    st.session_state.camera_mode = False

if "cam_image" not in st.session_state:
    st.session_state.cam_image = None

# ------------------------------------------------------
# TABS
# ------------------------------------------------------
tab_home, tab_model, tab_about = st.tabs(["🏠 HOME", "🤖 MODEL", "ℹ️ ABOUT"])


# ======================================================
# HOME TAB
# ======================================================
with tab_home:

    st.markdown("<h1>IMAGE DETECTOR</h1>", unsafe_allow_html=True)
    st.markdown("<h2>CIFAR-10 | Deep Learning Vision</h2>", unsafe_allow_html=True)
    st.write("")

    # --------------------------------------------------
    # 🆕 NEW: CLASS LIST SHOWN BELOW THE SUBHEADING
    # --------------------------------------------------
    class_html = "<div style='font-size:26px; margin-bottom:20px;'>"
    for name, icon in CLASSES:
        class_html += f"{icon} <b>{name}</b> &nbsp;&nbsp; "
    class_html += "</div>"

    st.markdown(class_html, unsafe_allow_html=True)

    # ---------------- Upload Image ----------------
    st.markdown("<div class='upload-box'>", unsafe_allow_html=True)
    upload_img = st.file_uploader("Upload an image:", type=["jpg","jpeg","png"])
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # ---------------- Take Photo (centered) ----------------
    col = st.columns([1,2,1])
    with col[1]:
        if st.button("📸 Take Photo"):
            st.session_state.camera_mode = True
            st.session_state.cam_image = None

    # Show camera widget if enabled
    if st.session_state.camera_mode:
        cam_img = st.camera_input("Take a Photo", key="camera_input")
        if cam_img:
            st.session_state.cam_image = cam_img
            st.session_state.camera_mode = False

    # ---------------- Decide Image Source ----------------
    image_to_process = None
    source = None

    if upload_img:
        image_to_process = Image.open(upload_img).convert("RGB")
        source = "upload"

    elif st.session_state.cam_image:
        image_to_process = Image.open(st.session_state.cam_image).convert("RGB")
        source = "camera"

    # -----------------------------------------------------
    # PROCESS IMAGE + PREDICT
    # -----------------------------------------------------
    if image_to_process:

        st.image(image_to_process, width=320, caption="Input Image")

        # REMOVE IMAGE BUTTON (centered)
        del_col = st.columns([1,2,1])
        with del_col[1]:
            if st.button("❌ Remove Image"):
                if source == "upload":
                    upload_img = None
                if source == "camera":
                    st.session_state.cam_image = None
                st.rerun()

        img_tensor = transform(image_to_process).unsqueeze(0)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1)[0]

        top_prob, top_idx = torch.max(probs, dim=0)
        cls_name, cls_icon = CLASSES[top_idx.item()]
        percent = round(top_prob.item() * 100, 2)

        # Animate the bar
        st.markdown(
            f"<style>.conf-fill {{ width: {percent}%; }}</style>",
            unsafe_allow_html=True
        )

        # Prediction Display
        st.markdown(f"""
        <div class='glass'>
            <h2>{cls_icon} Prediction: {cls_name}</h2>
            <h3>Confidence: {percent}%</h3>
            <div class='conf-bar'>
                <div class='conf-fill'></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        # CENTER the "Show Class Confidences" button
        conf_col = st.columns([1,2,1])
        with conf_col[1]:
            show_conf = st.button("📊 Show Class Confidences")

        if show_conf:
            table_html = "<table style='margin:auto; font-size:22px;'><tr>"
            for _, icon in CLASSES:
                table_html += f"<th style='padding:10px'>{icon}</th>"
            table_html += "</tr><tr>"
            for i in range(10):
                table_html += f"<td style='padding:10px'>{probs[i].item()*100:.2f}%</td>"
            table_html += "</tr></table>"

            st.markdown(table_html, unsafe_allow_html=True)


# ======================================================
# MODEL TAB
# ======================================================
with tab_model:

    st.markdown("<h1>MODEL DETAILS</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='glass'>
    <p>
    This project implements a custom Convolutional Neural Network (CNN) for image classification on the CIFAR-10 dataset, which contains images from 10 distinct classes.
    The architecture consists of three convolutional blocks that progressively learn hierarchical visual features, each supported by Batch Normalization to stabilize and speed up training and Dropout to mitigate overfitting.
    MaxPooling layers are used for spatial downsampling, reducing the resolution of feature maps while preserving the most informative activations.
    The extracted features are then passed through fully connected layers that perform the final classification.
    Training is conducted for 10 epochs using the Adam optimizer and CrossEntropy loss function, resulting in a classification accuracy of approximately 80% on CIFAR-10.
    </p>

    <br><br>

    <h3>Model Summary</h3>
    <ul style="text-align:left; display:inline-block; font-size:22px;">
        <li>Epochs: 10</li>
        <li>Optimizer: Adam</li>
        <li>Loss: CrossEntropy</li>
        <li>Batch Size: 64</li>
        <li>Accuracy: ~80%</li>
        <li>Dataset: CIFAR-10 (10 classes)</li>
    </ul>

    </div>
    """, unsafe_allow_html=True)


# ======================================================
# ABOUT TAB
# ======================================================
with tab_about:

    st.markdown("<h1>ABOUT</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='glass'>
    <p>
    This interactive AI application demonstrates modern computer vision powered by deep learning. 
    It features glassmorphism UI, neon accents, animated confidence bars, a golden gradient aesthetic, 
    tabbed navigation, and real-time inference through upload or camera.
    </p>

    <br>

    <p style="font-size:24px; font-weight:bold;">
    Created by Suraj S Kote as a subproject of something much more exciting!!
    </p>

    </div>
    """, unsafe_allow_html=True)
