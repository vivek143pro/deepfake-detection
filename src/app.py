import os, io, tempfile
from collections import deque
import numpy as np
import cv2, torch, timm
import streamlit as st
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from PIL import Image, ImageOps
from torchvision import transforms
from facenet_pytorch import MTCNN
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from nyuad_detector import load_nyuad, nyuad_predict

B4_PATH = "models/best_effb4_299_mixed.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MARGIN, CROP, IMG = 0.3, 299, 299
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
MANIP_LOW, MANIP_HIGH = 0.30, 0.60                  # verdict bands on the manipulation score, fixed, not calibrated
AI_HIGH, AI_LOW, UNSTABLE_GAP = 0.70, 0.30, 0.30    # fixed in advance, not tuned on the test set
SMOOTH_CHECKS = 5                                   # live webcam: average the last N checks (1 = no smoothing)
CLEAN_LABEL = "NOTHING DETECTED"

tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
:root {--glass: rgba(255,255,255,.055); --edge: rgba(255,255,255,.13);
       --muted: #9fb0c7; --accent: #38bdf8;}
.stApp {
  background:
    radial-gradient(900px 520px at 8% -8%, rgba(56,189,248,.20), transparent 62%),
    radial-gradient(820px 520px at 96% 4%, rgba(20,184,166,.16), transparent 62%),
    radial-gradient(900px 620px at 55% 112%, rgba(59,130,246,.14), transparent 62%),
    #0a0f1a;
  background-attachment: fixed;
}
.block-container {padding-top: 1.6rem; max-width: 1180px;}

/* glass surfaces */
.hero, .card, .verdict, .glassnote, [data-testid="stImage"], [data-testid="stVideo"],
[data-testid="stExpander"] details, [data-testid="stFileUploaderDropzone"] {
  backdrop-filter: blur(18px) saturate(140%);
  -webkit-backdrop-filter: blur(18px) saturate(140%);
  box-shadow: 0 10px 34px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.07);
}
[data-testid="stSidebar"] {
  background: rgba(255,255,255,.035) !important;
  backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
  border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] > div:first-child {background: transparent;}

.hero {padding: 1.5rem 1.7rem; border-radius: 20px; margin-bottom: 1.3rem;
  background: linear-gradient(135deg, rgba(56,189,248,.16), rgba(20,184,166,.08) 60%, rgba(255,255,255,.04));
  border: 1px solid var(--edge);}
.hero h1 {margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -.02em; color: #f2f7ff; padding: 0;}
.hero p {margin: .4rem 0 0; color: #b8c7dc; max-width: 720px; line-height: 1.55;}

.card {background: var(--glass); border: 1px solid var(--edge); border-radius: 18px;
  padding: 1rem 1.25rem; margin-bottom: 1rem;}
.card h4 {margin: 0 0 .5rem 0; font-size: 1rem; color: #eaf2ff;}
.sub {color: var(--muted); font-size: .88rem; line-height: 1.5;}

.verdict {border-radius: 18px; padding: 1.3rem 1.5rem; margin-bottom: 1rem; border: 1px solid;}
.verdict .t {font-size: 1.9rem; font-weight: 750; letter-spacing: -.02em; margin: 0;}
.verdict .s {margin: .45rem 0 0; color: #dbe6f5; line-height: 1.55; font-size: .98rem;}
.v-bad  {background: rgba(239,68,68,.14);  border-color: rgba(239,68,68,.55);}  .v-bad .t  {color: #ff9a9a;}
.v-ai   {background: rgba(56,189,248,.14); border-color: rgba(56,189,248,.55);} .v-ai .t   {color: #7dd3fc;}
.v-ok   {background: rgba(34,197,94,.12);  border-color: rgba(34,197,94,.50);}  .v-ok .t   {color: #86efac;}
.v-warn {background: rgba(245,158,11,.13); border-color: rgba(245,158,11,.50);} .v-warn .t {color: #fcd34d;}

.glassnote {border: 1px solid var(--edge); background: rgba(255,255,255,.05); border-radius: 12px;
  padding: .55rem .85rem; margin: .1rem 0 .8rem; color: #cfdcf0; font-size: .9rem;}

.step {display: flex; gap: .85rem; align-items: flex-start; padding: .75rem 0;
  border-bottom: 1px solid rgba(255,255,255,.08);}
.step:last-child {border-bottom: none;}
.dot {width: .6rem; height: .6rem; border-radius: 50%; margin-top: .5rem; flex: none;
  background: #38bdf8; box-shadow: 0 0 0 4px rgba(56,189,248,.16);}
.dot.off {background: #64748b; box-shadow: 0 0 0 4px rgba(100,116,139,.16);}
.tt {font-weight: 650; color: #eaf2ff;}
.pill {display: inline-block; padding: .05rem .55rem; border-radius: 999px; font-size: .7rem;
  font-weight: 700; margin-left: .55rem; vertical-align: middle; letter-spacing: .03em;}
.pill-ran  {background: rgba(56,189,248,.16); color: #bae6fd; border: 1px solid rgba(56,189,248,.35);}
.pill-skip {background: rgba(148,163,184,.12); color: #cbd5e1; border: 1px solid rgba(148,163,184,.25);}
.bar {height: 7px; background: rgba(255,255,255,.09); border-radius: 99px; margin-top: .55rem; overflow: hidden;}

[data-testid="stImage"], [data-testid="stVideo"] {background: var(--glass); border: 1px solid var(--edge);
  border-radius: 18px; padding: .55rem;}
[data-testid="stImage"] img, [data-testid="stVideo"] video {border-radius: 12px;}
[data-testid="stExpander"] details {background: var(--glass); border: 1px solid var(--edge) !important;
  border-radius: 14px;}
[data-testid="stFileUploaderDropzone"] {background: var(--glass); border: 1px dashed rgba(255,255,255,.28);
  border-radius: 16px;}
</style>
"""

@st.cache_resource
def load_b4():
    m = timm.create_model("efficientnet_b4", pretrained=False, num_classes=1)
    m.load_state_dict(torch.load(B4_PATH, map_location=DEVICE, weights_only=True))
    return m.to(DEVICE).eval()

@st.cache_resource
def load_mtcnn():
    return MTCNN(keep_all=True, device=DEVICE, post_process=False)

@st.cache_resource
def load_cam(_model):
    return GradCAM(model=_model, target_layers=[_model.bn2])

@st.cache_resource
def load_ai_cached():
    return load_nyuad(DEVICE)

class RealEvidence:
    def __call__(self, out):
        return out[0]

class FakeEvidence:
    def __call__(self, out):
        return -out[0]

def manipulation_verdict(score):
    if score < MANIP_LOW:
        return "LIKELY REAL"
    if score < MANIP_HIGH:
        return "INCONCLUSIVE"
    return "LIKELY MANIPULATED"

def crop_face(rgb, mtcnn):
    boxes, _ = mtcnn.detect(rgb)
    if boxes is None:
        return None
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    w, h = x2 - x1, y2 - y1
    x1, x2 = int(max(0, x1 - MARGIN * w)), int(min(rgb.shape[1], x2 + MARGIN * w))
    y1, y2 = int(max(0, y1 - MARGIN * h)), int(min(rgb.shape[0], y2 + MARGIN * h))
    return cv2.resize(rgb[y1:y2, x1:x2], (CROP, CROP))

def predict_faces(faces):
    model = load_b4()
    x = torch.stack([tf(Image.fromarray(f)) for f in faces]).to(DEVICE)
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 8):
            probs += torch.sigmoid(model(x[i:i + 8]).squeeze(1)).cpu().tolist()
    return np.array(probs)

def gradcam_image(face, verdict_fake):
    cam = load_cam(load_b4())
    x = tf(Image.fromarray(face)).unsqueeze(0).to(DEVICE)
    target = FakeEvidence() if verdict_fake else RealEvidence()
    heat = cam(input_tensor=x, targets=[target])[0]
    rgb = np.asarray(Image.fromarray(face).resize((IMG, IMG))).astype(np.float32) / 255
    return show_cam_on_image(rgb, heat, use_rgb=True)

class WebcamDeepfakeProcessor(VideoProcessorBase):
    def __init__(self):
        self.mtcnn = load_mtcnn()
        self.frame_count = 0
        self.recent = deque(maxlen=SMOOTH_CHECKS)
        self.last_verdict = "Waiting for face..."
        self.last_score = None
        self.last_box = None
        self.last_heatmap = None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        if self.frame_count % 8 == 0:
            try:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                boxes, _ = self.mtcnn.detect(rgb)
                if boxes is None or len(boxes) == 0:
                    self.recent.clear()
                    self.last_verdict = "NO FACE DETECTED"
                    self.last_score = None
                    self.last_box = None
                    self.last_heatmap = None
                else:
                    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    w, h = x2 - x1, y2 - y1
                    x1 = int(max(0, x1 - MARGIN * w))
                    x2 = int(min(rgb.shape[1], x2 + MARGIN * w))
                    y1 = int(max(0, y1 - MARGIN * h))
                    y2 = int(min(rgb.shape[0], y2 + MARGIN * h))
                    if x2 <= x1 or y2 <= y1:
                        raise ValueError("Detected face crop is empty")
                    face = cv2.resize(rgb[y1:y2, x1:x2], (CROP, CROP))
                    p_fake = 1.0 - float(predict_faces([face])[0])
                    self.recent.append(p_fake)
                    self.last_score = float(np.mean(self.recent))
                    self.last_verdict = manipulation_verdict(self.last_score)
                    self.last_box = (x1, y1, x2, y2)
                    self.last_heatmap = gradcam_image(face, p_fake >= 0.5)
            except Exception:
                self.recent.clear()
                self.last_verdict = "ANALYSIS ERROR"
                self.last_score = None
                self.last_box = None
                self.last_heatmap = None

        if self.last_box is not None and self.last_heatmap is not None:
            x1, y1, x2, y2 = self.last_box
            heat_bgr = cv2.cvtColor(self.last_heatmap, cv2.COLOR_RGB2BGR)
            heat_bgr = cv2.resize(heat_bgr, (x2 - x1, y2 - y1))
            face_region = image[y1:y2, x1:x2]
            image[y1:y2, x1:x2] = cv2.addWeighted(face_region, 0.45, heat_bgr, 0.55, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)

        if self.last_verdict == "LIKELY MANIPULATED":
            color = (0, 0, 255)
        elif self.last_verdict == "LIKELY REAL":
            color = (0, 200, 0)
        else:
            color = (0, 165, 255)
        label = self.last_verdict
        if self.last_score is not None:
            label += f" | Score: {self.last_score * 100:.1f}% (avg of last {len(self.recent)})"
        cv2.rectangle(image, (10, 10), (image.shape[1] - 10, 62), (10, 15, 26), -1)
        cv2.putText(image, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

def show_gradcam(faces, probs, is_fake):
    st.caption("Face regions supporting the model's prediction (red = strongest). "
               "These maps show model evidence, not proof of manipulation.")
    order = np.argsort(probs) if is_fake else np.argsort(-probs)
    pick = order[:min(4, len(faces))]
    for col, i in zip(st.columns(len(pick)), pick):
        col.image(faces[i], caption=f"P(real) = {probs[i]:.2f}", use_container_width=True)
        col.image(gradcam_image(faces[i], is_fake), use_container_width=True)

def sample_frames(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), n, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def _jpeg(img, q=50):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def analyze_video(up, ext, n_frames, mtcnn, aggregation):
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(up.getvalue())
        path = tmp.name
    frames = sample_frames(path, n_frames)
    os.remove(path)
    faces = [c for c in (crop_face(f, mtcnn) for f in frames) if c is not None]
    r = {"kind": "video", "n_sampled": len(frames), "faces": faces, "probs": None,
         "p_manip": None, "p_ai": None, "p_ai_resaved": None, "unstable": False,
         "aggregation_scores": None}
    if faces:
        r["probs"] = predict_faces(faces)
        frame_scores = 1.0 - r["probs"]
        r["aggregation_scores"] = {
            "Mean": float(np.mean(frame_scores)),
            "Median": float(np.median(frame_scores)),
            "Percentage": float(np.mean(frame_scores >= 0.5)),
        }
        r["p_manip"] = r["aggregation_scores"][aggregation]
    return r

def analyze_image(img, mtcnn):
    r = {"kind": "image", "n_sampled": 1, "faces": [], "probs": None,
         "p_manip": None, "p_ai": None, "p_ai_resaved": None, "unstable": False}
    face = crop_face(np.array(img), mtcnn)
    if face is not None:
        r["faces"] = [face]
        r["probs"] = predict_faces([face])
        r["p_manip"] = 1 - float(r["probs"].mean())
    # The AI-image check runs unless the face model already judged the face likely manipulated.
    if not (r["p_manip"] is not None and r["p_manip"] >= MANIP_HIGH):
        ai = load_ai_cached()
        r["p_ai"] = nyuad_predict(ai, img, DEVICE)
        r["p_ai_resaved"] = nyuad_predict(ai, _jpeg(img, 50), DEVICE)
        r["unstable"] = abs(r["p_ai"] - r["p_ai_resaved"]) > UNSTABLE_GAP
    return r

def decide(r):
    pm = r["p_manip"]
    verdict = manipulation_verdict(pm) if pm is not None else None
    if verdict == "LIKELY MANIPULATED":
        return "v-bad", verdict, f"Manipulation score: {pm * 100:.1f}%."
    if r["kind"] == "video":
        if pm is None:
            return "v-warn", "INCONCLUSIVE", "No face was found in the sampled frames."
        if verdict == "INCONCLUSIVE":
            return "v-warn", verdict, f"The manipulation score is {pm * 100:.1f}%, so the result is uncertain."
        return "v-ok", verdict, (f"Manipulation score: {pm * 100:.1f}%. "
                                 "The AI-image check does not apply to videos.")
    p_ai, unstable = r["p_ai"], r["unstable"]
    if p_ai > AI_HIGH and not unstable:
        return "v-ai", "AI-GENERATED IMAGE", (f"AI-likeness score {p_ai * 100:.1f}%. "
                                              "Experimental detector: treat this as a hint, not proof. "
                                              "In our small test it also flagged about 1 in 6 real photos.")
    if verdict == "INCONCLUSIVE":
        return "v-warn", verdict, f"The manipulation score is {pm * 100:.1f}%, so the result is uncertain."
    if pm is None and (unstable or p_ai >= AI_LOW):
        return "v-warn", "INCONCLUSIVE", "No face to check, and the AI-image check was not clear."
    extra = " The AI-image check was unstable on this image, so it was not used." if unstable else ""
    if pm is not None:
        return "v-ok", "LIKELY REAL", (f"Face manipulation score: {pm * 100:.1f}%, below the 30% threshold." + extra +
                                       " This is a model assessment, not proof of authenticity.")
    return "v-ok", CLEAN_LABEL, ("No strong signs of AI generation were detected." + extra +
                                 " This does not prove the image is authentic: in our small test the "
                                 "AI-image check missed about half of the AI images.")

def bar_html(pct):
    color = "#22c55e" if pct < 30 else "#f59e0b" if pct < 70 else "#ef4444"
    return (f'<div class="bar"><div style="width:{pct:.0f}%;height:100%;'
            f'background:{color};border-radius:99px"></div></div>')

def step_html(title, sub, state, pct=None):
    ran = state == "ran"
    pill = ('<span class="pill pill-ran">RAN</span>' if ran
            else '<span class="pill pill-skip">SKIPPED</span>')
    bar = bar_html(pct) if pct is not None else ""
    return (f'<div class="step"><div class="dot{"" if ran else " off"}"></div><div style="flex:1">'
            f'<div class="tt">{title}{pill}</div><div class="sub">{sub}</div>{bar}</div></div>')

def pipeline_html(r, aggregation=None):
    rows = []
    if r["kind"] == "video":
        rows.append(step_html("Face detection",
                              f"Faces found in {len(r['faces'])} of {r['n_sampled']} sampled frames", "ran"))
    else:
        rows.append(step_html("Face detection", "Face found" if r["faces"] else "No face found", "ran"))
    if r["p_manip"] is None:
        rows.append(step_html("Face-manipulation model", "Skipped: no face to analyse", "skip"))
    else:
        how = f" · {aggregation} aggregation" if r["kind"] == "video" and aggregation else ""
        rows.append(step_html("Face-manipulation model",
                              f"Manipulation score {r['p_manip'] * 100:.0f}% · EfficientNet-B4, trained by us{how}",
                              "ran", r["p_manip"] * 100))
    if r["kind"] == "video":
        rows.append(step_html("AI-generated image model", "Skipped: does not apply to videos", "skip"))
    elif r["p_ai"] is None:
        rows.append(step_html("AI-generated image model",
                              "Skipped: the face model judged the face likely manipulated", "skip"))
    else:
        sub = (f"AI-likeness {r['p_ai'] * 100:.0f}% (after a JPEG re-save: {r['p_ai_resaved'] * 100:.0f}%)"
               f" · NYUAD ViT detector, third-party, experimental")
        if r["unstable"]:
            sub += " · <b>unstable</b>"
        rows.append(step_html("AI-generated image model", sub, "ran", r["p_ai"] * 100))
    return '<div class="card"><h4>Checks performed</h4>' + "".join(rows) + "</div>"

def about_detectors():
    with st.expander("About the detectors and their limits"):
        st.markdown(
            "**Face manipulation (ours).** EfficientNet-B4, trained on FaceForensics++ (c23) and the Kaggle "
            "140k real/fake faces set. Video-level AUC is about 0.99 on FF++ test videos but about 0.81 on an "
            "unseen dataset (Celeb-DF). Re-saving test images as JPEG at quality 50 lowered it to about 0.95 and "
            "0.73, so media that has been re-compressed by messaging or social apps is likely to give less "
            "reliable results. The model looks for edited real faces. It was trained on StyleGAN faces, so "
            "an older GAN face can be labelled LIKELY MANIPULATED, while modern diffusion images usually pass. "
            "The verdict bands (below 30% likely real, 30 to 60% inconclusive, 60% and above likely "
            "manipulated) are fixed cut-offs and are not calibrated probabilities. In live webcam mode each "
            "check uses a single frame, which is less reliable than a whole video, so the score is averaged "
            "over the last few checks.\n\n"
            "**AI-generated image (third-party).** NYUAD-ComNets ViT detector (Apache-2.0), not trained by "
            "us. Its classes are DALL-E, Stable Diffusion and real, so it was built around those generators. "
            "On our own small test set (30 phone photos, 30 Canva-generated images) its AUC was 0.76 "
            "(95% interval 0.64 to 0.88). At the 0.70 cut-off used here it flagged about half of the AI "
            "images and about 1 in 6 real photos. Canva's underlying generator is unknown to us, and 60 "
            "images is a small sample, so this is a rough check, not a benchmark. We also tried "
            "Imager-1-Pro, which showed no signal on the same set (AUC 0.54).")

st.set_page_config(page_title="Fake Media Detector", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Fake Media Detector</h1>'
            '<p>Upload an image or a video, or use the live webcam. Two independent checks look for face '
            'manipulation and for AI generation, and you get one verdict with the scores behind it.</p></div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    n_frames = st.slider("Frames sampled from a video", 10, 40, 20)
    aggregation = st.selectbox(
        "Video aggregation method",
        ["Mean", "Median", "Percentage"],
        help="Percentage = proportion of sampled face frames with a frame score of at least 50%."
    )
    st.markdown("---")
    st.markdown("**Models**  \n- Face manipulation: EfficientNet-B4, trained by us  \n"
                "- AI-generated image: NYUAD ViT detector, third-party, experimental")
    st.caption("Research demo, not a tool for real decisions. Scores are model outputs, not calibrated probabilities.")

mode = st.radio("Detection mode", ["Image / Video Upload", "Live Webcam"], horizontal=True, key="detection_mode")

if mode == "Live Webcam":
    st.subheader("Live Webcam Deepfake Detection")
    st.write("The webcam is analysed periodically using the same MTCNN face detector and EfficientNet-B4 "
             "model used for uploaded media. A live Grad-CAM heatmap is overlaid on the detected face.")
    st.info("Allow camera access when your browser asks. The score is an experimental model output "
            "averaged over the last few single-frame checks, not proof that a person or video is authentic.")
    webrtc_streamer(
        key="deepfake-live-webcam",
        video_processor_factory=WebcamDeepfakeProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    st.caption("Analysis and the Grad-CAM overlay refresh every 8 incoming frames to reduce processing load. "
               "The displayed score is the model's estimated manipulation score, not a calibrated probability.")
    about_detectors()
    st.stop()

up = st.file_uploader("Drop an image or a video here",
                      type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov", "mkv"],
                      label_visibility="collapsed")

if up is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>Face manipulation</h4><div class="sub">Finds the face and checks '
                'whether it was swapped or edited. Works on videos and images.</div></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>AI-generated image</h4><div class="sub">Looks at the whole image '
                'for signs that a generator made it. Images only, and experimental.</div></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>One verdict</h4><div class="sub">LIKELY MANIPULATED, INCONCLUSIVE, '
                'LIKELY REAL, AI-GENERATED IMAGE, or ' + CLEAN_LABEL +
                '. The page shows which checks ran and their scores.</div></div>', unsafe_allow_html=True)
    about_detectors()
    st.stop()

mtcnn = load_mtcnn()
ext = os.path.splitext(up.name)[1].lower()
is_video = ext in VIDEO_EXT
if is_video:
    with st.spinner("Sampling frames and analysing..."):
        r = analyze_video(up, ext, n_frames, mtcnn, aggregation)
else:
    img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
    with st.spinner("Analysing..."):
        r = analyze_image(img, mtcnn)

cls, title, line = decide(r)
left, right = st.columns([1, 1.6], gap="large")
with left:
    if is_video:
        st.video(up.getvalue())
    else:
        st.image(img, caption=f"{img.width} x {img.height}", use_container_width=True)
with right:
    st.markdown(f'<div class="verdict {cls}"><p class="t">{title}</p><p class="s">{line}</p></div>',
                unsafe_allow_html=True)
    if not is_video and min(img.size) < 512:
        st.markdown('<div class="glassnote">The image is small, so scores are less reliable.</div>',
                    unsafe_allow_html=True)
    if is_video and r["faces"] and len(r["faces"]) < max(3, r["n_sampled"] // 2):
        st.markdown('<div class="glassnote">Faces were found in only some frames, so the result is '
                    'less reliable.</div>', unsafe_allow_html=True)
    st.markdown(pipeline_html(r, aggregation), unsafe_allow_html=True)

if r["probs"] is not None:
    if is_video:
        st.subheader("Video aggregation comparison")
        scores = r["aggregation_scores"]
        st.table({
            "Aggregation method": list(scores.keys()),
            "Manipulation score": [f"{v * 100:.1f}%" for v in scores.values()],
            "Verdict": [manipulation_verdict(v) for v in scores.values()],
        })
        st.caption(f"Selected method: {aggregation}. Percentage aggregation is the proportion of sampled face "
                   "frames with an individual manipulation score of at least 50%. Mean and median aggregate "
                   "the frame-level manipulation scores directly.")
        st.subheader("Manipulation score per sampled frame")
        st.line_chart(1 - r["probs"], color="#38bdf8")

    predicted_fake = float(r["p_manip"]) >= 0.5
    if cls == "v-bad":
        st.subheader("Grad-CAM: where the model looked")
        show_gradcam(r["faces"], r["probs"], True)
    else:
        with st.expander("Show where the face model looked (Grad-CAM)"):
            show_gradcam(r["faces"], r["probs"], predicted_fake)
about_detectors()