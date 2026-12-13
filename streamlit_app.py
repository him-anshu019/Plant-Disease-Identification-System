"""Plant Disease Identification - Streamlit app.

Run with:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()  # reads a local .env file if present (see .env.example)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("plant_disease_app")

# ---------------------------------------------------------------- SETTINGS
PROJECT_TITLE = "Plant Disease Identification"
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
# Background photos live in static/backgrounds/. Streamlit serves this folder at app/static/
# because .streamlit/config.toml has enableStaticServing = true.
BACKGROUND_URL = "app/static/backgrounds/"
MODEL_PATH = BASE_DIR / "models" / "plant_disease_recog_model_pwp.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
CALIBRATION_PATH = BASE_DIR / "models" / "calibration.json"
DISEASE_JSON_PATH = BASE_DIR / "plant_disease.json"
USERS_PATH = BASE_DIR / "users.json"
SAMPLE_LEAF_PATH = ASSETS_DIR / "sample_leaf.jpg"

ADMIN_DEFAULT_PASSWORD = os.environ.get("ADMIN_DEFAULT_PASSWORD", "changeme123")
DEFAULT_THRESHOLD_PERCENT = 60.0   # used when models/calibration.json is missing

# The background changes to the next photo every SECONDS_PER_BACKGROUND seconds (with a soft fade).
BACKGROUNDS = ["sunset_field.jpg", "wheat_tracks.jpg", "stormy_wheat.jpg",
               "yellow_flowers.jpg", "dry_corn.jpg", "grass_bw.jpg"]
SECONDS_PER_BACKGROUND = 8


# ---------------------------------------------------------------- USERS
def load_users() -> dict[str, str]:
    if not USERS_PATH.exists():
        return {}
    return json.loads(USERS_PATH.read_text())


def save_users(users: dict[str, str]) -> None:
    USERS_PATH.write_text(json.dumps(users, indent=4))


def ensure_admin_exists() -> None:
    """Create a default Admin account (hashed password) if it does not exist yet."""
    users = load_users()
    if "Admin" not in users:
        users["Admin"] = generate_password_hash(ADMIN_DEFAULT_PASSWORD)
        save_users(users)
        logger.info("Created default Admin account")


# ---------------------------------------------------------------- MODEL + DATA
def load_json(path: Path, default):
    if not path.exists():          # optional files (like calibration.json) may be missing
        return default
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return default


@st.cache_resource(show_spinner="Loading model...")
def load_resources():
    """Runs once per server start: seeds Admin, loads the model, class names and disease info."""
    ensure_admin_exists()

    model = None
    input_size = (160, 160)
    load_error = None
    try:
        if MODEL_PATH.exists():
            model = tf.keras.models.load_model(MODEL_PATH)
            input_size = (model.input_shape[1], model.input_shape[2])
            logger.info("Model loaded successfully (input size %s)", input_size)
        else:
            logger.warning("Model file not found at %s", MODEL_PATH)
    except Exception as exc:
        logger.exception("Error loading model")
        load_error = f"{type(exc).__name__}: {exc}"

    class_names = load_json(CLASS_NAMES_PATH, [])
    disease_info = {item["name"]: item for item in load_json(DISEASE_JSON_PATH, [])}
    calibration = load_json(CALIBRATION_PATH, {})   # temperature, confidence threshold, preprocessing flag

    # class_names.json has 39 names (index 0 to 38). The v1 model has only 38 outputs because it was
    # trained before the "Background_without_leaves" class existed. In that case we skip that one name,
    # otherwise every name after it would move by one place and the app would show wrong diseases.
    # A v2 model (train_model_v2.ipynb) has 39 outputs and uses all 39 names as they are.
    if (model is not None and model.output_shape[-1] == len(class_names) - 1
            and "Background_without_leaves" in class_names):
        class_names = [name for name in class_names if name != "Background_without_leaves"]
        logger.info("Model has %d outputs: using class names without Background_without_leaves",
                    len(class_names))

    # After that, the number of names must match the model exactly.
    if model is not None and model.output_shape[-1] != len(class_names):
        load_error = (f"The model predicts {model.output_shape[-1]} classes but class_names.json has "
                      f"{len(class_names)} names. Copy the model and class_names.json from the SAME training run.")
        logger.error(load_error)
        model = None
    return model, input_size, class_names, disease_info, load_error, calibration


def predict(image_bytes: bytes, model, input_size, class_names, calibration: dict | None = None,
            top_k: int = 3) -> list[tuple[str, float]]:
    """Return the top_k (class_name, confidence_percent) pairs for one image.

    Steps are identical to train_model_v2.ipynb: decode -> centre-crop to a square -> resize ->
    EfficientNet preprocess -> predict -> temperature scaling (calibration).
    """
    calibration = calibration or {}
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    if calibration.get("center_crop"):
        shape = tf.shape(image)
        h, w = shape[0], shape[1]
        side = tf.minimum(h, w)
        image = tf.image.crop_to_bounding_box(image, (h - side) // 2, (w - side) // 2, side, side)
    image = tf.image.resize(image, input_size)
    batch = tf.keras.applications.efficientnet.preprocess_input(image.numpy())
    batch = np.expand_dims(batch, axis=0)

    probs = model.predict(batch, verbose=0)[0]
    if len(class_names) != len(probs):
        raise ValueError(
            f"class_names.json has {len(class_names)} names but the model predicts {len(probs)} classes. "
            "Copy the model, class_names.json and calibration.json that were created together."
        )
    temperature = float(calibration.get("temperature", 1.0))
    if temperature != 1.0:
        logp = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
        logp -= logp.max()
        probs = np.exp(logp)
        probs /= probs.sum()
    top = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i]) * 100) for i in top]


def pretty_name(name: str) -> str:
    plant, sep, disease = name.partition("___")
    plant = plant.replace("_", " ").strip()
    if not sep:
        return plant
    return f"{plant} - {disease.replace('_', ' ').strip()}"


def fmt_percent(value: float) -> str:
    """Show 99.97 as '>99.9%' and 0.01 as '<0.1%' instead of misleading 100.0% / 0.0%."""
    if value >= 99.95:
        return ">99.9%"
    if value < 0.05:
        return "<0.1%"
    return f"{value:.1f}%"


def status_of(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("background"):
        return "background"
    return "healthy" if lowered.endswith("healthy") else "disease"


# ---------------------------------------------------------------- STYLING (plain CSS, no Bootstrap)
CSS = """
/* Background slideshow: every photo is a full-screen layer that fades in and out in turn */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; }
.bg-slideshow { position: fixed; inset: 0; z-index: -1; pointer-events: none; background: #0d1a10; }
.bg-slideshow .slide { position: absolute; inset: 0; background-size: cover; background-position: center;
                       opacity: 0; animation: bg-fade __TOTAL__s infinite; }
.bg-slideshow::after { content: ""; position: absolute; inset: 0;
                       background: linear-gradient(rgba(0,0,0,.40), rgba(0,0,0,.62)); }
@keyframes bg-fade { 0% { opacity: 0; } __IN__% { opacity: 1; } __HOLD__% { opacity: 1; } __OUT__% { opacity: 0; } 100% { opacity: 0; } }
@media (prefers-reduced-motion: reduce) {
    .bg-slideshow .slide { animation: none; }
    .bg-slideshow .slide:first-child { opacity: 1; }
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stAppDeployButton"] { display: none; }
.block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 3rem; }

.brand { display: flex; align-items: center; gap: .55rem; color: #fff; font-weight: 800;
         letter-spacing: .22em; font-size: 1.05rem; text-shadow: 0 2px 10px rgba(0,0,0,.5); }
.brand .leaf { font-size: 1.5rem; }
.hero-title { font-size: clamp(2rem, 5.2vw, 3.3rem); font-weight: 800; color: #fff; text-align: center;
              text-shadow: 0 4px 26px rgba(0,0,0,.65); margin: .9rem 0 .25rem; line-height: 1.1; }
.hero-sub { text-align: center; color: rgba(255,255,255,.88); margin-bottom: 1.6rem;
            text-shadow: 0 2px 12px rgba(0,0,0,.6); }
.welcome { color: rgba(255,255,255,.92); padding-top: .15rem; white-space: nowrap; }

.st-key-auth_card, .st-key-upload_card, .st-key-result_card {
    background: rgba(18, 30, 20, .50);
    backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.22);
    border-radius: 22px; padding: 1.5rem 1.8rem;
    box-shadow: 0 12px 42px rgba(0,0,0,.38);
}
.st-key-result_card { background: rgba(12, 22, 14, .66); margin-top: 1.4rem; }
.st-key-auth_card { max-width: 480px; margin: 0 auto; }
.st-key-result_card img { max-height: 400px; object-fit: contain; border-radius: 12px; }

.stButton > button, .stFormSubmitButton > button {
    border: none; border-radius: 12px; font-weight: 700; padding: .6rem 1.2rem; color: #fff;
    background: linear-gradient(135deg, #2e7d32, #43a047);
    transition: transform .12s ease, box-shadow .12s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 6px 18px rgba(67,160,71,.45); color: #fff;
}
.stButton > button:disabled { background: rgba(255,255,255,.18); color: rgba(255,255,255,.55); }
.st-key-logout_btn button { background: linear-gradient(135deg, #c62828, #e53935);
                            padding: .3rem .9rem; font-size: .85rem; }
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.07); border: 2px dashed rgba(255,255,255,.40); border-radius: 14px;
}

.badge { display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 700;
         font-size: .8rem; letter-spacing: .04em; margin-bottom: .4rem; }
.badge.healthy { background: rgba(76,175,80,.28); color: #b9f6ca; border: 1px solid rgba(129,199,132,.7); }
.badge.disease { background: rgba(244,67,54,.25); color: #ffcdd2; border: 1px solid rgba(239,154,154,.7); }
.badge.uncertain { background: rgba(255,193,7,.22); color: #ffe082; border: 1px solid rgba(255,213,79,.7); }
.badge.background { background: rgba(66,165,245,.25); color: #bbdefb; border: 1px solid rgba(144,202,249,.7); }
.result-name { font-size: 1.7rem; font-weight: 800; color: #fff; margin: .1rem 0 .6rem; line-height: 1.2; }
.info-box { background: rgba(255,255,255,.08); border-left: 4px solid #66bb6a; border-radius: 10px;
            padding: .7rem 1rem; margin: .55rem 0; color: #fff; }
.info-box b { color: #a5d6a7; }
.disclaimer { color: rgba(255,255,255,.65); font-size: .8rem; margin-top: .8rem; }
"""


def apply_style() -> None:
    """Add the CSS and the background slideshow to the page."""
    count = len(BACKGROUNDS)
    total = SECONDS_PER_BACKGROUND * count          # one full loop through all photos
    share = 100 / count                             # part of the loop where each photo is visible
    css = (CSS.replace("__TOTAL__", str(total))
              .replace("__IN__", f"{share * 0.25:.2f}")
              .replace("__HOLD__", f"{share:.2f}")
              .replace("__OUT__", f"{share * 1.25:.2f}"))
    slides = "".join(
        f'<div class="slide" style="background-image:url(\'{BACKGROUND_URL}{name}\');'
        f'animation-delay:{i * SECONDS_PER_BACKGROUND}s"></div>'
        for i, name in enumerate(BACKGROUNDS)
    )
    st.markdown(f'<style>{css}</style><div class="bg-slideshow">{slides}</div>', unsafe_allow_html=True)


def brand_header() -> None:
    st.markdown('<div class="brand"><span class="leaf">🌿</span> KHETI</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- PAGES
def auth_page() -> None:
    apply_style()
    brand_header()
    hero(PROJECT_TITLE, "Upload a leaf photo and get the disease, its cause and the cure.")

    with st.container(key="auth_card", border=False):
        login_tab, register_tab = st.tabs(["🔐 Login", "📝 Register"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter username")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Login", width="stretch")
            if submitted:
                username = username.strip()
                if not username or not password:
                    st.warning("Username and password are required")
                else:
                    stored_hash = load_users().get(username)
                    if stored_hash and check_password_hash(stored_hash, password):
                        st.session_state["user"] = username
                        st.rerun()
                    else:
                        st.error("Invalid credentials")

        with register_tab:
            with st.form("register_form"):
                new_username = st.text_input("Choose a username", placeholder="Username")
                new_password = st.text_input("Choose a password", type="password",
                                             placeholder="At least 4 characters")
                registered = st.form_submit_button("Create account", width="stretch")
            if registered:
                new_username = new_username.strip()
                if not new_username or not new_password:
                    st.warning("Username and password are required")
                elif len(new_password) < 4:
                    st.warning("Password must be at least 4 characters")
                else:
                    users = load_users()
                    if new_username in users:
                        st.warning("User already exists!")
                    else:
                        users[new_username] = generate_password_hash(new_password)
                        save_users(users)
                        st.success("Registration successful! Now open the Login tab and sign in.")


def render_result(result: dict, disease_info: dict, threshold: float = DEFAULT_THRESHOLD_PERCENT) -> None:
    top_name, top_conf = result["predictions"][0]
    uncertain = top_conf < threshold
    status = "uncertain" if uncertain else status_of(top_name)
    info = disease_info.get(top_name)
    badge_text = {"healthy": "✅ HEALTHY", "disease": "⚠️ DISEASE DETECTED",
                  "background": "ℹ️ NO LEAF FOUND", "uncertain": "❓ NOT SURE"}[status]
    headline = {"uncertain": "Not sure about this image",
                "background": "No leaf found in this image"}.get(status, pretty_name(top_name))

    with st.container(key="result_card", border=False):
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.image(result["bytes"], width="stretch")
        with right:
            st.markdown(f'<span class="badge {status}">{badge_text}</span>'
                        f'<div class="result-name">{headline}</div>', unsafe_allow_html=True)
            st.progress(min(top_conf / 100, 1.0), text=f"Confidence: {fmt_percent(top_conf)}")
            if uncertain:
                st.warning(f"The model is not confident about this image, so no disease is shown. "
                           f"It may not be a clear photo of a single leaf. Closest match: "
                           f"**{pretty_name(top_name)}** ({fmt_percent(top_conf)}). "
                           "Try a closer photo of one leaf in good light.")
            elif status == "background":
                st.info("This does not look like a plant leaf. Please upload a clear, close photo of a single leaf.")
            elif info:
                st.markdown(f'<div class="info-box"><b>🌱 Cause:</b> {info["cause"]}</div>'
                            f'<div class="info-box"><b>🌾 Cure:</b> {info["cure"]}</div>',
                            unsafe_allow_html=True)
            else:
                st.info("No cause/cure details found for this class in plant_disease.json.")

        with st.expander("Other possible matches", expanded=uncertain):
            for name, conf in result["predictions"]:
                st.write(f"**{pretty_name(name)}** - {fmt_percent(conf)}")

        st.markdown('<div class="disclaimer">This is an AI suggestion, not a professional diagnosis. '
                    'For serious crop loss, please consult an agriculture expert.</div>',
                    unsafe_allow_html=True)


def home_page() -> None:
    apply_style()
    model, input_size, class_names, disease_info, load_error, calibration = load_resources()
    threshold = float(calibration.get("confidence_threshold_percent", DEFAULT_THRESHOLD_PERCENT))

    top_left, top_right = st.columns([1, 1])
    with top_left:
        brand_header()
    with top_right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            st.markdown(f'<div class="welcome">Hi, <b>{st.session_state["user"]}</b></div>',
                        unsafe_allow_html=True)
            if st.button("Logout", key="logout_btn", width="content"):
                st.session_state.clear()
                st.rerun()

    hero(PROJECT_TITLE, "Upload or capture a leaf photo and let the model identify the disease.")

    if model is None and load_error and "class_names.json" in load_error:
        st.error(load_error)
    elif model is None and load_error:
        st.error("The model file was found but could not be loaded. This usually means Keras on this "
                 "computer is older than the one used for training. Open "
                 "training_outputs/metrics.json, find keras_version, run "
                 "`pip install keras==THAT_VERSION`, then restart the app.\n\n"
                 f"Details: {load_error[:300]}")
    elif model is None:
        st.error("Model not found. Put plant_disease_recog_model_pwp.keras and class_names.json "
                 "in the models/ folder, then restart the app.")

    with st.container(key="upload_card", border=False):
        st.markdown("#### Leaf image")
        mode = st.radio("Input method", ["📁 Upload photo", "📷 Take photo", "🍃 Use sample leaf"],
                        horizontal=True, label_visibility="collapsed")

        image_bytes = None
        if mode.startswith("📁"):
            file = st.file_uploader("Choose a JPG or PNG leaf photo", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
            if file is not None:
                image_bytes = file.getvalue()
        elif mode.startswith("📷"):
            shot = st.camera_input("Take a photo of one leaf", label_visibility="collapsed")
            if shot is not None:
                image_bytes = shot.getvalue()
        elif SAMPLE_LEAF_PATH.exists():
            image_bytes = SAMPLE_LEAF_PATH.read_bytes()
        else:
            st.info("No sample leaf yet. Put a leaf photo named sample_leaf.jpg in the assets/ folder.")

        digest = hashlib.sha1(image_bytes).hexdigest() if image_bytes else None
        saved = st.session_state.get("result")
        has_result = bool(saved and digest and saved["digest"] == digest)

        preview_slot = st.empty()
        if image_bytes and not has_result:
            preview_slot.image(image_bytes, caption="Preview", width=170)

        if st.button("🔍 Identify disease", key="analyze_btn", width="stretch",
                     disabled=image_bytes is None or model is None):
            try:
                with st.spinner("Analyzing leaf..."):
                    predictions = predict(image_bytes, model, input_size, class_names, calibration)
                st.session_state["result"] = {"digest": digest, "bytes": image_bytes,
                                              "predictions": predictions}
                has_result = True
                preview_slot.empty()
            except Exception as exc:
                logger.exception("Prediction failed")
                st.error(f"Could not analyze this image: {exc}")

    if has_result:
        render_result(st.session_state["result"], disease_info, threshold)


# ---------------------------------------------------------------- MAIN
def main() -> None:
    st.set_page_config(page_title=PROJECT_TITLE, page_icon="🌿", layout="centered",
                       initial_sidebar_state="collapsed")
    load_resources()  # also creates the default Admin account on first run
    if st.session_state.get("user"):
        home_page()
    else:
        auth_page()


if __name__ == "__main__":
    main()
