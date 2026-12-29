**Live Demo:** [Open Plant Disease Identification App](https://plant-disease-identification-system-nshu.streamlit.app)

# 🌿 Plant Disease Identification (Streamlit)

A Streamlit web app that identifies plant leaf diseases from a photo using a trained
Keras/TensorFlow (EfficientNetB0) image classification model. It returns the disease name,
a confidence score, the likely cause and the recommended cure.

The interface is built with plain custom CSS (glass cards over crop-field background photos). **No Bootstrap.**

---

## Features

- **Login and registration** — passwords are stored hashed (Werkzeug scrypt), never in plain text
- **Three ways to give a leaf image** — upload a JPG/PNG, take a photo with the camera, or try the built-in sample leaf
- **Top-3 predictions with confidence**, a **"No leaf found"** answer for photos that are not leaves (39th class), and a **"Not sure" guard**: when confidence is below the threshold saved in `models/calibration.json` (55% for the current model) the app shows no disease, cause or cure, only the closest matches
- **Disease knowledge base** — cause and cure for each class (`plant_disease.json`)
- **Background slideshow** — six crop-field photos fade into each other one after another
- **Reproducible training** — the training notebook trains and evaluates the model (data augmentation, accuracy, classification report, confusion matrix)
- **Graceful errors** — a missing model file shows a clear message instead of crashing
- **Privacy** — uploaded images are processed in memory and are not saved to disk

---

## Tech Stack

| Layer | Tech |
|---|---|
| App / UI | Streamlit + custom CSS |
| ML / Inference | TensorFlow / Keras (EfficientNetB0 transfer learning) |
| Auth | Werkzeug password hashing (scrypt) |
| Data | JSON (disease info, class labels, user store) |
| Training | Google Colab (or Jupyter on your computer), scikit-learn, Matplotlib |

---

## Project Structure

```
plant-disease-streamlit/
├── streamlit_app.py          # The whole app (login, upload, prediction, styling)
├── train_model_v2.ipynb      # Training notebook (Google Colab or your own computer)
├── plant_disease.json        # Disease name -> cause / cure lookup table
├── requirements.txt          # Pinned packages for the app (Python 3.13)
├── requirements-train.txt    # Only needed to train on your own computer (adds Jupyter, scikit-learn...)
├── .env.example              # Template for settings (copy to .env)
├── .gitignore
├── .streamlit/
│   └── config.toml           # Dark theme, 8 MB upload limit, static files, hides Deploy button
├── static/
│   └── backgrounds/          # 6 background photos for the slideshow
├── assets/
│   └── sample_leaf.jpg       # Sample image for quick demos (add your own)
├── models/
│   ├── plant_disease_recog_model_pwp.keras   # Trained model (39 classes)
│   ├── class_names.json                      # 39 class labels, index 0 to 38, in the model's output order
│   └── calibration.json                      # Temperature and confidence threshold (55%)
└── training_outputs/         # Created by the notebook: curves, confusion matrix, report, metrics.json
```

---

## Model Training

The model is trained in `train_model_v2.ipynb` on Google Colab (free T4 GPU, about 1 hour).

| Step | Details |
|---|---|
| Dataset | PlantVillage original colour photos: 38 leaf classes (14 crops) + `Background_without_leaves` = 39 classes |
| Real photos only | The "with augmentation" version of the dataset contains 6,038 flipped/rotated/zoomed copies; the notebook uses the original photos only, so a copy of a test photo can never sit in the training set |
| Not-a-leaf class | 1,143 background photos from the dataset + 500 generated plain backgrounds (1,643 in total) |
| Split | 70% train / 15% validation / 15% test (stratified, fixed random seed) |
| Preprocessing | Resize to 160x160; EfficientNet normalization is built into the model |
| Data augmentation | Random flip, rotation, zoom and contrast (training only) |
| Model | EfficientNetB0 (ImageNet weights) + global average pooling + dropout + softmax layer (39 outputs) |
| Training | Phase 1 (5 epochs): train the new top layers. Phase 2 (5 epochs): fine-tune the last 30 layers with a low learning rate |
| Calibration | A temperature and a confidence threshold are fitted on the validation set and saved in `models/calibration.json` |
| Evaluation | Accuracy, classification report and confusion matrix on the held-out test set |

Results are saved to `training_outputs/` (training curves, confusion matrix, classification report, `metrics.json`).
The app uses the same image steps as the notebook (decode, `tf.image.resize`, `preprocess_input`).

**How to train it yourself on Google Colab**

1. Open `train_model_v2.ipynb` in Colab (colab.research.google.com → File → Upload notebook).
2. *Runtime → Change runtime type → T4 GPU*, then *Run → Run all*.
3. The notebook downloads the dataset itself (the original PlantVillage photos from Mendeley Data), so nothing has to be uploaded.
   If the download fails, zip your dataset folder, name it `plant_dataset.zip`, drag it into the Colab *Files* panel and run again.
4. At the end a `plant_results.zip` is downloaded. Unzip it and copy the `models/` and `training_outputs/` folders
   into the project, replacing the old files.
5. Colab's TensorFlow/Keras versions are printed in `training_outputs/metrics.json`. They must match `requirements.txt`
   (a model saved with a newer Keras cannot be opened by an older one).

You can also train on your own computer (CPU only on Windows, so several hours):
`pip install -r requirements-train.txt`, then `jupyter notebook`, open `train_model_v2.ipynb` and set `DATA_DIR` in the SETTINGS cell.

---

## Results

Trained on Google Colab (T4 GPU) with TensorFlow 2.21.0 / Keras 3.15.1. Numbers below come from `training_outputs/metrics.json` and `classification_report.txt`.

| Metric | Value |
|---|---|
| **Test accuracy** | **95.31%** on 8,393 held-out images |
| Test loss | 0.143 |
| Macro-average F1 | 0.944 |
| Classes | 39 (38 leaf classes + "not a leaf") |
| Images (train / validation / test) | 39,163 / 8,392 / 8,393 |
| "Not a leaf" test images | 247: precision 0.992, recall 0.988 (98.8% rejected) |
| Real leaves wrongly rejected as "not a leaf" | 0.02% |
| Confidence threshold ("Not sure") | 55% |
| Input size | 160 x 160 |
| Epochs | 10 (5 training the top layers + 5 fine-tuning) |

Calibration: the fitted temperature is 0.94 and the calibration error stayed about the same (0.0034 before, 0.0035 after),
so the model was already well calibrated and the temperature changes very little.

![Training curves](training_outputs/training_curves.png)

![Confusion matrix](training_outputs/confusion_matrix.png)

**Where the model is weakest:** Tomato Early blight (recall 0.63, often confused with other tomato diseases),
Tomato Target Spot (precision 0.69), Tomato mosaic virus (recall 0.70), Corn Cercospora leaf spot (F1 0.84),
Tomato Septoria leaf spot (recall 0.83) and Tomato Leaf Mold (recall 0.83). Most of the errors are between similar tomato diseases.

**Limitations**

- PlantVillage photos are taken in a lab on plain backgrounds, so photos taken in a field will usually score lower than 95%.
- The images are split at random, and the dataset can contain several photos of the same leaf, so the real accuracy on
  completely new leaves is likely a little lower than the test score.
- The "not a leaf" class was trained with the dataset's 1,143 background photos (mostly outdoor scenes) and plain colours.
  The 98.8% rejection rate is measured on the same kind of photos, so rooms, faces or food may be rejected less reliably.
  Setting `USE_EXTRA_DOWNLOADS = True` in the notebook adds about 2,400 everyday photos for training.
- A neural network can still be confidently wrong, and the model only knows 38 leaf classes. The app's answer is a suggestion, not a diagnosis.

---

## Setup

1. **Create an environment and install the packages**
   ```bash
   conda create -n plantapp python=3.13
   conda activate plantapp
   pip install -r requirements.txt
   ```
   The versions in `requirements.txt` are tested for Python 3.13 (numpy 1.26 does not work on 3.13, so numpy 2.1.3 is used).

2. **Create your settings file**
   ```bash
   copy .env.example .env        # Windows
   # cp .env.example .env        # macOS/Linux
   ```
   Open `.env` and set your own `ADMIN_DEFAULT_PASSWORD`.

3. **Check the model files** — `models/` must contain `plant_disease_recog_model_pwp.keras`, `class_names.json`
   and `calibration.json` from the same training run (the app checks that the number of classes matches).
   The model was saved with TensorFlow 2.21.0 / Keras 3.15.1, so `requirements.txt` installs exactly these.

4. **Run the app**
   ```bash
   streamlit run streamlit_app.py
   ```
   It opens at `http://localhost:8501`.

5. **First login** — an `Admin` account is created automatically on the first run using
   `ADMIN_DEFAULT_PASSWORD` from `.env` (default `changeme123`). Or create your own account in the Register tab.
   Changing `.env` later does not change an existing Admin password: delete `users.json` and restart to reset it.

> If you add or replace the model files while the app is running, stop it (Ctrl + C) and start it again.

---

## Security Notes

- **Passwords are hashed** with Werkzeug `generate_password_hash` / `check_password_hash` (scrypt)
- **No hardcoded credentials** — the Admin password comes from `.env`
- **Settings stay out of the code** — `.env` and `users.json` are git-ignored
- **Upload limit** — 8 MB (`.streamlit/config.toml`), JPG/PNG only (the uploader)
- **No images stored** — uploads are analysed in memory

---

## Possible Next Steps

- Train with more everyday non-leaf photos (`USE_EXTRA_DOWNLOADS = True`) and with real field photos of leaves, so the model works better outside the lab
- Keep users logged in after a page refresh (Streamlit sessions reset on refresh) with a cookie-based session
- Add rate-limiting on login attempts
- Move `users.json` to SQLite/PostgreSQL
- Add automated tests for the prediction function

