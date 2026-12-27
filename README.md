# LFW Facial Recognition — Final Project

## Project summary
An end-to-end face recognition system:
- A custom PyTorch CNN, trained from scratch on LFW, producing 128-dimensional normalised embeddings
- Own triplet loss with easy, semi-hard and hard mining
- OpenCV Haar cascade for face detection only
- FastAPI backend (image, video, webcam, enrolment)
- Web dashboard (HTML, JavaScript, jQuery, Bootstrap, Tailwind, custom CSS)

This is a learning prototype, not a production identity-verification system. Only enrol people who have agreed to take part.

## Folder structure
    backend/     FastAPI app, model definition, recognition logic
    frontend/    dashboard (index.html, script.js, style.css)
    models/      trained weights, config (threshold), identity split
    notebooks/   01 training; 02 optional older Colab runner
    src/         embedding network and triplet loss
    tests/       separate testing script and API checklist
    gallery/     enrolled embeddings (created locally, not pushed)

## Install (Python 3.11 or 3.12)
From the project folder, in Windows CMD:

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

## Run

    .venv\Scripts\python.exe -m uvicorn backend.main:app --port 5500

Open http://localhost:5500. One server provides both the dashboard and the API. `START_PROJECT.bat` does the same where Windows allows it.

## Train
Open `notebooks/01_lfw_training.ipynb` in Google Colab, select a T4 GPU and choose **Run all**. Copy `model_weights.pth`, `config.json` and `identity_split.json` from `artifacts/` into `models/`. Re-enrol everyone after changing the model.

## Test

    .venv\Scripts\python.exe tests\test_model.py

Plots are saved in `results/`. The first run downloads LFW. This script uses the app threshold (0.71), so its verification accuracy differs from the notebook figure below.

## Results (from the training notebook)
- Dataset: 5985 images, 423 identities (minimum 5 images per person)
- Identity split (train/validation/test): 296 / 63 / 64
- Embedding size 128, margin 0.3, 60 epochs, data augmentation
- Batches of up to 32 people x 4 images, semi-hard + hard triplets
- Mining comparison (best validation AUC, 8 epochs): easy 0.564, semi-hard 0.878, hard 0.860
- Best validation AUC: 0.934
- Final train / validation loss: 0.111 / 0.202
- Test verification accuracy: 89.1% (threshold 1.078)
- Test ROC AUC: 0.953
- App identification threshold: 0.71 (chosen on validation identities)
- Known identification accuracy: 45.9%
- Unknown rejection rate: 91.8%

## Limitations
- The small from-scratch model often labels enrolled people as "Unknown".
- It has not been validated for real-world identity decisions.

## Data and privacy
The LFW dataset is not included. Enrolled embeddings are stored in `gallery/gallery.json`, which is biometric data and is excluded from Git.