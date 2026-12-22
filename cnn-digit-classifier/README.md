# Handwritten Digit Classifier

Turn a photo, scan, or drawing of a handwritten digit into a prediction from **0 to 9**. This project takes the CNN experiment in the repository's notebook and makes it a complete, reusable application: train the model, measure its accuracy, and classify images in a simple browser interface.

## What it does

- Trains a convolutional neural network on the classic 60,000-image MNIST training set.
- Evaluates the saved model against MNIST's separate 10,000-image test set.
- Accepts PNG, JPEG, BMP, and WebP images with either dark ink on a light background or light ink on a dark background.
- Automatically crops, scales, and centers a detected digit to match the model's 28 × 28 input.
- Shows the predicted digit, confidence, and two runner-up predictions.

> **Benchmark:** The included model achieved **99.43% accuracy** (test loss 0.0186) on MNIST's 10,000-image test set in a 10-epoch training run. This benchmark describes MNIST test images; it is not a guarantee for every real-world photo, handwriting style, or image containing multiple digits.

## Get started

Python 3.10 or newer is recommended.

```bash
cd cnn-digit-classifier
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The trained model is included, so you can start the app right away. To train and evaluate a fresh model, run the following; the first run downloads MNIST and prints the held-out test accuracy.

```bash
python train.py
```

Start the image-classification app:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, upload a single-digit image, and view the result. To train for a different maximum number of epochs or save to another path:

```bash
python train.py --epochs 12 --output models/custom.keras
```

The app loads `models/digit_classifier.keras` by default. A custom output path will not change which model the app loads.

## Tips for better predictions

- Use an image with one digit, good contrast, and little background clutter.
- Keep the digit large enough to see clearly; the app trims empty margins and resizes it.
- The model is trained on handwritten MNIST digits. Cursive writing, unusual symbols, and multiple digits may produce uncertain results.

## Project files

| File | Purpose |
| --- | --- |
| `train.py` | Builds, trains, evaluates, and saves the CNN. |
| `digit_classifier.py` | Image preprocessing and reusable prediction functions. |
| `app.py` | Streamlit image-upload interface. |
| `requirements.txt` | Python dependencies. |
| `models/digit_classifier.keras` | Pretrained model used by the app. |

The original experiment is available in [`../notebooks/deep-learning/handwritten-digit-cnn.ipynb`](../notebooks/deep-learning/handwritten-digit-cnn.ipynb).
