# Pixel Algebra — Automated Pixel Art Generator & Regression Model

An end-to-end data processing and machine learning application that converts images into pixel art using custom NumPy-based K-Means color quantization and predicts optimal scaling parameters via a **Random Forest Regression** model.

## Project Workflow & Key Features
- **Automated Dataset Collection (`import_pic.py`):** Fetches categorized images (`people`, `food`, `plants`, `environment`, `buildings`) via the Pixabay REST API, followed by manual cleaning and re-labeling (requires setting your own Pixabay `API_KEY` before running).
- **K-Means Quantization & Feature Extraction (`pixel_art.py`):** Iteratively downscales 150 cleaned images across multiple resolutions, applies NumPy-based K-Means clustering for color reduction, and computes Mean Squared Error (MSE) to build a **6,887-row dataset** (`model/pixel_summary.csv`, 30 images per category).
- **Elbow-Point MSE Recommendation (`mse_recomment.py`):** Uses geometric vector projection to detect the optimal Elbow Point on the Scale–MSE curve for each image and exports category averages to `recommended_mse.json`.
- **Regression Modeling & Visualization (`new_model_create.py`):** Trains a `RandomForestRegressor` (`n_estimators=100`, 80/20 split, R² ≈ `0.76`) to predict the downscaling factor from target MSE, original pixel count, and category, saving correlation heatmaps and actual-vs-predicted plots to `model_visualizations/`.
- **Interactive Desktop GUI (`model_with_ui.py`):** Built with `Tkinter`, `Pillow`, and `OpenCV` for loading images or capturing from a webcam, picking categories, adjusting the target MSE slider, zooming the result, and exporting pixel art.
- **CLI Inference Script (`model/model.py`):** Standalone script demonstrating model loading and pixel-art generation from a target MSE (requires a trained `scale_predictor_model.pkl`).

## Repository Structure
- `import_pic.py` — Pixabay API dataset fetcher (`API_KEY` left blank for security)
- `pixel_art.py` — Batch pixel-art generator and CSV logger (NumPy K-Means + MSE)
- `mse_recomment.py` — Elbow-point calculator for recommended MSE per category
- `new_model_create.py` — Random Forest training, evaluation, and heatmap/regression plot generator
- `model_with_ui.py` — Tkinter desktop GUI with webcam capture and zoomable preview
- `model/pixel_summary.csv` — Generated dataset (`6,887` rows, 5 categories × 30 images)
- `model/feature_columns.pkl` — Saved feature column list from an earlier training run
- `model/model.py` — Standalone CLI inference helper
- `requirements.txt` — Python package dependencies
- `Pixel Algebra Report.pdf` — Full course report (data cleaning stats, experiments, and visuals)

## Tech Stack
- **Language:** Python 3
- **Data & ML:** NumPy, Pandas, Scikit-learn (`RandomForestRegressor`), Joblib
- **Image Processing & GUI:** Pillow (`PIL`), OpenCV (`cv2`), Tkinter
- **Visualization & API:** Matplotlib, Seaborn, Requests (Pixabay API)

## Getting Started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Tkinter is included with standard Python on Windows/macOS; on some Linux distros install `python3-tk`.)*
2. To reproduce EDA plots and train/evaluate the model from `model/pixel_summary.csv`:
   ```bash
   python new_model_create.py
   ```
3. To generate recommended MSE thresholds per category (`recommended_mse.json`):
   ```bash
   python mse_recomment.py
   ```
4. To launch the desktop GUI (requires a saved `scale_predictor_model.pkl` and matching `feature_columns.pkl`):
   ```bash
   python model_with_ui.py
   ```

## Known Limitations
- `model/scale_predictor_model.pkl` is not committed, and `new_model_create.py` currently evaluates the model and saves plots without calling `joblib.dump(...)` to export the `.pkl` files.
- Category naming and one-hot prefixes differ across scripts (`model/pixel_summary.csv` and `new_model_create.py` use `building`/`plant` without a `category_` prefix, `model/feature_columns.pkl` uses `category_` with 4 categories excluding `building`, and `model_with_ui.py` uses `category_` with plural `buildings`/`plants`). Aligning them before re-exporting `.pkl` files is required for end-to-end GUI inference.
- `model_with_ui.py` uses hardcoded category MSE presets that slightly differ from recomputed `mse_recomment.py` averages for `people`, `environment`, and `building`.
- `new_model_create.py` specifies `Tahoma` for Thai chart labels (intended for Windows environments), and `model_with_ui.py` writes `temp_capture.png` locally when using the webcam.

---
*Note: Developed as a collaborative team project (4 members) for 01076032 Elementary Differential Equations and Linear Algebra at King Mongkut's Institute of Technology Ladkrabang (KMITL), Academic Year 2025.*
