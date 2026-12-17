# Pixel Algebra — Automated Pixel Art Generator & Regression Model

An end-to-end data processing and machine learning application that converts images into pixel art using custom NumPy-based K-Means color quantization and predicts optimal scaling parameters via a **Random Forest Regression** model.

## Results & Visualizations

### Desktop GUI (`model_with_ui.py`)
![Pixel Art Generator GUI](docs/gui-demo.png)

### Before & After Comparison
![Original vs Pixel Art Output](docs/sample-results.jpg)

### Dataset Summary (`model/pixel_summary.csv`)
150 cleaned images across 5 categories (30 images per category), totaling **6,887 records**:

| Category | Images | Rows | Scale Range | MSE Range | Avg. Elbow MSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `environment` | 30 | 2,043 | `0.010–0.995` | `175.0–3,196.8` | `707.50` |
| `building` | 30 | 2,033 | `0.010–0.995` | `221.3–4,802.2` | `832.14` |
| `people` | 30 | 1,517 | `0.010–0.850` | `220.1–4,094.1` | `793.99` |
| `food` | 30 | 689 | `0.010–0.425` | `250.1–3,630.3` | `701.62` |
| `plant` | 30 | 605 | `0.010–0.380` | `271.3–3,523.1` | `717.92` |

### Exploratory Analysis & Model Evaluation
*Random Forest Regressor (`n_estimators=100`, 80/20 split, `random_state=42`) evaluated on the committed `model/pixel_summary.csv`: **R² ≈ 0.76**, **MAE ≈ 0.057**, **RMSE ≈ 0.107**.*

*(Note: The two plots below are exported from the course report and carry Thai axis labels; correlation values from that earlier dataset snapshot differ slightly from recomputing on the current CSV.)*

![Correlation Heatmap — Environment](docs/heatmap-environment.png)
![Actual vs Predicted Scale — Environment](docs/prediction-environment.png)

## Project Workflow & Key Features
- **Automated Dataset Collection (`import_pic.py`):** Fetches categorized images (`plants`, `buildings`, `people`, `food`, `environment`) via the Pixabay REST API, followed by manual cleaning and re-labeling (`API_KEY` is left blank in the repo for security).
- **K-Means Quantization & Feature Extraction (`pixel_art.py`):** Iteratively scales 150 cleaned images starting at `0.01` (`+0.005` per step up to `MSE ≤ 300.0`), applies custom NumPy K-Means color quantization (`ratio = 0.05`, `k` in `[4, 256]`), and logs **6,887 records** to `pixel_summary.csv`.
- **Elbow-Point MSE Recommendation (`mse_recomment.py`):** Uses geometric vector projection to detect the optimal Elbow Point on each image's Scale–MSE curve and exports category averages to `recommended_mse.json`.
- **Regression Modeling & Visualization (`new_model_create.py`):** Trains a `RandomForestRegressor` to predict downscaling factors from target MSE, original pixel count, and category, saving correlation heatmaps and actual-vs-predicted plots to `model_visualizations/`.
- **Interactive Desktop GUI (`model_with_ui.py`):** Built with `Tkinter`, `Pillow`, and `OpenCV` for loading images or capturing photos via webcam, choosing categories, adjusting the target MSE slider (`250–2250`), zooming results, and exporting pixel art.
- **CLI Inference Script (`model.py`):** Standalone script demonstrating model loading and pixel-art generation from a target MSE (requires saved `.pkl` model files inside `model/`).

## Repository Structure
```text
Pixel-Algebra-D2-Sem1/
├── docs/
│   ├── gui-demo.png
│   ├── sample-results.jpg
│   ├── heatmap-environment.png
│   └── prediction-environment.png
├── model/
│   └── pixel_summary.csv        # 6,887 rows (5 categories × 30 images)
├── import_pic.py                # Pixabay API dataset fetcher
├── pixel_art.py                 # Batch pixel-art generator & CSV logger
├── mse_recomment.py             # Elbow-point MSE threshold calculator
├── new_model_create.py          # Random Forest training, eval & plots
├── model.py                     # Standalone CLI inference helper
├── model_with_ui.py             # Tkinter + OpenCV desktop GUI
├── Pixel Algebra Report.pdf     # Full course report (26 pages)
├── requirements.txt             # Python dependencies
└── README.md
```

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
2. To reproduce EDA heatmaps, regression plots, and evaluation metrics from `model/pixel_summary.csv`:
   ```bash
   python new_model_create.py
   ```
3. To compute recommended MSE thresholds per category (`recommended_mse.json`):
   ```bash
   python mse_recomment.py
   ```
4. To launch the desktop GUI or CLI script (requires a trained `scale_predictor_model.pkl` and matching `feature_columns.pkl` inside `model/`):
   ```bash
   python model_with_ui.py
   ```

## Known Limitations
- Pre-trained `.pkl` artifacts (`scale_predictor_model.pkl`, `feature_columns.pkl`) are not committed; `new_model_create.py` currently evaluates the model and exports plots without calling `joblib.dump(...)` to save them.
- Category naming and one-hot prefixes differ across scripts (`model/pixel_summary.csv` and `new_model_create.py` use singular `building`/`plant` without a `category_` prefix, while `model_with_ui.py` uses plural `buildings`/`plants` with a `category_` prefix and `model.py` also adds `category_`). Aligning these before exporting `.pkl` files is required for end-to-end inference.
- `model_with_ui.py` uses hardcoded category MSE presets that differ slightly from recomputed `mse_recomment.py` averages for `people` (`738.05` vs `793.99`), `environment` (`787.3` vs `707.50`), and `building` (`832.91` vs `832.14`).
- `pixel_art.py` and `model.py` downscale with `Image.BILINEAR`, whereas `model_with_ui.py` uses `Image.Resampling.LANCZOS`.
- `new_model_create.py` sets `Tahoma` for Thai chart labels (intended for Windows environments), and `model_with_ui.py` writes `temp_capture.png` locally when using the webcam.

---
*Note: Developed as a collaborative team project (4 members) for 01076032 Elementary Differential Equations and Linear Algebra at King Mongkut's Institute of Technology Ladkrabang (KMITL), Academic Year 2025.*
