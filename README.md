# Cell Detection in Microscopy Images with YOLOv26

This repository hosts a high-performance deep learning workflow designed to detect and outline cells in brightfield microscopy datasets. Built using **YOLO**, this solution automates the object detection process to assist in biomedical analysis and live-cell tracking tasks.

## 🛠️ Technology Stack
- **Deep Learning Model:** YOLO (Ultralytics custom architecture)
- **Frontend/Backend Dashboard:** Streamlit
- **Data Processing:** Hugging Face Datasets (`mario-dg/scc_real`), OpenCV, Pillow, NumPy, Pandas
- **Visualization:** Seaborn, Matplotlib, Streamlit Metrics

## 📊 Model Performance Metrics
- **Precision:** 95.61%
- **Recall:** 91.38%
- **F1-Score:** 93.45%

## 🚀 Project Layout
- `app.py`: Interactive Streamlit dashboard visualizing metrics, raw inferences, and sample failures.
- `README.md`: Project documentation and architecture details.

## 🏃 How to Start the Streamlit Dashboard
To run and preview your application locally, follow these simple commands in your terminal:

1. **Install Dependencies:**
   ```bash
   pip install streamlit ultralytics pandas matplotlib seaborn pillow numpy
   ```

2. **Run the Dashboard:**
   ```bash
   streamlit run app.py
   ```
