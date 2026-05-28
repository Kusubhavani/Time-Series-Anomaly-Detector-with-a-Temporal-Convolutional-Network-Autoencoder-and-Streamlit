Build a Time-Series Anomaly Detector with a Temporal Convolutional Network Autoencoder and Streamlit
Overview

This project implements a multivariate time-series anomaly detection system using a Temporal Convolutional Network (TCN) Autoencoder. The model learns normal temporal patterns and identifies anomalies using reconstruction error.

The project includes:

Data preprocessing pipeline
TCN Autoencoder training
Anomaly detection and evaluation
Interactive Streamlit dashboard
Dockerized deployment
Automated report generation
Project Structure
.
├── app/
│   └── main.py
├── data/
│   └── processed/
├── docs/
│   └── TCN_vs_LSTM.md
├── models/
│   └── tcn_autoencoder.pth
├── results/
├── scripts/
│   ├── preprocess_data.py
│   ├── train.py
│   └── evaluate.py
├── src/
│   ├── model.py
│   ├── utils.py
│   └── __init__.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── submission.json
└── README.md
Model Architecture

The anomaly detector uses a Temporal Convolutional Network Autoencoder.

Encoder
Causal 1D convolutions
Residual blocks
Dilated convolutions
Latent vector generation
Decoder
Latent reconstruction
Residual TCN blocks
Signal reconstruction
Advantages of TCN
Faster training through parallel computation
Better receptive field control
Stable gradient propagation
Effective long-range dependency modeling
Dataset

Dataset: NASA SMAP (Synthetic fallback used when original data is unavailable)

Configuration:

Window Size: 100
Channels: 8
Latent Dimension: 32
TCN Layers: 4
Kernel Size: 3
Installation
Clone Repository
git clone <repository-url>
cd Build-a-Time-Series-Anomaly-Detector
Install Dependencies
pip install -r requirements.txt
Data Preprocessing

Generate training and testing windows:

python scripts/preprocess_data.py

Output:

data/processed/train.npy
data/processed/test.npy
data/processed/metadata.json
Model Training

Train the TCN Autoencoder:

python scripts/train.py

Output:

models/tcn_autoencoder.pth
Evaluation

Run anomaly detection:

python scripts/evaluate.py

Outputs:

results/anomaly_scores.csv
results/anomalies_percentile.csv
results/anomalies_pot.csv
results/channel_errors.npy
results/reconstruction.npy
Streamlit Dashboard

Launch the dashboard:

streamlit run app/main.py

Features:

Signal Explorer

Visualize multivariate signals.

Reconstruction Overlay

Compare original and reconstructed signals.

Anomaly Score Timeline

Interactive threshold adjustment.

Channel Contribution

Analyze per-channel reconstruction errors.

Generate Full Report

Exports:

results/streamlit_report.json
Docker Usage

Build and run:

docker compose up --build

or

docker-compose up --build
Output Files
Data
train.npy
test.npy
test_series.npy
Model
tcn_autoencoder.pth
Evaluation
anomaly_scores.csv
anomalies_percentile.csv
anomalies_pot.csv
channel_errors.npy
reconstruction.npy
Dashboard Report
streamlit_report.json
Thresholding Methods
Percentile Threshold

Uses the 99th percentile of smoothed reconstruction error.

POT Threshold

Peak Over Threshold based anomaly identification.

Technologies Used
Python
PyTorch
NumPy
Pandas
Streamlit
Plotly
Docker
Scikit-learn
Author

Bhavani

Project: Build a Time-Series Anomaly Detector with a Temporal Convolutional Network Autoencoder and Streamlit