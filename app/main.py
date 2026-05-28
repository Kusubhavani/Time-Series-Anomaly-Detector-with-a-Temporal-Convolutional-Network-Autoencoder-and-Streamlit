import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / os.getenv("DATA_PROCESSED_DIR", "data/processed")
RESULTS_DIR = PROJECT_ROOT / os.getenv("RESULTS_DIR", "results")
REPORT_PATH = RESULTS_DIR / "streamlit_report.json"


@st.cache_data(show_spinner=False)
def load_optional_npy(path: Path):
    if path.exists():
        return np.load(path)
    return None


@st.cache_data(show_spinner=False)
def load_optional_csv(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def build_line_figure(timestamps, series_dict, title: str, yaxis_title: str):
    fig = go.Figure()
    for label, values in series_dict.items():
        fig.add_trace(go.Scatter(x=timestamps, y=values, mode="lines", name=label))
    fig.update_layout(title=title, xaxis_title="Timestamp", yaxis_title=yaxis_title, hovermode="x unified")
    return fig


def to_channel_name(index: int) -> str:
    return f"channel_{index}"


def main():
    st.set_page_config(page_title="TCN Anomaly Dashboard", layout="wide")
    st.title("Temporal Convolutional Network Autoencoder Dashboard")

    test_series = load_optional_npy(PROCESSED_DIR / "test_series.npy")
    reconstruction = load_optional_npy(RESULTS_DIR / "reconstruction.npy")
    channel_errors = load_optional_npy(RESULTS_DIR / "channel_errors.npy")
    anomaly_scores = load_optional_csv(RESULTS_DIR / "anomaly_scores.csv")

    if test_series is None:
        st.error("Missing data/processed/test_series.npy. Run preprocess and evaluation pipeline first.")
        return

    if reconstruction is None:
        st.warning("Missing results/reconstruction.npy. Reconstruction overlay will be unavailable.")

    if anomaly_scores is None:
        st.warning("Missing results/anomaly_scores.csv. Anomaly score timeline will be unavailable.")

    if channel_errors is None and reconstruction is not None:
        channel_errors = np.square(test_series - reconstruction)

    n_timestamps, n_channels = test_series.shape
    channel_labels = [to_channel_name(i) for i in range(n_channels)]
    timestamps = np.arange(n_timestamps)

    st.sidebar.header("Controls")
    selected_channels = st.sidebar.multiselect(
        "Signal Explorer Channels",
        options=channel_labels,
        default=channel_labels[: min(4, len(channel_labels))],
    )

    if not selected_channels:
        selected_channels = [channel_labels[0]]

    st.subheader("Signal Explorer")
    selected_signal_data = {}
    for label in selected_channels:
        idx = channel_labels.index(label)
        selected_signal_data[label] = test_series[:, idx]
    st.plotly_chart(
        build_line_figure(timestamps, selected_signal_data, "Original Signals", "Scaled Value"),
        use_container_width=True,
    )

    st.subheader("Reconstruction Overlay")
    overlay_channel = st.selectbox("Overlay Channel", options=channel_labels, index=0)
    overlay_idx = channel_labels.index(overlay_channel)

    overlay_series = {f"original_{overlay_channel}": test_series[:, overlay_idx]}
    if reconstruction is not None:
        overlay_series[f"reconstructed_{overlay_channel}"] = reconstruction[:, overlay_idx]

    st.plotly_chart(
        build_line_figure(timestamps, overlay_series, "Original vs Reconstructed Signal", "Scaled Value"),
        use_container_width=True,
    )

    st.subheader("Anomaly Score Timeline")
    threshold = None
    selected_anomaly_indices = np.array([], dtype=np.int64)

    if anomaly_scores is not None and not anomaly_scores.empty:
        score_min = float(anomaly_scores["smoothed_error"].min())
        score_max = float(anomaly_scores["smoothed_error"].max())
        default_threshold = float(anomaly_scores["smoothed_error"].quantile(0.99))

        threshold = st.slider(
            "Interactive Threshold",
            min_value=score_min,
            max_value=score_max,
            value=min(max(default_threshold, score_min), score_max),
        )

        selected_anomaly_indices = anomaly_scores.loc[
            anomaly_scores["smoothed_error"] > threshold, "timestamp"
        ].to_numpy(dtype=np.int64)

        score_fig = go.Figure()
        score_fig.add_trace(
            go.Scatter(
                x=anomaly_scores["timestamp"],
                y=anomaly_scores["smoothed_error"],
                mode="lines",
                name="smoothed_error",
            )
        )
        score_fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="threshold")

        if selected_anomaly_indices.size > 0:
            score_fig.add_trace(
                go.Scatter(
                    x=anomaly_scores.iloc[selected_anomaly_indices]["timestamp"],
                    y=anomaly_scores.iloc[selected_anomaly_indices]["smoothed_error"],
                    mode="markers",
                    marker={"size": 7, "color": "red"},
                    name="detected_anomalies",
                )
            )

        score_fig.update_layout(
            xaxis_title="Timestamp",
            yaxis_title="Smoothed Reconstruction Error",
            hovermode="x unified",
        )
        st.plotly_chart(score_fig, use_container_width=True)
    else:
        st.info("Anomaly timeline unavailable until results/anomaly_scores.csv is generated.")

    st.subheader("Channel Contribution")
    if channel_errors is not None:
        default_event = int(selected_anomaly_indices[0]) if selected_anomaly_indices.size > 0 else int(n_timestamps // 2)
        event_ts = st.slider(
            "Anomalous Timestamp",
            min_value=0,
            max_value=n_timestamps - 1,
            value=default_event,
            step=1,
        )
        contrib_vals = channel_errors[event_ts]

        contrib_df = pd.DataFrame({"channel": channel_labels, "error": contrib_vals})
        contrib_fig = go.Figure(
            data=[go.Bar(x=contrib_df["channel"], y=contrib_df["error"], marker_color="#2E7D32")]
        )
        contrib_fig.update_layout(xaxis_title="Channel", yaxis_title="Squared Error", showlegend=False)
        st.plotly_chart(contrib_fig, use_container_width=True)
    else:
        st.info("Channel contribution unavailable until reconstruction artifacts are generated.")
        event_ts = int(n_timestamps // 2)
        contrib_vals = np.zeros(n_channels, dtype=float)

    if st.button("Generate Full Report"):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        sample_limit = min(500, n_timestamps)
        sample_idx = np.arange(sample_limit)

        signal_data = {
            "timestamps": sample_idx.tolist(),
            "channels": {
                label: test_series[sample_idx, channel_labels.index(label)].astype(float).tolist()
                for label in selected_channels
            },
        }

        if reconstruction is not None:
            reconstruction_data = {
                "timestamps": sample_idx.tolist(),
                "channels": {
                    label: reconstruction[sample_idx, channel_labels.index(label)].astype(float).tolist()
                    for label in selected_channels
                },
            }
        else:
            reconstruction_data = {"timestamps": sample_idx.tolist(), "channels": {}}

        if anomaly_scores is not None and not anomaly_scores.empty:
            anomaly_score_payload = [
                {"timestamp": int(row.timestamp), "score": float(row.smoothed_error)}
                for row in anomaly_scores[["timestamp", "smoothed_error"]].itertuples(index=False)
            ]
        else:
            anomaly_score_payload = []

        channel_contrib_payload = {
            "timestamp": int(event_ts),
            "contributions": {channel_labels[i]: float(contrib_vals[i]) for i in range(n_channels)},
        }

        report = {
            "signalData": signal_data,
            "reconstructionData": reconstruction_data,
            "anomalyScores": anomaly_score_payload,
            "channelContributions": channel_contrib_payload,
        }

        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        st.success(f"Report generated: {REPORT_PATH}")
        st.download_button(
            "Download Full Report JSON",
            data=json.dumps(report, indent=2),
            file_name="streamlit_report.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
