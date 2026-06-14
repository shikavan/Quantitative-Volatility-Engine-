import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf
import os

class VolatilityAnalyzer:
    
    def __init__(self, data: pd.DataFrame, target_col: str = 'Log_Return'):
        """
        Initializes the analyzer with processed data containing log returns.
        """
        if target_col not in data.columns:
            raise ValueError(f"Column '{target_col}' not found. Please calculate returns first.")
            
        self.data = data.copy()
        self.target_col = target_col
        # Calculate squared returns
        self.data['Log_Return_Sq'] = self.data[self.target_col] ** 2

    def _create_acf_traces(self, series: pd.Series, lags: int, name: str, color: str):
        """Helper method to calculate ACF and format it for Plotly."""
        # Calculate ACF values
        acf_values = acf(series.dropna(), nlags=lags, fft=True)
        lag_axis = np.arange(len(acf_values))
        
        # Calculate 95% Confidence Interval bounds (± 1.96 / sqrt(N))
        n_obs = len(series.dropna())
        conf_level = 1.96 / np.sqrt(n_obs)

        # Create standard Plotly traces for an ACF plot (Lollipops/Stems)
        traces = []
        
        # 1. The lines (stems)
        for x, y in zip(lag_axis, acf_values):
            traces.append(
                go.Scatter(
                    x=[x, x], y=[0, y],
                    mode='lines',
                    line=dict(color=color, width=2),
                    showlegend=False,
                    hoverinfo='skip'
                )
            )
            
        # 2. The markers (heads)
        traces.append(
            go.Scatter(
                x=lag_axis, y=acf_values,
                mode='markers',
                marker=dict(color=color, size=8),
                name=name
            )
        )
        
        return traces, conf_level

    def plot_acf_comparison(self, lags: int = 40, save_to_folder: bool = True):
        """Plots ACF of Returns vs Squared Returns in an interactive Plotly dashboard."""
        fig = make_subplots(
            rows=2, cols=1, 
            vertical_spacing=0.15,
            subplot_titles=("ACF of Log Returns (Directional Autocorrelation)", 
                            "ACF of Squared Returns (Volatility Clustering)")
        )

        # Generate traces for both series
        returns_traces, conf_ret = self._create_acf_traces(self.data[self.target_col], lags, 'Log Returns', '#1f77b4')
        sq_returns_traces, conf_sq = self._create_acf_traces(self.data['Log_Return_Sq'], lags, 'Squared Returns', '#d62728')

        # Add Returns traces to Panel 1
        for trace in returns_traces:
            fig.add_trace(trace, row=1, col=1)
            
        # Add Squared Returns traces to Panel 2
        for trace in sq_returns_traces:
            fig.add_trace(trace, row=2, col=1)

        # Add 95% Confidence Interval shaded regions for both panels
        for row, conf in zip([1, 2], [conf_ret, conf_sq]):
            fig.add_hrect(
                y0=-conf, y1=conf, row=row, col=1,
                fillcolor="rgba(0,0,0,0.1)", line_width=0,
                annotation_text="95% CI", annotation_position="top right"
            )

        # Format Layout
        fig.update_layout(
            title="<b>Autocorrelation Function (ACF) Diagnostics</b>",
            title_x=0.5,
            height=800,
            showlegend=False,
            hovermode="x unified"
        )
        
        # Axis Labels
        fig.update_yaxes(title_text="Autocorrelation", range=[-0.2, 1.1], row=1, col=1)
        fig.update_yaxes(title_text="Autocorrelation", range=[-0.2, 1.1], row=2, col=1)
        fig.update_xaxes(title_text="Lags", row=2, col=1)

        # Save and Show
        if save_to_folder:
            output_dir = "dataanalysis"
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, "acf_diagnostics.html")
            fig.write_html(file_path)
            print(f"Interactive ACF plot successfully saved to: {file_path}")

       