import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

class MarketDataIngestor:
    
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.raw_data = None
        self.processed_df = pd.DataFrame()

    def fetch_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Downloads historical OHLCV data from Yahoo Finance."""
        print(f"Fetching data for {self.ticker} from {start_date} to {end_date}...")
        
        asset = yf.Ticker(self.ticker)
        data = asset.history(start=start_date, end=end_date)
        
        if data.empty:
            raise ValueError(f"No data found for ticker {self.ticker}. Check the symbol or dates.")
        
        self.raw_data = data
        self.processed_df['Close'] = data['Close']
        return self.raw_data
    
    def calculate_log_returns(self) -> pd.Series:
        """Calculates log returns: R_t = ln(P_t/P_t-1)"""
        if self.processed_df.empty:
            raise ValueError("No data available. Run fetch_data() first.")
        
        self.processed_df['Log_Return'] = 100 * np.log(self.processed_df['Close'] / self.processed_df['Close'].shift(1))
        self.processed_df.dropna(inplace=True)
        return self.processed_df['Log_Return']
    
    def plot_diagnostics(self, save_to_folder: bool = True):
        """Generates an interactive Plotly chart and saves it to the 'dataanalysis' folder."""
        if 'Log_Return' not in self.processed_df.columns:
            raise ValueError("Log returns not calculated yet. Run calculate_log_returns() first.")

        # Create subplots: 2 rows, 1 column with shared X-axis
        fig = make_subplots(
            rows=2, cols=1, 
            shared_xaxes=True, 
            vertical_spacing=0.1,
            subplot_titles=("Adjusted Close Price", "Log Return (%)")
        )
        
        # Panel 1: Closing Price
        fig.add_trace(
            go.Scatter(
                x=self.processed_df.index, 
                y=self.processed_df['Close'], 
                name='Adjusted Close',
                line=dict(color='#1f77b4')
            ),
            row=1, col=1
        )
        
        # Panel 2: Log Returns
        fig.add_trace(
            go.Scatter(
                x=self.processed_df.index, 
                y=self.processed_df['Log_Return'], 
                name='Log Return (%)',
                line=dict(color='#ff7f0e')
            ),
            row=2, col=1
        )
        
        # Format Layout
        fig.update_layout(
            title=f"<b>{self.ticker} Historical Performance Analysis</b>",
            title_x=0.5,
            height=800,
            hovermode="x unified", # Shows data for both panels on hover
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        # Axis Labels
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Log Return (%)", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)

        # Save to 'dataanalysis' folder
        if save_to_folder:
            output_dir = "dataanalysis"
            os.makedirs(output_dir, exist_ok=True) # Creates the folder if missing
            
            file_path = os.path.join(output_dir, f"{self.ticker}_closingprices_returns.html")
            fig.write_html(file_path)
            print(f"Interactive plot successfully saved to: {file_path}")

       