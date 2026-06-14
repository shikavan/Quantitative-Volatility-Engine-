import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

class ForecastingEngine:
    
    def __init__(self, model_result, historical_returns: pd.Series, ticker: str):
        """
        Initializes the forecasting engine.
        Requires the fitted model result, the historical returns (for context), and the ticker.
        """
        if model_result is None:
            raise ValueError("The provided model result is empty. Fit the model before forecasting.")
            
        self.model_result = model_result
        self.returns = historical_returns
        self.ticker = ticker

    def generate_forecast(self, horizon: int = 10, save_to_folder: bool = True, show_plot: bool = False):
        """
        Forecasts future returns and volatility for N days ahead.
        """
        print(f"Generating {horizon}-day forecast for {self.ticker}...")

        # 1. Generate the forecast using the fitted arch model
        # 'simulation' is generally preferred for non-linear models like EGARCH
        forecasts = self.model_result.forecast(horizon=horizon, method='simulation')
        
        # 2. Extract the final forecasted row
        # forecasts.variance contains the variance. Volatility is the square root.
        forecast_var = forecasts.variance.iloc[-1]
        forecast_vol = np.sqrt(forecast_var)
        forecast_mean = forecasts.mean.iloc[-1]

        # 3. Create Future Dates for plotting (bdate_range skips weekends)
        last_date = self.returns.index[-1]
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
        
        # 4. Save numerical forecast to a text file
        output_dir = "dataanalysis"
        if save_to_folder:
            os.makedirs(output_dir, exist_ok=True)
            forecast_path = os.path.join(output_dir, f"{self.ticker}_Forecast_{horizon}Days.txt")
            
            with open(forecast_path, "w") as text_file:
                text_file.write(f"--- {horizon}-Day Forecast for {self.ticker} ---\n\n")
                text_file.write("Date\t\tExpected Return (%)\tExpected Volatility (%)\n")
                text_file.write("-" * 65 + "\n")
                for date, ret, vol in zip(future_dates, forecast_mean, forecast_vol):
                    text_file.write(f"{date.date()}\t{ret:.4f}\t\t\t{vol:.4f}\n")
                    
            print(f"Numerical forecast saved to: {forecast_path}")

        # 5. Plotting: Connect recent history to the forecast
        # Grab the last 60 days of historical volatility so the forecast has visual context
        hist_vol = self.model_result.conditional_volatility.iloc[-60:]
        
        fig = go.Figure()

        # Add Historical Volatility Trace
        fig.add_trace(go.Scatter(
            x=hist_vol.index, 
            y=hist_vol,
            mode='lines',
            name='Recent Historical Volatility',
            line=dict(color='grey', width=2)
        ))

        # Add Forecasted Volatility Trace
        # Prepend the very last historical point to the forecast so the lines connect seamlessly
        plot_dates = [hist_vol.index[-1]] + list(future_dates)
        plot_vols = [hist_vol.iloc[-1]] + list(forecast_vol)

        fig.add_trace(go.Scatter(
            x=plot_dates, 
            y=plot_vols,
            mode='lines+markers',
            name='Forecasted Volatility',
            line=dict(color='#ff7f0e', width=3, dash='dot'),
            marker=dict(size=8)
        ))

        # Format Layout
        fig.update_layout(
            title=f"<b>{self.ticker} {horizon}-Day Volatility Forecast</b>",
            title_x=0.5,
            xaxis_title="Date",
            yaxis_title="Volatility (%)",
            height=600,
            hovermode="x unified",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

        if save_to_folder:
            plot_path = os.path.join(output_dir, f"{self.ticker}_Forecast_plot.html")
            fig.write_html(plot_path)
            print(f"Interactive forecast plot saved to: {plot_path}")

        if show_plot:
            fig.show()