import pandas as pd
import numpy as np
from arch import arch_model
import plotly.graph_objects as go
import os
import warnings

# Import the grid search directly into the backtester
from .egarch_modeling import find_best_egarch_model 

warnings.filterwarnings("ignore")

class WalkForwardBacktester:
    def __init__(self, returns: pd.Series, ticker: str, initial_train_size: int = 504, step_size: int = 7):
        self.returns = returns.dropna()
        self.ticker = ticker
        self.initial_train_size = initial_train_size
        self.step_size = step_size
        self.oos_forecasts = pd.Series(dtype=float)

    def run_wfo_backtest(self, max_p: int = 2, max_q: int = 2, optimize_interval: int = 90):
        """
        Executes a Walk-Forward Optimization loop.
        - optimize_interval: Re-runs the grid search every X days (90 = Quarterly).
        - step_size: Re-fits the MLE weights every X days (7 = Weekly).
        """
        total_obs = len(self.returns)
        if total_obs <= self.initial_train_size:
            raise ValueError("Not enough data to backtest.")

        print(f"\n--- Starting Walk-Forward Optimization (WFO) for {self.ticker} ---")
        print(f"Initial Train Size: {self.initial_train_size} days")
        print(f"MLE Fit Frequency: Every {self.step_size} days")
        print(f"Architecture Optimization: Every {optimize_interval} days\n")

        current_end = self.initial_train_size
        days_since_last_opt = optimize_interval # Force a grid search on the very first loop

        # Placeholders for the dynamically selected parameters
        opt_ar, opt_p, opt_q = 0, 1, 1

        while current_end < total_obs:
            # 1. Isolate the Training Data
            train_data = self.returns.iloc[:current_end]
            steps_to_forecast = min(self.step_size, total_obs - current_end)
            
            # 2. HYPERPARAMETER PHASE: Grid Search (Only runs every 'optimize_interval' days)
            if days_since_last_opt >= optimize_interval:
                print(f"\n[Date: {self.returns.index[current_end-1].date()}] Market regime check: Re-optimizing architecture...")
                
                # Run grid search (save_to_folder=False prevents spamming text files)
                _, best_order = find_best_egarch_model(train_data, max_p=max_p, max_q=max_q, save_to_folder=False)
                
                opt_ar = best_order['AR']
                opt_p = best_order['EGARCH_p']
                opt_q = best_order['EGARCH_q']
                
                print(f"New Optimal Architecture Found: AR({opt_ar})-EGARCH({opt_p},1,{opt_q})")
                days_since_last_opt = 0 # Reset the optimization timer

            # 3. MLE PHASE: Fit the Model Weights
            am = arch_model(
                train_data, 
                mean='ARX' if opt_ar > 0 else 'Constant', lags=opt_ar if opt_ar > 0 else 0,
                vol='EGARCH', p=opt_p, o=1, q=opt_q, dist='t'
            )
            res = am.fit(disp='off')
            
            # 4. FORECAST PHASE: Predict the next 7 days
            forecasts = res.forecast(horizon=steps_to_forecast, method='simulation')
            forecast_var = forecasts.variance.iloc[-1].values
            forecast_vol = np.sqrt(forecast_var)
            
            # 5. Record the strict out-of-sample forecast
            future_dates = self.returns.index[current_end : current_end + steps_to_forecast]
            for date, vol in zip(future_dates, forecast_vol):
                self.oos_forecasts[date] = vol
                
            # 6. Step Forward in time
            current_end += self.step_size
            days_since_last_opt += self.step_size

        print("\nWFO Simulation Complete!")

    def evaluate_and_plot(self, save_to_folder: bool = True, show_plot: bool = False):
        """
        Compares OOS Forecasts against Actual Realized Absolute Returns.
        """
        if self.oos_forecasts.empty:
            raise ValueError("No forecasts generated. Run run_wfo_backtest() first.")

        actual_returns = self.returns.loc[self.oos_forecasts.index]
        actual_abs_returns = np.abs(actual_returns)
        mae = np.mean(np.abs(self.oos_forecasts - actual_abs_returns))

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=actual_abs_returns.index, y=actual_abs_returns,
            mode='lines', name='Actual Absolute Returns (Proxy)',
            line=dict(color='lightgrey', width=1), opacity=0.6
        ))

        fig.add_trace(go.Scatter(
            x=self.oos_forecasts.index, y=self.oos_forecasts,
            mode='lines', name='WFO EGARCH Forecast',
            line=dict(color='#9467bd', width=2) # Purple to distinguish WFO from basic backtest
        ))

        fig.update_layout(
            title=f"<b>{self.ticker} Out-of-Sample Backtest (Walk-Forward Optimized)</b><br>Mean Absolute Error (MAE): {mae:.4f}",
            title_x=0.5,
            xaxis_title="Date",
            yaxis_title="Volatility (%)",
            height=600,
            hovermode="x unified",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

        if save_to_folder:
            output_dir = "dataanalysis"
            os.makedirs(output_dir, exist_ok=True)
            plot_path = os.path.join(output_dir, f"{self.ticker}_WFO_Backtest_Results.html")
            fig.write_html(plot_path)
            print(f"WFO Backtest plot saved to: {plot_path}")

        if show_plot:
            fig.show()