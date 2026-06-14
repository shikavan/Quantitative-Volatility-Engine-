import pandas as pd
import numpy as np
from arch import arch_model
import plotly.graph_objects as go
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
import os

# Suppress convergence warnings to keep the console clean during the grid search loop
warnings.filterwarnings("ignore")

def find_best_egarch_model(returns: pd.Series, max_p: int = 2, max_q: int = 2, save_to_folder: bool = True):
    """
    Grid search to find the ARMA-EGARCH model with the lowest BIC.
    Saves the optimal order AND the estimated parameters to a text file.
    """
    best_bic = np.inf
    best_model = None
    best_order = None
    
    print("Starting Grid Search for Best Model based on BIC...")
    
    # Loop over ARMA lags
    for ar in range(max_p + 1):
        for ma in range(max_q + 1):
            # Loop over EGARCH lags
            for p in range(1, max_p + 1):
                for q in range(1, max_q + 1):
                    try:
                        # Define the model with constant asymmetric order o=1
                        am = arch_model(
                            returns, 
                            mean='ARX' if ar > 0 else 'Constant', lags=ar if ar > 0 else 0,
                            vol='EGARCH', p=p, o=1, q=q, 
                            dist='t'
                        )
                        
                        # Fit the model
                        res = am.fit(disp='off')
                        
                        # Check BIC
                        if res.bic < best_bic:
                            best_bic = res.bic
                            best_model = res
                            best_order = {'AR': ar, 'MA': ma, 'EGARCH_p': p, 'EGARCH_o': 1, 'EGARCH_q': q}
                            
                    except Exception:
                        # Skip models that fail to converge
                        continue
                        
    print("\n--- Grid Search Complete ---")
    print(f"Best Model Order: {best_order}")
    print(f"Lowest BIC: {best_bic:.4f}")
    
    # Save the results and parameters to a text file
    if save_to_folder and best_order is not None and best_model is not None:
        output_dir = "dataanalysis"
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, "model_order.txt")
        
        with open(file_path, "w") as text_file:
            text_file.write("--- Optimal Model Order (Lowest BIC) ---\n")
            text_file.write(f"Mean Equation (ARMA): AR={best_order['AR']}, MA={best_order['MA']}\n")
            text_file.write(f"Variance Equation (EGARCH): p={best_order['EGARCH_p']}, o={best_order['EGARCH_o']}, q={best_order['EGARCH_q']}\n")
            text_file.write(f"Lowest BIC Score: {best_bic:.4f}\n")
            text_file.write("\nNote: o=1 indicates the asymmetric leverage effect is active.\n\n")
            
            # --- NEW: Append the parameter estimates ---
            text_file.write("--- Preliminary Parameter Estimates (MLE) ---\n")
            text_file.write(best_model.params.to_string() + "\n")
            
        print(f"Optimal order and parameters saved to: {file_path}")
    
    return best_model, best_order


class EgarchModeler:
    
    def __init__(self, data: pd.Series, ticker: str):
        """
        Initializes the modeler with a pandas Series of log returns.
        """
        self.returns = data.dropna()
        self.ticker = ticker
        self.model_result = None

    def fit_model(self, ar_lags=0, p=1, o=1, q=1):
        """
        Fits an AR-EGARCH model via Maximum Likelihood Estimation (MLE).
        - ar_lags: Lags for the Autoregressive (Mean) equation.
        - p: Symmetric shock (ARCH term)
        - o: Asymmetric shock (Leverage effect term, unique to EGARCH)
        - q: Volatility persistence (GARCH term)
        """
        print(f"Fitting AR({ar_lags})-EGARCH({p},{o},{q}) model for {self.ticker}...")
        
        # Define the model. We use a Student's t-distribution ('t') because 
        # financial returns usually have fatter tails than a normal distribution.
        am = arch_model(
            self.returns, 
            mean='ARX' if ar_lags > 0 else 'Constant', lags=ar_lags if ar_lags > 0 else 0, 
            vol='EGARCH', p=p, o=o, q=q, 
            dist='t'
        )
        
        # Fit the model (disp='off' hides the optimization iterations)
        self.model_result = am.fit(disp='off')
        
        # Save the full statistical summary to the dataanalysis folder
        output_dir = "dataanalysis"
        os.makedirs(output_dir, exist_ok=True)
        summary_path = os.path.join(output_dir, f"{self.ticker}_EGARCH_summary.txt")
        
        with open(summary_path, "w") as text_file:
            text_file.write(self.model_result.summary().as_text())
            
        print(f"Full model summary saved to: {summary_path}")
        return self.model_result

    def plot_conditional_volatility(self, save_to_folder: bool = True, show_plot: bool = False):
        """
        Plots Absolute Returns vs the model's Estimated Conditional Volatility.
        - show_plot=False prevents the script from pausing during execution.
        """
        if self.model_result is None:
            raise ValueError("Model not fitted yet. Call fit_model() first.")

        # Extract conditional volatility and calculate absolute returns
        cond_vol = self.model_result.conditional_volatility
        abs_returns = np.abs(self.returns)

        # Create Plotly figure
        fig = go.Figure()

        # Add Absolute Returns (Background noise)
        fig.add_trace(go.Scatter(
            x=self.returns.index, 
            y=abs_returns,
            mode='lines',
            name='Absolute Returns',
            line=dict(color='lightgrey', width=1),
            opacity=0.6
        ))

        # Add Conditional Volatility (The EGARCH prediction)
        fig.add_trace(go.Scatter(
            x=self.returns.index, 
            y=cond_vol,
            mode='lines',
            name='EGARCH Conditional Volatility',
            line=dict(color='#d62728', width=2)
        ))

        # Format Layout
        fig.update_layout(
            title=f"<b>{self.ticker} Volatility Clustering (EGARCH Model)</b>",
            title_x=0.5,
            xaxis_title="Date",
            yaxis_title="Volatility / Absolute Return (%)",
            height=600,
            hovermode="x unified",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

        # Save to 'dataanalysis' folder
        if save_to_folder:
            output_dir = "dataanalysis"
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{self.ticker}_EGARCH_volatility.html")
            fig.write_html(file_path)
            print(f"Interactive EGARCH plot successfully saved to: {file_path}")

        # Only show if explicitly requested, to prevent pausing the script
        if show_plot:
            fig.show()
    
    def check_residuals(self, lags: int = 10, save_to_folder: bool = True):
        """
        Runs the Ljung-Box test on Standardized Residuals and Squared Standardized Residuals.
        A p-value > 0.05 indicates the model successfully captured all autocorrelation.
        """
        if self.model_result is None:
            raise ValueError("Model not fitted yet. Call fit_model() first.")

        print(f"\nRunning Ljung-Box Residual Diagnostics (Lags={lags})...")

        # Extract standardized residuals and drop NaNs
        std_resid = self.model_result.std_resid.dropna()
        
        # Calculate squared standardized residuals
        std_resid_sq = std_resid ** 2

        # Run Ljung-Box Test
        # return_df=True returns a clean pandas DataFrame with the stat and p-value
        lb_test = acorr_ljungbox(std_resid, lags=[lags], return_df=True)
        lb_sq_test = acorr_ljungbox(std_resid_sq, lags=[lags], return_df=True)

        # Extract p-values
        p_val = lb_test['lb_pvalue'].iloc[0]
        p_val_sq = lb_sq_test['lb_pvalue'].iloc[0]

        # Determine Pass/Fail status
        pass_resid = "PASS" if p_val > 0.05 else "FAIL"
        pass_sq_resid = "PASS" if p_val_sq > 0.05 else "FAIL"

        # Format the output report
        report = (
            f"--- Ljung-Box Test Results ({lags} Lags) ---\n\n"
            f"1. Standardized Residuals (z_t) -> Tests the ARMA Mean Equation\n"
            f"   P-Value: {p_val:.4f} | Status: {pass_resid}\n"
            f"   (If PASS: No directional autocorrelation left)\n\n"
            f"2. Squared Standardized Residuals (z_t^2) -> Tests the EGARCH Variance Equation\n"
            f"   P-Value: {p_val_sq:.4f} | Status: {pass_sq_resid}\n"
            f"   (If PASS: No volatility clustering left)\n\n"
            f"Conclusion:\n"
        )

        if pass_resid == "PASS" and pass_sq_resid == "PASS":
            report += "SUCCESS: The model is statistically sound. The residuals are white noise."
        else:
            report += "WARNING: The model did not capture all dynamics. Consider adjusting ARMA/EGARCH orders."

        print(report)

        # Save to text file
        if save_to_folder:
            output_dir = "dataanalysis"
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{self.ticker}_Residual_Diagnostics.txt")
            
            with open(file_path, "w") as text_file:
                text_file.write(report)
            
            print(f"Residual diagnostics report saved to: {file_path}")