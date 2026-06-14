from core import (
    MarketDataIngestor, 
    VolatilityAnalyzer, 
    EgarchModeler, 
    find_best_egarch_model, 
    ForecastingEngine,
    WalkForwardBacktester
)

def main():
    # Set global parameters
    ticker = "AAPL"
    start_date = "2018-01-01"
    end_date = "2024-01-01"
    forecast_days = 10
    
    print(f"=== Starting Quantitative Volatility Pipeline for {ticker} ===\n")
    
    # ---------------------------------------------------------
    # PHASE 1: Data Ingestion & Diagnostics
    # ---------------------------------------------------------
    print("--- Phase 1: Data Ingestion & Autocorrelation Checks ---")
    
    ingestor = MarketDataIngestor(ticker)
    ingestor.fetch_data(start_date, end_date)
    returns = ingestor.calculate_log_returns()
    
    # Save standard diagnostics plot
    ingestor.plot_diagnostics(save_to_folder=True)
    
    # Check Volatility Clustering (ACF)
    analyzer = VolatilityAnalyzer(ingestor.processed_df)
    analyzer.plot_acf_comparison(lags=40, save_to_folder=True)
    
    # Run the Grid Search (Testing up to p=2, q=2) to find lowest BIC
    # This automatically saves model_order.txt with preliminary MLE params
    best_model, best_order = find_best_egarch_model(returns, max_p=2, max_q=2, save_to_folder=True)
    
    # Extract the winning parameters for the next phase
    ar_opt = best_order['AR']
    p_opt = best_order['EGARCH_p']
    q_opt = best_order['EGARCH_q']
    
    # ---------------------------------------------------------
    # PHASE 2: Final Model Fitting (MLE)
    # ---------------------------------------------------------
    print("\n--- Phase 2: Maximum Likelihood Estimation (MLE) ---")
    
    egarch = EgarchModeler(returns, ticker)
    
    # Fit the model using the dynamically found optimal parameters (o=1 for leverage effect)
    # This automatically saves the full statistical summary to a TXT file
    model_result = egarch.fit_model(ar_lags=ar_opt, p=p_opt, o=1, q=q_opt) 
    egarch.check_residuals(lags=10, save_to_folder=True)  
    # Save the interactive Conditional Volatility overlay plot
    egarch.plot_conditional_volatility(save_to_folder=True, show_plot=False)
    
    # ---------------------------------------------------------
    # PHASE 3: Forecasting
    # ---------------------------------------------------------
    print("\n--- Phase 3: Volatility Forecasting ---")
    
    # Initialize the engine with the fitted model result and historical data
    forecaster = ForecastingEngine(model_result, returns, ticker)
    
    # Generate the multi-day forecast, saving the numbers to TXT and generating the final plot
    forecaster.generate_forecast(horizon=forecast_days, save_to_folder=True, show_plot=False)
    
    # ... [Phases 1, 2, and 3 remain exactly the same] ...
    
    # ---------------------------------------------------------
    # PHASE 4: Walk-Forward Backtesting
    # ---------------------------------------------------------
    print("\n--- Phase 4: Walk-Forward Backtesting ---")
    
    # Initialize backtester: Train on 2 years (504 days), step forward 7 days
    backtester = WalkForwardBacktester(returns, ticker, initial_train_size=504, step_size=7)
    
    # Run the loop using our optimized parameters
    backtester.run_wfo_backtest(max_p=2, max_q=2, optimize_interval=90)
    
    # Evaluate and save the OOS plot
    backtester.evaluate_and_plot(save_to_folder=True, show_plot=False)
    
    print(f"\n=== Pipeline Complete! All outputs have been saved to the 'dataanalysis' folder. ===")
    # print(f"\n=== Pipeline Complete! All outputs have been saved to the 'dataanalysis' folder. ===")

if __name__ == "__main__":
    main()