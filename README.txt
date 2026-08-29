PineappleAI v2 - AI Pineapple Decision Support (with real factors)
==================================================================

WHAT'S NEW IN v2
----------------
Now uses FOUR real datasets, not just prices:
  - Pineapple prices (your manual file, cross-validated 98%+ vs API)
  - Kerala weather (temp, rainfall, humidity)
  - Kerala festival calendar (Onam, Vishu, Ramzan, Christmas...)
  - Fuel/diesel trend (Chennai diesel as South-India transport proxy)

Each factor was tested and kept ONLY if it improved accuracy:
  - Green model: weather + festivals + fuel + season
  - Ripe model : festivals + fuel + season  (weather hurt ripe, so dropped)

NEW: Planning Proposals engine — single-batch, staggered (4x25%), and
best-timing plans, each with expected profit.

FILES
-----
  app.py                  - the web page
  engine.py               - forecasting + planning engine
  data_loader.py          - merges the 4 datasets into features
  experiment.py           - proves which factors improve accuracy
  pineapple_prices.xlsx   - your price data
  weather.csv             - weather data
  calendar.xlsx           - festival calendar
  fuel.xlsx               - fuel reference data
  requirements.txt        - libraries
  README.txt              - this file

HOW TO RUN  (inside your project folder, venv active)
-----------------------------------------------------
1.  source venv/bin/activate
2.  pip install -r requirements.txt --break-system-packages
3.  streamlit run app.py
4.  Browser opens at http://localhost:8501
5.  Stop with Ctrl+C

TO SEE THE ACCURACY EXPERIMENT (great for your report/viva):
    python experiment.py
