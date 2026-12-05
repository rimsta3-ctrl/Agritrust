@echo off
rem Rebuilds the AgriTrust data, models and reports on this computer (about 5 minutes).
rem Double-click this file, or run it from a terminal opened in the project folder.
cd /d "%~dp0"
echo.
echo === AgriTrust: rebuilding data, attacks, features, models and reports (about 5 minutes) ===
echo.
python scripts\run_all.py
if errorlevel 1 (
  echo.
  echo Something went wrong: read the messages above, or copy them to Claude.
  pause
  exit /b 1
)
echo.
echo === Running the tests ===
python -m pytest -q || echo Tests could not run: install them with  pip install pytest
echo.
echo === Done. Results: reports\results_summary.md  -  Dashboard: streamlit run app\streamlit_app.py ===
pause
