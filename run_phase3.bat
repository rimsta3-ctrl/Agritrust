@echo off
rem Phase 3 of AgriTrust: stress tests, LSTM autoencoder and alerts (about 25 minutes).
rem Run rebuild_models.bat first if the v2 models are not on this computer yet.
rem This script never commits or pushes anything.
cd /d "%~dp0"
echo.
echo === 1/3 Stress tests: harder attacks on the frozen v2 models (about 10 minutes) ===
python scripts\07_stress_tests.py
if errorlevel 1 goto failed
echo.
echo === 2/3 LSTM autoencoder: settings chosen on validation, then test (about 10 minutes) ===
python scripts\09_lstm.py
if errorlevel 1 goto failed
echo.
echo === 3/3 Alerts: incidents, clues and alarm budget ===
python scripts\10_alerts.py
if errorlevel 1 goto failed
echo.
echo === Running the tests ===
python -m pytest -q || echo Tests could not run: install them with  pip install pytest
echo.
echo === Done. Results: reports\stress, reports\lstm, reports\alerts  -  Dashboard: streamlit run app\streamlit_app.py ===
pause
exit /b 0
:failed
echo.
echo Something went wrong: read the messages above, or copy them to Claude.
pause
exit /b 1
