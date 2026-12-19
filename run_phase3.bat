@echo off
rem Phase 3 of AgriTrust: stress tests, second greenhouse, LSTM autoencoder, alerts, weather (about 35 minutes).
rem Run rebuild_models.bat first if the v2 models are not on this computer yet.
rem Step 2 needs data\raw\Greenhouse-2.xlsx; step 5 downloads the weather once if data\external has no copy.
rem This script never commits or pushes anything.
cd /d "%~dp0"
echo.
echo === 1/5 Stress tests: harder attacks on the frozen v2 models (about 10 minutes) ===
python scripts\07_stress_tests.py
if errorlevel 1 goto failed
echo.
echo === 2/5 Greenhouse-2: same method on the second greenhouse, and transfer of the Greenhouse-1 models ===
python scripts\08_greenhouse2.py
if errorlevel 1 goto failed
echo.
echo === 3/5 LSTM autoencoder: settings chosen on validation, then test (about 10 minutes) ===
python scripts\09_lstm.py
if errorlevel 1 goto failed
echo.
echo === 4/5 Alerts: incidents, clues and alarm budget ===
python scripts\10_alerts.py
if errorlevel 1 goto failed
echo.
echo === 5/5 Outside weather: does it help? ===
python scripts\11_weather.py
if errorlevel 1 goto failed
echo.
echo === Running the tests ===
python -m pytest -q || echo Tests could not run: install them with  pip install pytest
echo.
echo === Done. Results: reports\stress, reports\greenhouse2, reports\lstm, reports\alerts, reports\weather  -  Dashboard: streamlit run app\streamlit_app.py ===
pause
exit /b 0
:failed
echo.
echo Something went wrong: read the messages above, or copy them to Claude.
pause
exit /b 1
