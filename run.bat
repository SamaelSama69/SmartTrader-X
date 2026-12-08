@echo off
cd /d "%~dp0"
echo Starting SmartTrader Pro Components...
echo.

echo Launching Sentiment Server...
start "Sentiment Server" "%~dp0scripts\run_sentiment_server.bat"

echo Launching Autonomous Bot...
start "AutoBot" "%~dp0scripts\run_autobot.bat"

echo Launching GUI Dashboard...
start "Dashboard" "%~dp0scripts\run_gui.bat"

echo Launching Price Refresher...
start "Refresher" "%~dp0scripts\run_refresher.bat"

echo.
echo All components have been launched in separate windows!
echo You can close this window now.
pause
