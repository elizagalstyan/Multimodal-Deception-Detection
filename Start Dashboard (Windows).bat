@echo off
REM Double-click this file to start the Phase 1 dashboard (Windows).
REM It finds Miniconda/Anaconda, activates the "phase1" environment and opens the browser.
cd /d "%~dp0"

set "ACT="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3") do (
  if not defined ACT if exist "%%~D\Scripts\activate.bat" set "ACT=%%~D\Scripts\activate.bat"
)

if defined ACT (
  call "%ACT%" phase1
) else (
  where conda >nul 2>nul && call conda activate phase1
)
if errorlevel 1 (
  echo.
  echo Could not activate the "phase1" environment.
  echo Open "Anaconda Prompt" from the Start menu and run, inside this folder:
  echo     conda env create -f environment.yml
  echo.
  pause
  exit /b 1
)

python start_dashboard.py
echo.
echo The dashboard has stopped. You can close this window.
pause
