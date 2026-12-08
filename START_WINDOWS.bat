@echo off
title HET TDA
cd /d "%~dp0"

if not exist "run_wsl.sh" goto notextracted

where wsl >nul 2>nul
if errorlevel 1 goto install
wsl -e true >nul 2>nul
if errorlevel 1 goto notready

echo Starting HET TDA ... (first run takes 2-3 minutes)
echo.
wsl -e bash ./run_wsl.sh
echo.
echo ------------------------------------------------------------
echo HET TDA has stopped. If it did not work, copy the messages
echo above and send them.
echo ------------------------------------------------------------
goto end

:notextracted
echo [!] run_wsl.sh was not found next to this file.
echo     Extract the WHOLE zip first (right-click the zip - Extract All),
echo     then double-click START_WINDOWS.bat inside the extracted folder.
goto end

:notready
echo [!] WSL is installed but Ubuntu is not ready yet.
echo     1. Restart the computer if you have not done so since installing.
echo     2. Open "Ubuntu" from the Start menu once and create a user name
echo        and password. Wait until you see a prompt ending with $ .
echo     3. Close it and double-click START_WINDOWS.bat again.
echo.
echo     If there is no "Ubuntu" in the Start menu, press a key now and
echo     this window will install it.
pause
wsl --install -d Ubuntu
goto end

:install
echo This program uses the Linux feature of Windows (WSL). Installing it now.
echo Click "Yes" when Windows asks for administrator permission.
echo.
powershell -NoProfile -Command "Start-Process wsl -ArgumentList '--install','-d','Ubuntu' -Verb RunAs -Wait"
echo.
echo When the installation has finished:
echo   1. Restart the computer.
echo   2. An Ubuntu window opens: create a user name and password (once).
echo   3. Double-click START_WINDOWS.bat again.

:end
echo.
pause
