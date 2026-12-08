@echo off
title HET TDA
cd /d "%~dp0"
if not exist "python\python.exe" goto notextracted
if not exist "app\hettda" goto notextracted

echo HET TDA is starting. Your browser will open in a moment.
echo Keep this window open while you use it. Close it to quit.
echo.
python\python.exe -X utf8 -m hettda serve
echo.
echo HET TDA has stopped. If something went wrong, send the messages above.
goto end

:notextracted
echo [!] The program files were not found next to this file.
echo     Extract the WHOLE zip first (right-click the zip - Extract All),
echo     then double-click HET-TDA.bat inside the extracted folder.

:end
echo.
pause
