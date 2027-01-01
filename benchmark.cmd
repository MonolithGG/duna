@echo off
setlocal
cd /d "%~dp0"
if exist "out\duna.exe" (
    set "DUNA=out\duna.exe"
) else (
    set "DUNA=duna.exe"
)
"%DUNA%" info
if errorlevel 1 goto failed
"%DUNA%" test
if errorlevel 1 goto failed
"%DUNA%" bench --full
if errorlevel 1 goto failed
echo.
echo Concluido. Veja reports\full.csv e reports\full.profile
pause
exit /b 0
:failed
echo Falha nos testes da Duna.
pause
exit /b 1
