@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3 -m venv .venv
)
if errorlevel 1 goto erro
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto erro
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erro
echo Instalacao concluida. Abra INICIAR_WINDOWS.bat.
pause
exit /b 0
:erro
echo Instalacao interrompida. Confira a mensagem acima e o LEIA_ME.md.
echo Use Python 3.11 ou 3.12 de 64 bits e conexao com a internet.
pause
exit /b 1
