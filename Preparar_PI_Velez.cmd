@echo off
setlocal
cd /d "%~dp0"
if not exist "src\inference\concatenado_v3.py" (
  echo Copia este archivo a la raiz del repositorio PI-Velez-Final-main, al lado de src.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fallo
".venv\Scripts\python.exe" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fallo
".venv\Scripts\python.exe" -m pip install numpy nibabel
if errorlevel 1 goto fallo
if not exist "pesos" mkdir "pesos"
echo Listo. Copia tus dos archivos .pth a pesos y revisa el README.md.
pause
exit /b 0
:fallo
echo No se completo la preparacion. Revisa el mensaje anterior y confirma que py -3.11 funciona.
pause
exit /b 1
