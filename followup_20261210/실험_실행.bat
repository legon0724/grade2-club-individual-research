@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo [1/4] 파이썬 찾기
set "BASEPY="
for %%P in (
  "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "C:\Program Files\Python312\python.exe"
  "C:\Program Files\Python313\python.exe"
) do if not defined BASEPY if exist %%P set "BASEPY=%%~P"
if not defined BASEPY (
  py -3 -c "import sys" >nul 2>nul && set "BASEPY=py -3"
)
if not defined BASEPY (
  echo 파이썬을 찾지 못했습니다. 이 화면을 캡처해서 Claude에게 보내주세요.
  pause
  exit /b 1
)
echo 사용할 파이썬: %BASEPY%

echo [2/4] 가상환경 준비 및 패키지 설치 (처음 한 번만 오래 걸림, 약 200MB)
if not exist ".venv\Scripts\python.exe" (
  if "%BASEPY%"=="py -3" (py -3 -m venv .venv) else ("%BASEPY%" -m venv .venv)
)
if not exist ".venv\Scripts\python.exe" (
  echo 가상환경 생성 실패. 이 화면을 캡처해서 Claude에게 보내주세요.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q
if errorlevel 1 (
  echo 패키지 설치 실패. 인터넷 연결을 확인하고, 이 화면을 캡처해서 보내주세요.
  pause
  exit /b 1
)

echo [3/4] 측정 시작 (다른 프로그램은 꺼두세요, 약 3~10분)
".venv\Scripts\python.exe" cpu_int8_followup.py --outdir results

echo [4/4] 그래프 생성
".venv\Scripts\python.exe" make_followup_figures.py --results results\results.json --outdir results

echo.
echo === 끝. 이 창을 캡처하고, Claude에게 "CPU 실험 끝" 이라고 말해주세요 ===
pause
