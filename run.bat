@echo off
REM ========================================
REM Sistema de Fine-Tuning Automatizado
REM Script de Execucao para Windows
REM ========================================

echo.
echo ========================================
echo  SISTEMA DE TREINAMENTO DE IA
echo ========================================
echo.

REM Verificar se ambiente virtual existe
if not exist venv (
    echo [ERRO] Ambiente virtual nao encontrado!
    echo Execute install.bat primeiro
    pause
    exit /b 1
)

REM Ativar ambiente virtual
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

REM Verificar se modelo existe
if not exist modelos\*.gguf (
    echo.
    echo [AVISO] Nenhum modelo .gguf encontrado na pasta modelos/
    echo O sistema usara um modelo base para demonstracao
    echo.
    timeout /t 3
)

REM Verificar se dados existem
if not exist dados\*.json (
    if not exist dados\*.jsonl (
        if not exist dados\*.txt (
            echo.
            echo [AVISO] Nenhum dado de treinamento encontrado na pasta dados/
            echo O sistema criara dados de exemplo para demonstracao
            echo.
            timeout /t 3
        )
    )
)

echo.
echo Iniciando treinamento...
echo.

REM Executar aplicação web
python app.py

REM Verificar resultado
if errorlevel 1 (
    echo.
    echo [ERRO] Treinamento falhou!
    echo Verifique os logs em logs/training.log
    pause
    exit /b 1
)

echo.
echo ========================================
echo  TREINAMENTO CONCLUIDO!
echo ========================================
echo.
echo Modelo treinado salvo em: resultados/
echo Logs disponiveis em: logs/training.log
echo.
pause
