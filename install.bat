@echo off
REM ========================================
REM Sistema de Fine-Tuning Automatizado
REM Script de Instalacao para Windows
REM ========================================

echo.
echo ========================================
echo  INSTALACAO DO SISTEMA DE TREINAMENTO
echo ========================================
echo.

REM Verificar se Python esta instalado
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado!
    echo Por favor, instale Python 3.8 ou superior de https://www.python.org/
    pause
    exit /b 1
)

echo [OK] Python encontrado
python --version

REM Verificar versao do Python
python -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"
if errorlevel 1 (
    echo [ERRO] Python 3.8+ necessario!
    pause
    exit /b 1
)

echo [OK] Versao do Python compativel
echo.

REM Criar ambiente virtual
echo [1/5] Criando ambiente virtual...
if exist venv (
    echo Ambiente virtual ja existe, pulando...
) else (
    python -m venv venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar ambiente virtual
        pause
        exit /b 1
    )
    echo [OK] Ambiente virtual criado
)
echo.

REM Ativar ambiente virtual
echo [2/5] Ativando ambiente virtual...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERRO] Falha ao ativar ambiente virtual
    pause
    exit /b 1
)
echo [OK] Ambiente virtual ativado
echo.

REM Atualizar pip
echo [3/5] Atualizando pip...
python -m pip install --upgrade pip
echo [OK] pip atualizado
echo.

REM Instalar dependencias
echo [4/5] Instalando dependencias...
echo Isso pode levar varios minutos...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias
    pause
    exit /b 1
)
echo [OK] Dependencias instaladas
echo.

REM Criar diretorios necessarios
echo [5/5] Criando estrutura de diretorios...
if not exist modelos mkdir modelos
if not exist dados mkdir dados
if not exist checkpoints mkdir checkpoints
if not exist resultados mkdir resultados
if not exist logs mkdir logs
echo [OK] Diretorios criados
echo.

REM Verificar instalacao do PyTorch
echo Verificando instalacao do PyTorch...
python -c "import torch; print(f'PyTorch {torch.__version__} instalado'); print(f'CUDA disponivel: {torch.cuda.is_available()}')"
echo.

REM Criar arquivo .env de exemplo
if not exist .env (
    echo Criando arquivo .env de exemplo...
    (
        echo # Configuracoes de API ^(opcional^)
        echo OPENAI_API_KEY=sua_chave_aqui
        echo GEMINI_API_KEY=sua_chave_aqui
        echo ANTHROPIC_API_KEY=sua_chave_aqui
    ) > .env
    echo [OK] Arquivo .env criado
)
echo.

echo ========================================
echo  INSTALACAO CONCLUIDA COM SUCESSO!
echo ========================================
echo.
echo Proximos passos:
echo 1. Coloque seu modelo .gguf na pasta 'modelos/'
echo 2. Coloque seus dados de treinamento na pasta 'dados/'
echo 3. Execute: run.bat
echo.
echo Para ativar o ambiente virtual manualmente:
echo   venv\Scripts\activate.bat
echo.
pause
