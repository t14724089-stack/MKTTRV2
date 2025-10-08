#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Fine-Tuning Automatizado
Script de Instalação Multiplataforma
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_header(text):
    """Imprime cabeçalho formatado"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60 + "\n")


def print_step(step, total, text):
    """Imprime passo da instalação"""
    print(f"[{step}/{total}] {text}...")


def check_python_version():
    """Verifica versão do Python"""
    print_step(1, 6, "Verificando versão do Python")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ [ERRO] Python 3.8+ necessário. Versão atual: {version.major}.{version.minor}")
        sys.exit(1)
    
    print(f"✅ [OK] Python {version.major}.{version.minor}.{version.micro}")


def create_virtual_environment():
    """Cria ambiente virtual"""
    print_step(2, 6, "Criando ambiente virtual")
    
    venv_path = Path("venv")
    
    if venv_path.exists():
        print("⚠️  Ambiente virtual já existe, pulando...")
        return
    
    try:
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅ [OK] Ambiente virtual criado")
    except subprocess.CalledProcessError:
        print("❌ [ERRO] Falha ao criar ambiente virtual")
        sys.exit(1)


def get_pip_command():
    """Retorna comando pip correto para o sistema"""
    system = platform.system()
    
    if system == "Windows":
        return str(Path("venv") / "Scripts" / "pip.exe")
    else:
        return str(Path("venv") / "bin" / "pip")


def get_python_command():
    """Retorna comando python correto para o sistema"""
    system = platform.system()
    
    if system == "Windows":
        return str(Path("venv") / "Scripts" / "python.exe")
    else:
        return str(Path("venv") / "bin" / "python")


def upgrade_pip():
    """Atualiza pip"""
    print_step(3, 6, "Atualizando pip")
    
    pip_cmd = get_pip_command()
    
    try:
        subprocess.run([pip_cmd, "install", "--upgrade", "pip"], check=True)
        print("✅ [OK] pip atualizado")
    except subprocess.CalledProcessError:
        print("⚠️  [AVISO] Falha ao atualizar pip, continuando...")


def install_dependencies():
    """Instala dependências"""
    print_step(4, 6, "Instalando dependências")
    print("⏳ Isso pode levar vários minutos...\n")
    
    pip_cmd = get_pip_command()
    
    try:
        # Instalar dependências principais
        subprocess.run([pip_cmd, "install", "-r", "requirements.txt"], check=True)
        print("\n✅ [OK] Dependências instaladas")
    except subprocess.CalledProcessError:
        print("❌ [ERRO] Falha ao instalar dependências")
        print("\n💡 Tente instalar manualmente:")
        print(f"   {pip_cmd} install -r requirements.txt")
        sys.exit(1)


def create_directory_structure():
    """Cria estrutura de diretórios"""
    print_step(5, 6, "Criando estrutura de diretórios")
    
    directories = [
        "modelos",
        "dados",
        "checkpoints",
        "resultados",
        "logs",
        "config",
        "services",
        "scripts"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    
    print("✅ [OK] Diretórios criados")


def verify_installation():
    """Verifica instalação"""
    print_step(6, 6, "Verificando instalação")
    
    python_cmd = get_python_command()
    
    # Verificar PyTorch
    try:
        result = subprocess.run(
            [python_cmd, "-c", 
             "import torch; print(f'PyTorch {torch.__version__}'); "
             "print(f'CUDA disponível: {torch.cuda.is_available()}')"],
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError:
        print("⚠️  [AVISO] PyTorch não verificado")
    
    # Verificar Transformers
    try:
        result = subprocess.run(
            [python_cmd, "-c", 
             "import transformers; print(f'Transformers {transformers.__version__}')"],
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
    except subprocess.CalledProcessError:
        print("⚠️  [AVISO] Transformers não verificado")
    
    print("✅ [OK] Verificação concluída")


def create_env_file():
    """Cria arquivo .env de exemplo"""
    env_path = Path(".env")
    
    if env_path.exists():
        return
    
    print("\n📝 Criando arquivo .env de exemplo...")
    
    env_content = """# Configurações de API (opcional)
# Descomente e adicione suas chaves se necessário

# OPENAI_API_KEY=sua_chave_aqui
# GEMINI_API_KEY=sua_chave_aqui
# ANTHROPIC_API_KEY=sua_chave_aqui

# Configurações de hardware
# CUDA_VISIBLE_DEVICES=0
"""
    
    with open(env_path, 'w') as f:
        f.write(env_content)
    
    print("✅ [OK] Arquivo .env criado")


def create_readme():
    """Cria README com instruções"""
    readme_path = Path("README_INSTALACAO.md")
    
    if readme_path.exists():
        return
    
    readme_content = """# Sistema de Fine-Tuning Automatizado

## ✅ Instalação Concluída!

### 📋 Próximos Passos

1. **Coloque seu modelo GGUF**
   ```
   Copie seu arquivo .gguf para a pasta: modelos/
   ```

2. **Prepare seus dados de treinamento**
   ```
   Coloque seus arquivos na pasta: dados/
   Formatos suportados: .json, .jsonl, .txt
   ```

3. **Execute o treinamento**
   ```bash
   # Windows
   run.bat
   
   # Linux/Mac
   ./run.sh
   # ou
   python run.py
   ```

### 📁 Estrutura de Pastas

```
ai_training_system/
├── modelos/          # Coloque seu modelo .gguf aqui
├── dados/            # Coloque seus dados de treinamento aqui
├── checkpoints/      # Checkpoints durante o treinamento
├── resultados/       # Modelo final treinado
├── logs/             # Logs de treinamento
├── config/           # Arquivos de configuração
├── services/         # Serviços especializados
└── scripts/          # Scripts auxiliares
```

### ⚙️ Configuração

Edite o arquivo `config/training_config.yaml` para ajustar:
- Número de épocas
- Tamanho do batch
- Taxa de aprendizado
- Configurações LoRA
- E muito mais...

### 🚀 Comandos Úteis

**Ativar ambiente virtual:**
```bash
# Windows
venv\\Scripts\\activate.bat

# Linux/Mac
source venv/bin/activate
```

**Treinar modelo:**
```bash
python train.py
```

**Treinar com configurações personalizadas:**
```bash
python train.py --config meu_config.yaml --model modelos/meu_modelo.gguf
```

**Apenas avaliar modelo:**
```bash
python train.py --eval-only --model modelos/meu_modelo.gguf
```

### 📊 Formato dos Dados

Os dados de treinamento devem estar em um dos seguintes formatos:

**JSON:**
```json
[
  {
    "text": "Seu texto de treinamento aqui",
    "label": "categoria"
  }
]
```

**JSONL:**
```json
{"text": "Texto 1", "label": "cat1"}
{"text": "Texto 2", "label": "cat2"}
```

**TXT:**
```
Texto simples será automaticamente dividido em chunks.
```

### 🔧 Solução de Problemas

**Erro de memória GPU:**
- Reduza `batch_size` no config
- Aumente `gradient_accumulation_steps`
- Use modelo menor

**CUDA não disponível:**
- Verifique instalação do PyTorch com CUDA
- Execute: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`

**Erro ao carregar modelo GGUF:**
- Certifique-se que o arquivo .gguf está na pasta `modelos/`
- Verifique se o modelo é compatível
- O sistema usará modelo base se GGUF não for compatível

### 📚 Documentação

Para mais informações, consulte:
- `config/training_config.yaml` - Todas as opções de configuração
- `train.py` - Código principal de treinamento
- `logs/training.log` - Logs detalhados

### 🆘 Suporte

Em caso de problemas:
1. Verifique os logs em `logs/training.log`
2. Revise a configuração em `config/training_config.yaml`
3. Certifique-se que todas as dependências estão instaladas

### 📝 Licença

Sistema baseado no ARQV30 Enhanced v3.0
"""
    
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print("✅ [OK] README criado")


def main():
    """Função principal"""
    print_header("INSTALAÇÃO DO SISTEMA DE TREINAMENTO")
    
    try:
        check_python_version()
        create_virtual_environment()
        upgrade_pip()
        install_dependencies()
        create_directory_structure()
        verify_installation()
        create_env_file()
        create_readme()
        
        print_header("INSTALAÇÃO CONCLUÍDA COM SUCESSO!")
        
        print("📋 Próximos passos:")
        print("1. Coloque seu modelo .gguf na pasta 'modelos/'")
        print("2. Coloque seus dados de treinamento na pasta 'dados/'")
        print("3. Execute o treinamento:")
        
        if platform.system() == "Windows":
            print("   run.bat")
        else:
            print("   ./run.sh  ou  python run.py")
        
        print("\n📖 Consulte README_INSTALACAO.md para mais informações")
        print()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Instalação cancelada pelo usuário")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ [ERRO] Erro inesperado: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
