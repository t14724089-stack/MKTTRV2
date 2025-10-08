#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Fine-Tuning Automatizado
Script de Execução Multiplataforma
"""

import os
import sys
import subprocess
from pathlib import Path
import platform


def print_header(text):
    """Imprime cabeçalho formatado"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60 + "\n")


def check_environment():
    """Verifica ambiente"""
    print("🔍 Verificando ambiente...")
    
    # Verificar ambiente virtual
    venv_path = Path("venv")
    if not venv_path.exists():
        print("❌ [ERRO] Ambiente virtual não encontrado!")
        print("Execute install.py primeiro")
        sys.exit(1)
    
    print("✅ Ambiente virtual encontrado")
    
    # Verificar modelo
    model_dir = Path("modelos")
    gguf_files = list(model_dir.glob("*.gguf"))
    
    if not gguf_files:
        print("⚠️  [AVISO] Nenhum modelo .gguf encontrado em modelos/")
        print("O sistema usará um modelo base para demonstração")
    else:
        print(f"✅ Modelo encontrado: {gguf_files[0].name}")
    
    # Verificar dados
    data_dir = Path("dados")
    data_files = (
        list(data_dir.glob("*.json")) +
        list(data_dir.glob("*.jsonl")) +
        list(data_dir.glob("*.txt"))
    )
    
    if not data_files:
        print("⚠️  [AVISO] Nenhum dado de treinamento encontrado em dados/")
        print("O sistema criará dados de exemplo para demonstração")
    else:
        print(f"✅ Dados encontrados: {len(data_files)} arquivo(s)")
    
    print()


def get_python_command():
    """Retorna comando python correto"""
    system = platform.system()
    
    if system == "Windows":
        return str(Path("venv") / "Scripts" / "python.exe")
    else:
        return str(Path("venv") / "bin" / "python")


def run_training():
    """Executa aplicação web"""
    print_header("INICIANDO APLICAÇÃO WEB")
    
    python_cmd = get_python_command()
    
    try:
        # Executar app.py
        result = subprocess.run(
            [python_cmd, "app.py"],
            check=True
        )
        
        return result.returncode == 0
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [ERRO] Treinamento falhou com código: {e.returncode}")
        print("Verifique os logs em logs/training.log")
        return False
    except KeyboardInterrupt:
        print("\n\n⚠️  Treinamento interrompido pelo usuário")
        return False


def show_results():
    """Mostra resultados do treinamento"""
    print_header("TREINAMENTO CONCLUÍDO")
    
    results_dir = Path("resultados")
    
    if results_dir.exists():
        print("📁 Arquivos gerados:")
        for item in results_dir.iterdir():
            print(f"   - {item.name}")
    
    print("\n📊 Informações:")
    print(f"   - Modelo treinado: resultados/")
    print(f"   - Logs: logs/training.log")
    print(f"   - Checkpoints: checkpoints/")
    
    # Verificar se há resumo
    summary_path = results_dir / "training_summary.json"
    if summary_path.exists():
        print(f"\n📄 Resumo disponível em: {summary_path}")
        
        try:
            import json
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            
            if 'training_metrics' in summary:
                metrics = summary['training_metrics']
                print("\n📈 Métricas de treinamento:")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        print(f"   - {key}: {value:.4f}")
                    else:
                        print(f"   - {key}: {value}")
        except Exception as e:
            print(f"⚠️  Erro ao ler resumo: {e}")
    
    print()


def main():
    """Função principal"""
    try:
        print_header("SISTEMA DE TREINAMENTO DE IA")
        
        # Verificar ambiente
        check_environment()
        
        # Executar treinamento
        success = run_training()
        
        if success:
            # Mostrar resultados
            show_results()
            sys.exit(0)
        else:
            print("\n❌ Treinamento não foi concluído com sucesso")
            sys.exit(1)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Execução cancelada pelo usuário")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ [ERRO] Erro inesperado: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
