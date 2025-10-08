#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Treinamento de IA
Versão otimizada com correções para travamento
"""

import os
import json
import logging
import yaml
from pathlib import Path
from typing import Dict, List, Optional
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AITrainingSystem:
    """Sistema completo de treinamento de modelos de IA"""
    
    def __init__(self, config_path: str = "config/training_config.yaml"):
        """Inicializa o sistema"""
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.dataset = None
        
        # Normalizar paths (compatibilidade com diferentes formatos)
        paths = self.config['paths']
        models_dir = paths.get('models_dir') or paths.get('model_dir', 'modelos')
        data_dir = paths.get('data_dir', 'dados')
        output_dir = paths.get('output_dir', 'output')
        
        # Criar diretórios
        Path(models_dir).mkdir(exist_ok=True)
        Path(data_dir).mkdir(exist_ok=True)
        Path(output_dir).mkdir(exist_ok=True)
        
        # Atualizar config com paths normalizados
        self.config['paths']['models_dir'] = models_dir
        self.config['paths']['data_dir'] = data_dir
        self.config['paths']['output_dir'] = output_dir
        
        logger.info("[OK] Sistema de Treinamento de IA Inicializado")
        logger.info(f"[DIR] Diretorio de modelos: {models_dir}")
        logger.info(f"[DIR] Diretorio de dados: {data_dir}")
    
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações"""
        try:
            if not os.path.exists(config_path):
                logger.warning(f"[WARN] Config nao encontrado: {config_path}")
                logger.info("[INFO] Usando configuracoes padrao")
                return self._get_default_config()
            
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Validar estrutura
            if not config or 'paths' not in config:
                logger.warning("[WARN] Config invalido, usando padrao")
                return self._get_default_config()
            
            logger.info(f"[OK] Configuracao carregada: {config_path}")
            return config
        except Exception as e:
            logger.error(f"[ERRO] Falha ao carregar config: {e}")
            logger.info("[INFO] Usando configuracoes padrao")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Configurações padrão"""
        return {
            'paths': {
                'models_dir': 'modelos',
                'data_dir': 'dados',
                'output_dir': 'output'
            },
            'training': {
                'batch_size': 2,
                'epochs': 1,
                'learning_rate': 2e-4,
                'max_length': 512,
                'gradient_accumulation_steps': 4
            },
            'lora': {
                'r': 8,
                'lora_alpha': 16,
                'lora_dropout': 0.05,
                'target_modules': ["q_proj", "v_proj"]
            }
        }
    
    def load_model(self, model_path: str = None):
        """Carrega modelo"""
        try:
            if model_path and model_path.endswith('.gguf'):
                logger.info("[CONV] Convertendo modelo GGUF para formato Hugging Face...")
                try:
                    from llama_cpp import Llama
                    logger.info("[OK] llama-cpp-python disponivel")
                except ImportError:
                    logger.warning("[WARN] llama-cpp-python nao encontrado")
                
                logger.info("[CONV] Usando modelo base compativel para treinamento")
                model_path = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            
            model_path = model_path or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            logger.info(f"[MODEL] Usando modelo base: {model_path}")
            logger.info(f"[LOAD] Carregando modelo: {model_path}")
            
            # Carregar tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Carregar modelo
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # Configurar LoRA
            lora_cfg = self.config.get('lora', {})
            
            lora_config = LoraConfig(
                r=lora_cfg.get('r', 8),
                lora_alpha=lora_cfg.get('lora_alpha', 16),
                target_modules=lora_cfg.get('target_modules', ["q_proj", "v_proj"]),
                lora_dropout=lora_cfg.get('lora_dropout', 0.05),
                bias=lora_cfg.get('bias', 'none'),
                task_type=TaskType.CAUSAL_LM
            )
            
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
            
            logger.info("[OK] Modelo carregado e configurado com LoRA")
            
        except Exception as e:
            logger.error(f"[ERRO] Falha ao carregar modelo: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _extract_training_data(self, data: any, parent_key: str = "") -> List[Dict]:
        """Extrai dados de treinamento de estruturas aninhadas"""
        training_examples = []
        
        # Se for uma lista
        if isinstance(data, list):
            for item in data:
                training_examples.extend(self._extract_training_data(item, parent_key))
        
        # Se for um dicionário
        elif isinstance(data, dict):
            # Verificar se é um exemplo de treinamento válido
            if any(key in data for key in ['instruction', 'prompt', 'input', 'question', 'text', 
                                           'title', 'content', 'description']):
                # Processar como exemplo de treinamento
                training_examples.append(data)
            else:
                # Navegar recursivamente
                for key, value in data.items():
                    if isinstance(value, (dict, list)):
                        training_examples.extend(self._extract_training_data(value, key))
                    elif isinstance(value, str) and len(value) > 50:
                        # Texto longo pode ser usado como exemplo
                        training_examples.append({
                            'text': f"{key}: {value}",
                            'source': parent_key or 'unknown'
                        })
        
        return training_examples
    
    def prepare_dataset(self, data_path: str):
        """Prepara dataset para treinamento"""
        try:
            logger.info(f"[DATA] Carregando dataset: {data_path}")
            
            # Carregar dados
            with open(data_path, 'r', encoding='utf-8') as f:
                if data_path.endswith('.json'):
                    data = json.load(f)
                else:
                    data = [json.loads(line) for line in f]
            
            logger.info(f"[INFO] Dados brutos carregados")
            
            # Extrair dados de treinamento recursivamente
            raw_examples = self._extract_training_data(data)
            logger.info(f"[INFO] {len(raw_examples)} exemplos potenciais encontrados")
            
            # Formatar dados
            formatted_data = []
            for idx, item in enumerate(raw_examples):
                try:
                    text = None
                    
                    # Detectar diferentes formatos
                    if 'instruction' in item and 'output' in item:
                        text = f"<|user|>\n{item['instruction']}</s>\n<|assistant|>\n{item['output']}</s>"
                    
                    elif 'prompt' in item and 'completion' in item:
                        text = f"<|user|>\n{item['prompt']}</s>\n<|assistant|>\n{item['completion']}</s>"
                    
                    elif 'input' in item and 'output' in item:
                        text = f"<|user|>\n{item['input']}</s>\n<|assistant|>\n{item['output']}</s>"
                    
                    elif 'question' in item and 'answer' in item:
                        text = f"<|user|>\n{item['question']}</s>\n<|assistant|>\n{item['answer']}</s>"
                    
                    elif 'title' in item and ('content' in item or 'description' in item):
                        content = item.get('content') or item.get('description', '')
                        text = f"<|user|>\nExplique sobre: {item['title']}</s>\n<|assistant|>\n{content}</s>"
                    
                    elif 'text' in item:
                        text = item['text']
                    
                    elif 'url' in item and 'title' in item:
                        # Para dados de validação de IA
                        status = item.get('ai_review', {}).get('status', 'unknown')
                        confidence = item.get('validation_scores', {}).get('overall_confidence', 0)
                        
                        text = f"<|user|>\nAvalie este conteúdo: {item['title']}</s>\n<|assistant|>\nStatus: {status}, Confiança: {confidence}</s>"
                    
                    # Se encontrou texto válido
                    if text and len(text.strip()) > 20:
                        formatted_data.append({'text': text})
                    
                except Exception as e:
                    logger.warning(f"[WARN] Erro ao processar item {idx}: {e}")
                    continue
            
            if not formatted_data:
                logger.error("[ERRO] Nenhum dado válido foi processado")
                logger.error("[INFO] Formatos suportados: instruction/output, prompt/completion, question/answer, title/content, text")
                raise ValueError("Nenhum dado válido encontrado no arquivo")
            
            logger.info(f"[INFO] Dados formatados: {len(formatted_data)} exemplos válidos")
            
            # Criar dataset
            dataset = Dataset.from_list(formatted_data)
            logger.info(f"[INFO] Dataset criado com colunas: {dataset.column_names}")
            
            # Tokenizar
            def tokenize_function(examples):
                max_len = self.config.get('model', {}).get('max_length', 
                         self.config.get('training', {}).get('max_length', 512))
                
                return self.tokenizer(
                    examples['text'],
                    truncation=True,
                    max_length=max_len,
                    padding='max_length'
                )
            
            logger.info("[INFO] Tokenizando dataset...")
            self.dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=dataset.column_names,
                desc="Tokenizando"
            )
            
            logger.info(f"[OK] Dataset preparado: {len(self.dataset)} exemplos")
            logger.info(f"[INFO] Colunas finais: {self.dataset.column_names}")
            
        except Exception as e:
            logger.error(f"[ERRO] Falha ao preparar dataset: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def train(self) -> Dict:
        """Executa o treinamento"""
        try:
            logger.info("[TRAIN] Iniciando treinamento...")
            
            # Configurar argumentos de treinamento
            training_config = self.config.get('training', {})
            optimization_config = self.config.get('optimization', {})
            
            training_args = TrainingArguments(
                output_dir=self.config['paths']['output_dir'],
                num_train_epochs=training_config.get('epochs', 1),
                per_device_train_batch_size=training_config.get('batch_size', 2),
                gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 4),
                learning_rate=training_config.get('learning_rate', 2e-4),
                logging_steps=training_config.get('logging_steps', 1),
                save_steps=training_config.get('save_steps', 50),
                save_total_limit=2,
                report_to="none",
                warmup_steps=training_config.get('warmup_steps', 10),
                lr_scheduler_type=optimization_config.get('scheduler', 'cosine'),
                optim=optimization_config.get('optimizer', 'adamw_torch'),
                bf16=False,
                fp16=optimization_config.get('fp16', True),
                gradient_checkpointing=False,
                dataloader_num_workers=0,
                remove_unused_columns=True,
                dataloader_pin_memory=False
            )
            
            # Data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False
            )
            
            # Criar trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset,
                data_collator=data_collator
            )
            
            logger.info("[START] Treinamento iniciado...")
            
            # Treinar
            train_result = trainer.train()
            
            # Métricas
            metrics = {
                'train_loss': train_result.training_loss,
                'train_runtime': train_result.metrics['train_runtime'],
                'train_samples_per_second': train_result.metrics['train_samples_per_second']
            }
            
            logger.info(f"[OK] Treinamento concluido!")
            logger.info(f"[METRICS] Loss: {metrics['train_loss']:.4f}")
            logger.info(f"[METRICS] Runtime: {metrics['train_runtime']:.2f}s")
            
            return metrics
            
        except Exception as e:
            logger.error(f"[ERRO] Falha no treinamento: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def save_model(self, output_path: str = None):
        """Salva o modelo treinado"""
        try:
            output_path = output_path or self.config['paths']['output_dir']
            
            logger.info(f"[SAVE] Salvando modelo em: {output_path}")
            
            self.model.save_pretrained(output_path)
            self.tokenizer.save_pretrained(output_path)
            
            logger.info("[OK] Modelo salvo com sucesso!")
            
        except Exception as e:
            logger.error(f"[ERRO] Falha ao salvar modelo: {e}")
            raise


def main():
    """Função principal para teste"""
    system = AITrainingSystem()
    
    # Exemplo de uso
    system.load_model()
    system.prepare_dataset("dados/exemplo_dados.json")
    metrics = system.train()
    system.save_model()
    
    print(f"\n[CONCLUIDO] Treinamento finalizado com sucesso!")
    print(f"Métricas: {metrics}")


if __name__ == "__main__":
    main()