#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Fine-Tuning - Servidor Web
Interface gráfica para treinamento e chat com modelo
"""

import os
import json
import logging
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import threading
from datetime import datetime
import torch

from train import AITrainingSystem

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 * 1024  # 5GB max upload
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet', max_http_buffer_size=5 * 1024 * 1024 * 1024)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Estado global
app_state = {
    'model_loaded': False,
    'model_path': None,
    'training_active': False,
    'chat_model': None,
    'chat_tokenizer': None,
    'training_system': None
}

def load_chat_model(model_path: str):
    """Carrega modelo para chat"""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        logger.info(f"Carregando modelo para chat: {model_path}")

        # Se for GGUF, usar modelo base
        if model_path.endswith('.gguf'):
            logger.info("Modelo GGUF detectado, usando TinyLlama para chat")
            model_path = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        # Carregar tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Carregar modelo
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        # IMPORTANTE: Atualizar o estado global
        app_state['chat_model'] = model
        app_state['chat_tokenizer'] = tokenizer

        logger.info("Modelo carregado com sucesso para chat")
        return True

    except Exception as e:
        logger.error(f"Erro ao carregar modelo: {e}")
        import traceback
        traceback.print_exc()
        return False


@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/upload_model', methods=['POST'])
def upload_model():
    """Upload do modelo GGUF com streaming"""
    try:
        if 'model' not in request.files:
            return jsonify({'success': False, 'error': 'Nenhum arquivo enviado'}), 400

        file = request.files['model']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Arquivo vazio'}), 400

        if not file.filename.endswith('.gguf'):
            return jsonify({'success': False, 'error': 'Apenas arquivos .gguf são permitidos'}), 400

        # Salvar modelo com streaming
        model_dir = Path('modelos')
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / file.filename

        # Salvar em chunks para arquivos grandes
        chunk_size = 8192 * 1024  # 8MB chunks
        with open(model_path, 'wb') as f:
            while True:
                chunk = file.stream.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)

        app_state['model_path'] = str(model_path)

        # Carregar o modelo para chat após o upload bem-sucedido
        if load_chat_model(str(model_path)):
            app_state['model_loaded'] = True
            logger.info("Modelo carregado e disponível para chat")
        else:
            logger.error("Falha ao carregar o modelo para chat após upload.")
            return jsonify({'success': False, 'error': 'Falha ao carregar o modelo para chat'}), 500

        return jsonify({
            'success': True,
            'filename': file.filename,
            'size': os.path.getsize(model_path),
            'path': str(model_path)
        })
    except Exception as e:
        logger.error(f"Erro no upload do modelo: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/upload_data', methods=['POST'])
def upload_data():
    """Upload dos dados de treinamento"""
    try:
        if 'data' not in request.files:
            return jsonify({'success': False, 'error': 'Nenhum arquivo enviado'}), 400

        file = request.files['data']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Arquivo vazio'}), 400

        # Validar formato JSON
        if not file.filename.endswith(('.json', '.jsonl')):
            return jsonify({'success': False, 'error': 'Apenas arquivos JSON são permitidos'}), 400

        # Salvar dados
        data_dir = Path('dados')
        data_dir.mkdir(exist_ok=True)
        data_path = data_dir / file.filename
        file.save(str(data_path))

        # Validar conteúdo JSON
        with open(data_path, 'r', encoding='utf-8') as f:
            if file.filename.endswith('.json'):
                data = json.load(f)
            else:
                data = [json.loads(line) for line in f]

        return jsonify({
            'success': True,
            'filename': file.filename,
            'samples': len(data),
            'path': str(data_path)
        })
    except Exception as e:
        logger.error(f"Erro no upload dos dados: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/start_training', methods=['POST'])
def start_training():
    """Iniciar treinamento"""
    try:
        config = request.json

        if app_state['training_active']:
            return jsonify({'success': False, 'error': 'Treinamento já em andamento'}), 400

        # Criar sistema de treinamento
        app_state['training_system'] = AITrainingSystem()
        app_state['training_active'] = True

        # Executar treinamento em thread separada
        def train_thread():
            try:
                socketio.emit('training_status', {'status': 'Carregando modelo...'})
                app_state['training_system'].load_model(app_state.get('model_path'))

                socketio.emit('training_status', {'status': 'Preparando dados...'})
                app_state['training_system'].prepare_dataset(config.get('data_path'))

                socketio.emit('training_status', {'status': 'Iniciando treinamento...'})
                metrics = app_state['training_system'].train()

                socketio.emit('training_complete', {'metrics': metrics})
                app_state['training_active'] = False
            except Exception as e:
                logger.error(f"Erro no treinamento: {e}")
                socketio.emit('training_error', {'error': str(e)})
                app_state['training_active'] = False

        thread = threading.Thread(target=train_thread)
        thread.start()

        return jsonify({'success': True, 'message': 'Treinamento iniciado'})
    except Exception as e:
        logger.error(f"Erro ao iniciar treinamento: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/save_model', methods=['POST'])
def save_model():
    """Salvar modelo treinado em formato GGUF"""
    try:
        data = request.json
        output_path = data.get('output_path', 'modelo_treinado.gguf')

        if not app_state.get('training_system'):
            return jsonify({'success': False, 'error': 'Nenhum modelo treinado disponível'}), 400

        # Converter e salvar modelo
        model = app_state['training_system'].model
        tokenizer = app_state['training_system'].tokenizer

        # Salvar em formato Hugging Face primeiro
        temp_dir = Path('temp_model')
        temp_dir.mkdir(exist_ok=True)
        model.save_pretrained(str(temp_dir))
        tokenizer.save_pretrained(str(temp_dir))

        return jsonify({
            'success': True,
            'path': str(temp_dir),
            'message': 'Modelo salvo com sucesso'
        })
    except Exception as e:
        logger.error(f"Erro ao salvar modelo: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Endpoint para chat com o modelo"""
    try:
        data = request.json
        message = data.get('message', '')
        session_id = data.get('session_id', 'default')

        # Verificar se o modelo está carregado no app_state
        if not app_state.get('chat_model') or not app_state.get('chat_tokenizer'):
            return jsonify({
                'success': False,
                'error': 'Modelo não carregado. Faça upload de um modelo primeiro.'
            }), 400

        chat_model = app_state['chat_model']
        chat_tokenizer = app_state['chat_tokenizer']

        logger.info(f"Recebida mensagem: {message}")

        # Formatar mensagem no estilo chat do TinyLlama
        formatted_message = f"<|user|>\n{message}</s>\n<|assistant|>\n"

        # Preparar input
        inputs = chat_tokenizer(formatted_message, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(chat_model.device) for k, v in inputs.items()}

        # Gerar resposta
        with torch.no_grad():
            outputs = chat_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=chat_tokenizer.pad_token_id,
                eos_token_id=chat_tokenizer.eos_token_id
            )

        # Decodificar apenas os tokens novos (sem o input)
        input_length = inputs['input_ids'].shape[1]
        response_tokens = outputs[0][input_length:]
        response = chat_tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

        # Limpar resposta
        if not response or len(response) < 2:
            response = "Desculpe, não consegui gerar uma resposta adequada. Pode reformular sua pergunta?"

        logger.info(f"Resposta gerada: {response}")

        return jsonify({
            'success': True,
            'response': response,
            'session_id': session_id
        })

    except Exception as e:
        logger.error(f"Erro no chat: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@socketio.on('chat_message')
def handle_chat(data):
    """Processar mensagem do chat via WebSocket"""
    try:
        message = data.get('message', '')

        # Usar o modelo de chat do app_state, não o training_system
        if not app_state.get('chat_model') or not app_state.get('chat_tokenizer'):
            emit('chat_response', {'error': 'Modelo não carregado'})
            return

        chat_model = app_state['chat_model']
        chat_tokenizer = app_state['chat_tokenizer']

        # Formatar mensagem no estilo chat do TinyLlama
        formatted_message = f"<|user|>\n{message}</s>\n<|assistant|>\n"

        # Preparar input
        inputs = chat_tokenizer(formatted_message, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(chat_model.device) for k, v in inputs.items()}

        # Gerar resposta
        with torch.no_grad():
            outputs = chat_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.1,
                pad_token_id=chat_tokenizer.pad_token_id,
                eos_token_id=chat_tokenizer.eos_token_id
            )

        # Decodificar apenas os tokens novos (sem o input)
        input_length = inputs['input_ids'].shape[1]
        response_tokens = outputs[0][input_length:]
        response = chat_tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

        # Limpar resposta
        if not response or len(response) < 2:
            response = "Desculpe, não consegui gerar uma resposta adequada. Pode reformular sua pergunta?"

        emit('chat_response', {'response': response})
    except Exception as e:
        logger.error(f"Erro no chat: {e}")
        import traceback
        traceback.print_exc()
        emit('chat_response', {'error': str(e)})

@app.route('/model_status')
def model_status():
    """Status do modelo"""
    return jsonify({
        'loaded': app_state['model_loaded'],
        'path': app_state.get('model_path'),
        'training_active': app_state['training_active'],
        'chat_available': app_state.get('chat_model') is not None
    })

if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)