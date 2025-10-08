
// Conectar ao servidor Socket.IO
const socket = io();

// Estado da aplicação
let appState = {
    modelLoaded: false,
    dataLoaded: false,
    trainingActive: false,
    modelPath: null,
    dataPath: null
};

// Elementos DOM
const modelFile = document.getElementById('modelFile');
const dataFile = document.getElementById('dataFile');
const startTraining = document.getElementById('startTraining');
const saveModel = document.getElementById('saveModel');
const messageInput = document.getElementById('messageInput');
const sendMessage = document.getElementById('sendMessage');
const chatMessages = document.getElementById('chatMessages');
const modelStatus = document.getElementById('modelStatus');

// Upload do modelo com progresso
modelFile.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('model', file);

    try {
        addLog(`Carregando modelo: ${file.name} (${formatBytes(file.size)})...`);
        
        const xhr = new XMLHttpRequest();
        
        // Progress tracking
        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const percentComplete = (e.loaded / e.total) * 100;
                addLog(`Upload: ${percentComplete.toFixed(1)}%`);
            }
        });
        
        xhr.addEventListener('load', () => {
            if (xhr.status === 200) {
                const result = JSON.parse(xhr.responseText);
                if (result.success) {
                    appState.modelLoaded = true;
                    appState.modelPath = result.path;
                    document.getElementById('modelInfo').textContent = `✓ ${result.filename} (${formatBytes(result.size)})`;
                    updateStatus('Modelo carregado', true);
                    enableChat();
                    checkTrainingReady();
                    addLog(`✓ Modelo carregado com sucesso`);
                } else {
                    throw new Error(result.error);
                }
            } else {
                throw new Error(`HTTP ${xhr.status}: ${xhr.statusText}`);
            }
        });
        
        xhr.addEventListener('error', () => {
            throw new Error('Erro de rede durante upload');
        });
        
        xhr.open('POST', '/upload_model');
        xhr.send(formData);
        
    } catch (error) {
        alert(`Erro ao carregar modelo: ${error.message}`);
        addLog(`✗ Erro: ${error.message}`);
    }
});

// Upload dos dados
dataFile.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('data', file);

    try {
        addLog(`Carregando dados: ${file.name}...`);
        const response = await fetch('/upload_data', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();
        if (result.success) {
            appState.dataLoaded = true;
            appState.dataPath = result.path;
            document.getElementById('dataInfo').textContent = `✓ ${result.filename} (${result.samples} amostras)`;
            checkTrainingReady();
            addLog(`✓ Dados carregados: ${result.samples} amostras`);
        } else {
            throw new Error(result.error);
        }
    } catch (error) {
        alert(`Erro ao carregar dados: ${error.message}`);
        addLog(`✗ Erro: ${error.message}`);
    }
});

// Iniciar treinamento
startTraining.addEventListener('click', async () => {
    if (!appState.modelLoaded || !appState.dataLoaded) return;

    const config = {
        data_path: appState.dataPath,
        epochs: parseInt(document.getElementById('epochs').value),
        batch_size: parseInt(document.getElementById('batchSize').value),
        learning_rate: parseFloat(document.getElementById('learningRate').value),
        lora_r: parseInt(document.getElementById('loraR').value)
    };

    try {
        addLog('Iniciando treinamento...');
        const response = await fetch('/start_training', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config)
        });

        const result = await response.json();
        if (result.success) {
            appState.trainingActive = true;
            startTraining.disabled = true;
            updateStatus('Treinamento em andamento...', true);
            addLog('✓ Treinamento iniciado');
        } else {
            throw new Error(result.error);
        }
    } catch (error) {
        alert(`Erro ao iniciar treinamento: ${error.message}`);
        addLog(`✗ Erro: ${error.message}`);
    }
});

// Salvar modelo
document.getElementById('executeSave').addEventListener('click', async () => {
    const savePath = document.getElementById('savePath').value || 'modelo_treinado.gguf';

    try {
        addLog(`Salvando modelo em: ${savePath}...`);
        const response = await fetch('/save_model', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ output_path: savePath })
        });

        const result = await response.json();
        if (result.success) {
            alert(`Modelo salvo em: ${result.path}`);
            addLog(`✓ Modelo salvo: ${result.path}`);
        } else {
            throw new Error(result.error);
        }
    } catch (error) {
        alert(`Erro ao salvar modelo: ${error.message}`);
        addLog(`✗ Erro: ${error.message}`);
    }
});

// Chat
sendMessage.addEventListener('click', sendChatMessage);
messageInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendChatMessage();
});

function sendChatMessage() {
    const message = messageInput.value.trim();
    if (!message) return;

    addMessage('user', message);
    messageInput.value = '';
    
    socket.emit('chat_message', { message });
}

// Socket.IO events
socket.on('chat_response', (data) => {
    if (data.error) {
        addMessage('system', `Erro: ${data.error}`);
    } else {
        addMessage('assistant', data.response);
    }
});

socket.on('training_status', (data) => {
    addLog(data.status);
});

socket.on('training_complete', (data) => {
    appState.trainingActive = false;
    startTraining.disabled = false;
    saveModel.disabled = false;
    document.getElementById('executeSave').disabled = false;
    updateStatus('Treinamento concluído', true);
    addLog('✓ Treinamento concluído');
    
    if (data.metrics) {
        document.getElementById('loss').textContent = data.metrics.train_loss?.toFixed(4) || '-';
    }
});

socket.on('training_error', (data) => {
    appState.trainingActive = false;
    startTraining.disabled = false;
    updateStatus('Erro no treinamento', false);
    addLog(`✗ Erro: ${data.error}`);
    alert(`Erro no treinamento: ${data.error}`);
});

// Funções auxiliares
function addMessage(type, text) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;
    messageDiv.innerHTML = `<p>${text}</p>`;
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addLog(text) {
    const logDiv = document.createElement('div');
    logDiv.className = 'log-item';
    logDiv.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
    document.getElementById('logs').appendChild(logDiv);
}

function updateStatus(text, active) {
    modelStatus.querySelector('span:last-child').textContent = text;
    modelStatus.className = active ? 'status-indicator active' : 'status-indicator';
}

function enableChat() {
    messageInput.disabled = false;
    sendMessage.disabled = false;
    chatMessages.innerHTML = '<div class="message system"><p>Modelo carregado! Você pode conversar agora.</p></div>';
}

function checkTrainingReady() {
    if (appState.modelLoaded && appState.dataLoaded) {
        startTraining.disabled = false;
    }
}

function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Drag and drop
['modelUpload', 'dataUpload'].forEach(id => {
    const zone = document.getElementById(id);
    const input = id === 'modelUpload' ? modelFile : dataFile;

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'var(--primary)';
    });

    zone.addEventListener('dragleave', () => {
        zone.style.borderColor = 'var(--border)';
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'var(--border)';
        const files = e.dataTransfer.files;
        if (files.length) {
            input.files = files;
            input.dispatchEvent(new Event('change'));
        }
    });
});
