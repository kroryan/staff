#!/usr/bin/env python3
"""
Stable Diffusion Web Server for RISC-V
Servidor web completo para Stable Diffusion con selección de modelos y visualización
"""

from flask import Flask, request, send_file, render_template_string, jsonify
import subprocess
import os
import glob
import uuid
import time
from pathlib import Path
import threading
import json
import re

app = Flask(__name__)

# Configuración
MODELS_DIR = os.path.expanduser("~/sd-models")
OUTPUT_DIR = os.path.expanduser("~/sd-outputs")
SD_BIN = "sd"  # Ahora está instalado globalmente
TEMP_DIR = os.path.expanduser("~/sd-temp")

# Crear directorios si no existen
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Estado global para generación
generation_status = {
    "generating": False,
    "progress": "",
    "progress_percent": 0,
    "current_step": 0,
    "total_steps": 20,
    "current_image": None,
    "error": None,
    "estimated_time": "",
    "start_time": None,
    "elapsed_time": 0,
    "phase": "idle"  # idle, loading, preparing, sampling, saving, completed
}

def scan_models():
    """Escanea la carpeta de modelos y retorna lista de archivos .gguf"""
    if not os.path.exists(MODELS_DIR):
        return []
    
    models = []
    for model_file in glob.glob(os.path.join(MODELS_DIR, "*.gguf")):
        model_name = os.path.basename(model_file)
        model_size = os.path.getsize(model_file) / (1024 * 1024 * 1024)  # GB
        models.append({
            "name": model_name,
            "path": model_file,
            "size": f"{model_size:.2f} GB"
        })
    
    return sorted(models, key=lambda x: x['name'])

def get_image_history():
    """Obtiene las últimas 20 imágenes generadas"""
    if not os.path.exists(OUTPUT_DIR):
        return []
    
    images = []
    for img_file in glob.glob(os.path.join(OUTPUT_DIR, "*.png")):
        stat = os.stat(img_file)
        images.append({
            "filename": os.path.basename(img_file),
            "path": img_file,
            "timestamp": stat.st_mtime
        })
    
    # Ordenar por fecha, más reciente primero
    images.sort(key=lambda x: x['timestamp'], reverse=True)
    return images[:20]

def parse_progress(line, total_steps, start_time):
    """Extrae información de progreso de la salida de sd con mejor tracking"""
    global generation_status
    
    line_lower = line.lower()
    
    # SOLO buscar el patrón EXACTO de la barra de progreso de stable-diffusion.cpp
    # Formato correcto: "  |===>     | 5/20 - 2.5s/it"
    progress_bar_match = re.search(r'\s*\|[=>\s]+\|\s*(\d+)/(\d+)\s*-\s*([\d.]+)([si]t?/[si]t?)', line)
    
    if progress_bar_match:
        current = int(progress_bar_match.group(1))
        total = int(progress_bar_match.group(2))
        time_value = float(progress_bar_match.group(3))
        time_unit = progress_bar_match.group(4)
        
        # Solo actualizar si es un progreso válido de sampling (no tokenizer ni otros)
        if total <= 50 and total >= 1:  # Los steps de sampling suelen ser 1-50
            generation_status["current_step"] = current
            generation_status["total_steps"] = total
            generation_status["progress_percent"] = int((current / total) * 100)
            
            # Calcular tiempo estimado basado en el tiempo reportado
            time_per_step = time_value if "s/it" in time_unit else (1.0 / time_value if time_value > 0 else None)
            
            if time_per_step and current < total:
                remaining_steps = total - current
                estimated_remaining = remaining_steps * time_per_step
                
                if estimated_remaining > 60:
                    mins = int(estimated_remaining / 60)
                    secs = int(estimated_remaining % 60)
                    generation_status["estimated_time"] = f"~{mins}m {secs}s restantes"
                else:
                    generation_status["estimated_time"] = f"~{int(estimated_remaining)}s restantes"
            
            print(f"[REAL_PROGRESS] Sampling step: {current}/{total} ({generation_status['progress_percent']}%)")
            return True
    
    # Buscar porcentaje directo
    percent_match = re.search(r'(\d+)%', line)
    if percent_match:
        percent = int(percent_match.group(1))
        # Solo actualizar si es un progreso válido (no un mensaje de debug que casualemente tenga %)
        if 0 <= percent <= 100:
            generation_status["progress_percent"] = percent
            
            # Calcular tiempo estimado basado en porcentaje
            elapsed = time.time() - start_time
            if generation_status["progress_percent"] > 5:
                estimated_total = (elapsed / generation_status["progress_percent"]) * 100
                remaining = estimated_total - elapsed
                generation_status["estimated_time"] = f"~{int(remaining/60)}m {int(remaining%60)}s restantes"
            return True
    
    # Detectar fases específicas usando patrones más precisos
    if "[info]" in line_lower and any(phrase in line_lower for phrase in ["loading model", "loading checkpoint"]):
        if generation_status["progress_percent"] < 5:
            generation_status["progress_percent"] = 5
        generation_status["progress"] = "🔄 Cargando modelo..."
        generation_status["phase"] = "loading"
        return True
    elif "[info]" in line_lower and "get_learned_condition completed" in line_lower:
        if generation_status["progress_percent"] < 15:
            generation_status["progress_percent"] = 15
        generation_status["progress"] = "🏗️ Procesando condiciones..."
        generation_status["phase"] = "preparing"
        return True
    elif "[info]" in line_lower and "sampling using" in line_lower:
        if generation_status["progress_percent"] < 20:
            generation_status["progress_percent"] = 20
        generation_status["progress"] = "🎨 Iniciando sampling..."
        generation_status["phase"] = "sampling"
        return True
    elif "[info]" in line_lower and "generating image:" in line_lower:
        if generation_status["progress_percent"] < 25:
            generation_status["progress_percent"] = 25
        generation_status["progress"] = "🎨 Generando imagen..."
        generation_status["phase"] = "sampling"
        return True
    elif "[info]" in line_lower and any(phrase in line_lower for phrase in ["save image to", "saving"]):
        generation_status["progress_percent"] = 95
        generation_status["progress"] = "💾 Guardando imagen..."
        generation_status["phase"] = "saving"
        return True
    elif "[info]" in line_lower and any(phrase in line_lower for phrase in ["txt2img completed", "generation completed"]):
        generation_status["progress_percent"] = 100
        generation_status["progress"] = "✅ Proceso completado"
        generation_status["phase"] = "completed"
        return True
    
    return False

def generate_image_async(model_path, prompt, negative_prompt, steps, width, height, cfg_scale, seed, output_path):
    """Genera imagen en un thread separado con tracking mejorado"""
    global generation_status
    
    start_time = time.time()
    phase_times = {}
    last_step_time = start_time
    
    try:
        generation_status["generating"] = True
        generation_status["progress"] = "🚀 Iniciando generación..."
        generation_status["progress_percent"] = 0
        generation_status["current_step"] = 0
        generation_status["total_steps"] = steps
        generation_status["error"] = None
        generation_status["estimated_time"] = "Calculando..."
        generation_status["start_time"] = start_time
        generation_status["elapsed_time"] = 0
        generation_status["phase"] = "preparing"
        
        phase_times["start"] = start_time
        
        cmd = [
            SD_BIN,
            "-m", model_path,
            "-p", prompt,
            "-o", output_path,
            "--steps", str(steps),
            "-W", str(width),
            "-H", str(height),
            "--cfg-scale", str(cfg_scale),
            "-t", "4",
            "--sampling-method", "euler_a",
            "-v",  # verbose para más output
            "--color"  # forzar output coloreado que puede incluir más info
        ]
        
        if negative_prompt:
            cmd.extend(["-n", negative_prompt])
        
        if seed >= 0:
            cmd.extend(["-s", str(seed)])
        
        generation_status["progress"] = "🔄 Preparando comando..."
        generation_status["progress_percent"] = 1
        
        # Ejecutar comando con mejor captura de output
        print(f"[INFO] Ejecutando comando: {' '.join(cmd)}")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=0,  # Sin buffer para captura en tiempo real
            env=dict(os.environ, TERM='xterm-256color')  # Forzar terminal con colores
        )
        
        phase_times["process_started"] = time.time()
        step_times = []
        
        # Leer salida en tiempo real
        for line in process.stdout:
            line_clean = line.strip()
            if line_clean:
                current_time = time.time()
                
                # Debug: Solo mostrar líneas importantes (no todos los logs de debug)
                if not line_clean.startswith("[DEBUG]") or "sampling" in line_clean or "|" in line_clean:
                    print(f"[OUTPUT] {line_clean}")
                
                # Si parse_progress devuelve True, significa que encontró info útil
                progress_updated = parse_progress(line_clean, steps, start_time)
                
                # Si no se actualizó el progreso con parse_progress, actualizar el mensaje
                if not progress_updated:
                    generation_status["progress"] = line_clean
                    
                    # Si estamos en fase de sampling pero no tenemos progreso real, 
                    # simular progreso basado en tiempo
                    if generation_status["phase"] == "sampling" and generation_status["current_step"] == 0:
                        elapsed = current_time - start_time
                        # Estimar progreso basado en tiempo típico de sampling
                        # Asumiendo ~30 segundos por step promedio en RISC-V
                        estimated_progress = min(90, 25 + (elapsed / (steps * 30)) * 65)
                        if estimated_progress > generation_status["progress_percent"]:
                            generation_status["progress_percent"] = int(estimated_progress)
                            generation_status["estimated_time"] = f"~{int((100 - estimated_progress) * steps * 30 / 100 / 60)}m restantes (estimado)"
                else:
                    print(f"[PROGRESS_DETECTED] Step: {generation_status['current_step']}/{generation_status['total_steps']} ({generation_status['progress_percent']}%)")
                
                # Actualizar tiempo transcurrido
                generation_status["elapsed_time"] = current_time - start_time
                
                # Tracking específico por steps REALES (solo cuando hay barra de progreso)
                current_step = generation_status["current_step"]
                if (current_step > 0 and 
                    generation_status["total_steps"] <= 50 and  # Solo steps válidos de sampling
                    len(step_times) < current_step and
                    generation_status["phase"] == "sampling"):
                    
                    step_time = current_time - last_step_time
                    step_times.append(step_time)
                    last_step_time = current_time
                    
                    # Calcular tiempo promedio por step más preciso
                    if len(step_times) >= 2:  # Usar al menos 2 samples
                        avg_step_time = sum(step_times[-3:]) / min(3, len(step_times))  # Promedio de los últimos 3
                        remaining_steps = generation_status["total_steps"] - current_step
                        estimated_remaining = remaining_steps * avg_step_time
                        
                        # Formatear tiempo estimado
                        if estimated_remaining > 60:
                            mins = int(estimated_remaining / 60)
                            secs = int(estimated_remaining % 60)
                            generation_status["estimated_time"] = f"~{mins}m {secs}s restantes"
                        else:
                            generation_status["estimated_time"] = f"~{int(estimated_remaining)}s restantes"
                            
                        # Debug info para steps reales
                        print(f"[TIMING] Step {current_step}/{generation_status['total_steps']}, "
                              f"Avg: {avg_step_time:.1f}s/step, ETA: {estimated_remaining:.0f}s")
        
        process.wait()
        
        end_time = time.time()
        total_elapsed = end_time - start_time
        
        if process.returncode == 0:
            generation_status["progress"] = "✅ Generación completada exitosamente!"
            generation_status["progress_percent"] = 100
            generation_status["current_image"] = os.path.basename(output_path)
            generation_status["phase"] = "completed"
            generation_status["elapsed_time"] = total_elapsed
            
            # Tiempo total formateado
            if total_elapsed > 60:
                mins = int(total_elapsed / 60)
                secs = int(total_elapsed % 60)
                generation_status["estimated_time"] = f"✅ Completado en {mins}m {secs}s"
            else:
                generation_status["estimated_time"] = f"✅ Completado en {int(total_elapsed)}s"
                
            # Log de tiempos para debugging
            phase_times["completed"] = end_time
            print(f"[INFO] Generación completada exitosamente en {total_elapsed:.1f}s")
            if step_times:
                avg_step = sum(step_times) / len(step_times)
                print(f"[INFO] Steps procesados: {len(step_times)}, Tiempo promedio por step: {avg_step:.2f}s")
                print(f"[INFO] Tiempo más rápido: {min(step_times):.2f}s, Tiempo más lento: {max(step_times):.2f}s")
        else:
            generation_status["error"] = "❌ Error durante la generación del proceso"
            generation_status["estimated_time"] = ""
            generation_status["phase"] = "error"
            print(f"[ERROR] Proceso terminó con código: {process.returncode}")
            
    except Exception as e:
        generation_status["error"] = f"❌ Error: {str(e)}"
        generation_status["estimated_time"] = ""
        print(f"[ERROR] Exception en generación: {e}")
    finally:
        generation_status["generating"] = False

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>🎨 Stable Diffusion Server - VisionFive 2</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎨</text></svg>">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 30px;
        }
        h1 {
            color: #333;
            margin-bottom: 10px;
            font-size: 2em;
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .logo {
            font-size: 1.2em;
        }
        .subtitle {
            color: #666;
            margin-bottom: 30px;
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            font-weight: 600;
            margin-bottom: 8px;
            color: #333;
        }
        input[type="text"], textarea, select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        input[type="text"]:focus, textarea:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }
        textarea {
            resize: vertical;
            min-height: 80px;
        }
        .row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }
        .number-input {
            width: 100%;
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
        }
        button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-top: 10px;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        .status {
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            font-weight: 500;
        }
        .status.generating {
            background: #fff3cd;
            color: #856404;
            border: 2px solid #ffeeba;
        }
        .status.success {
            background: #d4edda;
            color: #155724;
            border: 2px solid #c3e6cb;
        }
        .status.error {
            background: #f8d7da;
            color: #721c24;
            border: 2px solid #f5c6cb;
        }
        .progress-container {
            margin-top: 15px;
            background: #f0f0f0;
            border-radius: 10px;
            overflow: hidden;
            height: 30px;
            position: relative;
        }
        .progress-bar {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 600;
            font-size: 14px;
        }
        .progress-text {
            position: absolute;
            width: 100%;
            text-align: center;
            line-height: 30px;
            font-weight: 600;
            color: #333;
            z-index: 1;
        }
        .step-info {
            margin-top: 10px;
            font-size: 14px;
            color: #666;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .debug-info {
            margin-top: 10px;
            padding: 10px;
            background: #f8f9fa;
            border-radius: 5px;
            font-family: monospace;
            font-size: 12px;
            color: #666;
            max-height: 100px;
            overflow-y: auto;
        }
        .image-display {
            margin-top: 30px;
            text-align: center;
        }
        .image-display img {
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        .image-actions {
            margin-top: 15px;
            display: flex;
            gap: 10px;
            justify-content: center;
        }
        .image-actions a {
            padding: 10px 20px;
            background: #28a745;
            color: white;
            text-decoration: none;
            border-radius: 8px;
            font-weight: 600;
        }
        .history {
            margin-top: 40px;
            padding-top: 30px;
            border-top: 2px solid #e0e0e0;
        }
        .history h2 {
            margin-bottom: 20px;
            color: #333;
        }
        .history-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 15px;
        }
        .history-item {
            position: relative;
            cursor: pointer;
            border-radius: 10px;
            overflow: hidden;
            transition: transform 0.2s;
        }
        .history-item:hover {
            transform: scale(1.05);
        }
        .history-item img {
            width: 100%;
            height: 150px;
            object-fit: cover;
            display: block;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .info-box {
            background: #e7f3ff;
            border-left: 4px solid #2196F3;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .model-info {
            color: #666;
            font-size: 0.9em;
            margin-top: 5px;
        }
        small {
            color: #888;
            font-size: 0.85em;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1><span class="logo">🎨</span> Stable Diffusion Server</h1>
        <p class="subtitle">Generación de imágenes en VisionFive 2 RISC-V</p>
        
        <div class="info-box">
            ℹ️ <strong>Importante:</strong> La generación puede tomar 10-30 minutos dependiendo de los pasos configurados.
        </div>
        
        <form id="generateForm">
            <div class="form-group">
                <label>🎯 Modelo:</label>
                <select name="model" id="modelSelect" required>
                    <option value="">Selecciona un modelo...</option>
                    {% for model in models %}
                    <option value="{{ model.path }}">{{ model.name }} ({{ model.size }})</option>
                    {% endfor %}
                </select>
                <div class="model-info" id="modelInfo"></div>
            </div>
            
            <div class="form-group">
                <label>💭 Prompt (Descripción de la imagen):</label>
                <textarea name="prompt" required placeholder="a beautiful landscape, mountains, sunset, highly detailed, 4k..."></textarea>
            </div>
            
            <div class="form-group">
                <label>🚫 Negative Prompt (Opcional):</label>
                <textarea name="negative_prompt" placeholder="low quality, blurry, distorted, ugly, watermark..."></textarea>
            </div>
            
            <div class="row">
                <div class="form-group">
                    <label>⚡ Pasos (Steps):</label>
                    <input type="number" name="steps" value="20" min="1" max="50" class="number-input">
                    <small>Más pasos = mejor calidad pero más lento</small>
                </div>
                
                <div class="form-group">
                    <label>↔️ Ancho:</label>
                    <input type="number" name="width" value="512" min="256" max="1024" step="64" class="number-input">
                </div>
                
                <div class="form-group">
                    <label>↕️ Alto:</label>
                    <input type="number" name="height" value="512" min="256" max="1024" step="64" class="number-input">
                </div>
                
                <div class="form-group">
                    <label>🎚️ CFG Scale:</label>
                    <input type="number" name="cfg_scale" value="7.0" min="1" max="20" step="0.5" class="number-input">
                </div>
                
                <div class="form-group">
                    <label>🎲 Seed:</label>
                    <input type="number" name="seed" value="-1" class="number-input">
                    <small>-1 = aleatorio</small>
                </div>
            </div>
            
            <button type="submit" id="generateBtn">🚀 Generar Imagen</button>
        </form>
        
        <div id="status" style="display: none;"></div>
        
        <div id="imageDisplay" class="image-display" style="display: none;">
            <img id="generatedImage" src="" alt="Generated image">
            <div class="image-actions">
                <a id="downloadLink" href="" download>💾 Descargar Imagen</a>
            </div>
        </div>
        
        <div class="history">
            <h2>📁 Historial de Imágenes</h2>
            <div class="history-grid" id="historyGrid">
                {% for img in history %}
                <div class="history-item" onclick="showImage('/output/{{ img.filename }}')">
                    <img src="/output/{{ img.filename }}" alt="Generated">
                </div>
                {% endfor %}
            </div>
        </div>
    </div>
    
    <script>
        let checkInterval = null;
        
        document.getElementById('generateForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = new FormData(e.target);
            const data = Object.fromEntries(formData);
            
            document.getElementById('generateBtn').disabled = true;
            document.getElementById('imageDisplay').style.display = 'none';
            
            try {
                const response = await fetch('/generate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.success) {
                    startStatusCheck();
                } else {
                    showStatus('error', result.error || 'Error al iniciar generación');
                    document.getElementById('generateBtn').disabled = false;
                }
            } catch (error) {
                showStatus('error', 'Error: ' + error.message);
                document.getElementById('generateBtn').disabled = false;
            }
        });
        
        function startStatusCheck() {
            checkInterval = setInterval(checkStatus, 800);  // Cada 800ms para más fluidez
            checkStatus();
        }
        
        async function checkStatus() {
            try {
                const response = await fetch('/status');
                const status = await response.json();
                
                if (status.generating) {
                    showProgressStatus(status);
                } else if (status.error) {
                    showStatus('error', '❌ ' + status.error);
                    clearInterval(checkInterval);
                    document.getElementById('generateBtn').disabled = false;
                } else if (status.current_image) {
                    showStatus('success', '✅ ¡Imagen generada exitosamente!');
                    showGeneratedImage(status.current_image);
                    clearInterval(checkInterval);
                    document.getElementById('generateBtn').disabled = false;
                    loadHistory();
                }
            } catch (error) {
                console.error('Error checking status:', error);
            }
        }
        
        function showProgressStatus(status) {
            const statusDiv = document.getElementById('status');
            statusDiv.className = 'status generating';
            statusDiv.style.display = 'block';
            
            const percent = status.progress_percent || 0;
            const current_step = status.current_step || 0;
            const total_steps = status.total_steps || 20;
            
            // Información detallada del step
            let stepInfo = 'Iniciando...';
            let stepProgress = '';
            
            if (current_step > 0) {
                stepInfo = `Paso ${current_step} de ${total_steps}`;
                const stepPercent = ((current_step / total_steps) * 100).toFixed(1);
                stepProgress = ` (${stepPercent}% de steps)`;
            } else if (percent > 0) {
                stepInfo = 'Preparando...';
            }
            
            // Color de la barra basado en progreso
            let barColor = 'linear-gradient(90deg, #667eea 0%, #764ba2 100%)';
            if (percent >= 80) {
                barColor = 'linear-gradient(90deg, #28a745 0%, #20c997 100%)';
            } else if (percent >= 50) {
                barColor = 'linear-gradient(90deg, #ffc107 0%, #fd7e14 100%)';
            }
            
            // Calcular tiempo transcurrido para mostrar
            const elapsed = status.elapsed_time || 0;
            let elapsedText = '';
            if (elapsed > 0) {
                if (elapsed >= 60) {
                    const mins = Math.floor(elapsed / 60);
                    const secs = Math.floor(elapsed % 60);
                    elapsedText = `⏱️ ${mins}m ${secs}s transcurridos`;
                } else {
                    elapsedText = `⏱️ ${Math.floor(elapsed)}s transcurridos`;
                }
            }
            
            // Determinar fase actual
            const phase = status.phase || 'unknown';
            let phaseIcon = '⏳';
            switch(phase) {
                case 'loading': phaseIcon = '🔄'; break;
                case 'preparing': phaseIcon = '🏗️'; break;
                case 'sampling': phaseIcon = '🎨'; break;
                case 'saving': phaseIcon = '💾'; break;
                case 'completed': phaseIcon = '✅'; break;
            }
            
            statusDiv.innerHTML = `
                <div><strong>${phaseIcon} Generando imagen...</strong></div>
                <div class="progress-container">
                    <div class="progress-text">${percent}%</div>
                    <div class="progress-bar" style="width: ${percent}%; background: ${barColor}"></div>
                </div>
                <div class="step-info">
                    <span><strong>${stepInfo}</strong>${stepProgress}</span>
                    <span style="color: #666; font-weight: bold;">${status.estimated_time || '⏱️ Calculando tiempo...'}</span>
                </div>
                ${elapsedText ? `<div style="text-align: center; font-size: 12px; color: #888; margin-top: 5px;">${elapsedText}</div>` : ''}
                <div class="debug-info" style="max-height: 60px; font-size: 11px;">
                    <strong>Estado actual:</strong> ${status.progress || 'Procesando...'}
                    ${phase !== 'unknown' ? ` | <strong>Fase:</strong> ${phase}` : ''}
                </div>
            `;
        }
        
        function showStatus(type, message) {
            const statusDiv = document.getElementById('status');
            statusDiv.className = 'status ' + type;
            statusDiv.innerHTML = message;
            statusDiv.style.display = 'block';
        }
        
        function showGeneratedImage(filename) {
            const imgPath = '/output/' + filename;
            document.getElementById('generatedImage').src = imgPath;
            document.getElementById('downloadLink').href = imgPath;
            document.getElementById('downloadLink').download = filename;
            document.getElementById('imageDisplay').style.display = 'block';
        }
        
        function showImage(path) {
            document.getElementById('generatedImage').src = path;
            document.getElementById('downloadLink').href = path;
            document.getElementById('imageDisplay').style.display = 'block';
            document.getElementById('imageDisplay').scrollIntoView({ behavior: 'smooth' });
        }
        
        async function loadHistory() {
            try {
                const response = await fetch('/history');
                const history = await response.json();
                
                const grid = document.getElementById('historyGrid');
                grid.innerHTML = history.map(img => `
                    <div class="history-item" onclick="showImage('/output/${img.filename}')">
                        <img src="/output/${img.filename}" alt="Generated">
                    </div>
                `).join('');
            } catch (error) {
                console.error('Error loading history:', error);
            }
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    models = scan_models()
    history = get_image_history()
    return render_template_string(HTML_TEMPLATE, models=models, history=history)

@app.route('/generate', methods=['POST'])
def generate():
    global generation_status
    
    if generation_status["generating"]:
        return jsonify({"success": False, "error": "Ya hay una generación en progreso"})
    
    try:
        data = request.json
        
        model_path = data.get('model')
        prompt = data.get('prompt')
        negative_prompt = data.get('negative_prompt', '')
        steps = int(data.get('steps', 20))
        width = int(data.get('width', 512))
        height = int(data.get('height', 512))
        cfg_scale = float(data.get('cfg_scale', 7.0))
        seed = int(data.get('seed', -1))
        
        if not model_path or not prompt:
            return jsonify({"success": False, "error": "Modelo y prompt son requeridos"})
        
        # Generar nombre único para la imagen
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        image_id = str(uuid.uuid4())[:8]
        output_filename = f"sd_{timestamp}_{image_id}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        # Resetear estado
        generation_status = {
            "generating": False,
            "progress": "",
            "progress_percent": 0,
            "current_step": 0,
            "total_steps": steps,
            "current_image": None,
            "error": None,
            "estimated_time": "",
            "start_time": None,
            "elapsed_time": 0,
            "phase": "idle"
        }
        
        # Iniciar generación en thread separado
        thread = threading.Thread(
            target=generate_image_async,
            args=(model_path, prompt, negative_prompt, steps, width, height, cfg_scale, seed, output_path)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({"success": True, "message": "Generación iniciada"})
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/status')
def status():
    return jsonify(generation_status)

@app.route('/history')
def history():
    return jsonify(get_image_history())

@app.route('/output/<filename>')
def output_file(filename):
    return send_file(os.path.join(OUTPUT_DIR, filename))

@app.route('/models')
def models():
    return jsonify(scan_models())

if __name__ == '__main__':
    print("=" * 60)
    print("🎨 Stable Diffusion Web Server")
    print("=" * 60)
    print(f"📁 Carpeta de modelos: {MODELS_DIR}")
    print(f"📁 Carpeta de salida: {OUTPUT_DIR}")
    print(f"🔍 Modelos encontrados: {len(scan_models())}")
    print("=" * 60)
    print("🌐 Servidor iniciado en http://0.0.0.0:8082")
    print("   Accede desde tu red local usando la IP de tu VisionFive 2")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=8082, debug=False, threaded=True)
