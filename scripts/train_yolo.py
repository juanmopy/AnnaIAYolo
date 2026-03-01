"""
Script de entrenamiento YOLOv8 con logging detallado para diagnóstico
Autor: Sistema de diagnóstico
Fecha: 2025-10-24

Uso:
    python train_yolo_debug.py <dataset_yaml> [model_path]
    
Ejemplo:
    python train_yolo_debug.py /path/to/dataset.yaml yolov8x.pt
    
Nota: 
    - dataset_yaml debe contener las rutas a train/val y nombres de clases
    - Todos los parámetros de entrenamiento están hardcodeados para diagnóstico
"""

import os
import sys
import time
import yaml
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ============================================================================
# CONFIGURACIÓN HARDCODEADA PARA DIAGNÓSTICO
# ============================================================================

DEFAULT_MODEL = '/data_HPC02/anna_ia/Codigo/models/yolo/yolov8n.pt'  # Modelo nano para pruebas rápidas

# Parámetros de entrenamiento optimizados para diagnóstico rápido
TRAINING_PARAMS = {
    'epochs': 1,           # Solo 1 epoch para prueba
    'imgsz': 320,          # Imagen pequeña
    'batch': 1,            # Batch mínimo
    'workers': 0,          # Sin multiprocessing
    'device': 'cpu',       # CPU
    'val': False,          # ⚠️ SIN validación (más rápido)
    'plots': False,        # Sin gráficos
    'save': True,          # Guardar modelo
    'save_period': -1,     # No guardar checkpoints intermedios
    'cache': False,        # No cachear imágenes en RAM
    'verbose': True,       # Verbose
    'patience': 0,         # Sin early stopping
    'amp': False,          # Sin AMP en CPU
}

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================

def log(message, level="INFO"):
    """Imprime mensaje con timestamp"""
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] [{level}] {message}", flush=True)

def log_separator():
    """Imprime separador visual"""
    print("=" * 80, flush=True)

def print_usage():
    """Imprime instrucciones de uso"""
    print("Uso: python train_yolo_debug.py <dataset_yaml> [model_path]")
    print("")
    print("Argumentos:")
    print("  dataset_yaml   Ruta al archivo dataset.yaml con rutas de imágenes (requerido)")
    print("  model_path     Ruta al modelo YOLO (opcional, default: yolov8n.pt)")
    print("")
    print("Ejemplo:")
    print("  python train_yolo_debug.py /data/yolo_dataset/dataset.yaml yolov8n.pt")

# ============================================================================
# CALLBACKS PARA MONITOREO DETALLADO (SIMPLIFICADOS)
# ============================================================================

# Variables globales para tracking
start_time = None
last_log_time = None
batch_count = 0  # ✅ CAMBIADO: de batch_times = [] a batch_count = 0

def on_pretrain_routine_start(trainer):
    """Callback: Antes de iniciar rutinas pre-entrenamiento"""
    global start_time, last_log_time
    start_time = time.time()
    last_log_time = time.time()
    log("🔧 Iniciando rutinas pre-entrenamiento", "DEBUG")

def on_pretrain_routine_end(trainer):
    """Callback: Después de rutinas pre-entrenamiento"""
    elapsed = time.time() - start_time
    log(f"✅ Rutinas pre-entrenamiento completadas en {elapsed:.2f}s", "DEBUG")

def on_train_start(trainer):
    """Callback: Al iniciar entrenamiento"""
    log("🚀 ENTRENAMIENTO INICIADO", "INFO")
    log(f"   - Epochs: {trainer.epochs}", "INFO")
    log(f"   - Batch size: {trainer.batch_size}", "INFO")
    log(f"   - Image size: {trainer.args.imgsz}", "INFO")
    log(f"   - Device: {trainer.device}", "INFO")
    log(f"   - Workers: {trainer.args.workers}", "INFO")
    log(f"   - Total batches: {trainer.nb if hasattr(trainer, 'nb') else 'N/A'}", "INFO")
    log_separator()

def on_train_epoch_start(trainer):
    """Callback: Al iniciar cada epoch"""
    global last_log_time, batch_count  # ✅ CAMBIADO: agregado batch_count
    last_log_time = time.time()
    batch_count = 0  # ✅ CAMBIADO: resetear contador
    log(f"📍 EPOCH {trainer.epoch + 1}/{trainer.epochs} - INICIANDO", "INFO")

# ❌ ELIMINADO: on_train_batch_start (causaba el error)

def on_train_batch_end(trainer):
    """Callback: Al terminar cada batch"""
    global batch_count, last_log_time  # ✅ CAMBIADO: de batch_times a batch_count
    
    batch_count += 1  # ✅ NUEVO: incrementar contador
    
    # Log primer batch
    if batch_count == 1:  # ✅ CAMBIADO: de trainer.batch_idx a batch_count
        batch_time = time.time() - last_log_time
        log(f"   ✅ Primer batch completado en {batch_time:.2f}s", "DEBUG")
        last_log_time = time.time()
    
    # Log cada 100 batches  # ✅ CAMBIADO: de 10 a 100
    elif batch_count % 100 == 0:  # ✅ CAMBIADO: de trainer.batch_idx a batch_count
        batch_time = time.time() - last_log_time
        avg_time = batch_time / 100  # ✅ NUEVO: tiempo promedio
        log(f"   📦 Batch {batch_count} completado (avg: {avg_time:.2f}s/batch)", "DEBUG")
        last_log_time = time.time()

def on_train_epoch_end(trainer):
    """Callback: Al terminar cada epoch"""
    epoch_time = time.time() - last_log_time
    log(f"✅ EPOCH {trainer.epoch + 1} COMPLETADO en {epoch_time:.2f}s", "INFO")
    
    # Mostrar métricas si están disponibles
    if hasattr(trainer, 'metrics'):
        log(f"   📊 Métricas: {trainer.metrics}", "INFO")
    
    log_separator()

# ❌ ELIMINADO: on_val_start
# ❌ ELIMINADO: on_val_end
# ❌ ELIMINADO: on_fit_epoch_end
# ❌ ELIMINADO: on_model_save

def on_train_end(trainer):
    """Callback: Al terminar entrenamiento"""
    total_time = time.time() - start_time
    log_separator()
    log("🎉 ENTRENAMIENTO COMPLETADO", "INFO")
    log(f"   ⏱️  Tiempo total: {total_time:.2f}s ({total_time/60:.2f} min)", "INFO")
    # ❌ ELIMINADO: cálculo de avg_batch_time con batch_times
    log(f"   📁 Resultados guardados en: {trainer.save_dir}", "INFO")
    log_separator()

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal de entrenamiento"""
    
    # Parsear argumentos
    if len(sys.argv) < 2:
        log("❌ ERROR: Falta el archivo dataset.yaml", "ERROR")
        print_usage()
        return 1
    
    # El primer argumento es el dataset.yaml (con rutas de imágenes/labels)
    dataset_yaml = sys.argv[1]
    model_path = "/data_HPC02/anna_ia/Codigo/models/yolo/yolov8n.pt"
    
    log_separator()
    log("🔬 SCRIPT DE DIAGNÓSTICO YOLOV8", "INFO")
    log("   Parámetros hardcodeados para prueba rápida", "INFO")
    log_separator()
    
    # Verificar archivos necesarios
    log("📋 Verificando archivos...", "INFO")
    
    if not os.path.exists(dataset_yaml):
        log(f"❌ ERROR: No se encuentra {dataset_yaml}", "ERROR")
        log(f"   Ruta absoluta buscada: {os.path.abspath(dataset_yaml)}", "ERROR")
        return 1
    log(f"   ✅ {dataset_yaml} encontrado", "INFO")
    
    if not os.path.exists(model_path):
        log(f"⚠️  {model_path} no encontrado, se descargará automáticamente", "WARN")
    else:
        log(f"   ✅ {model_path} encontrado", "INFO")
    
    # Leer configuración del dataset
    log("📖 Leyendo configuración del dataset...", "INFO")
    try:
        with open(dataset_yaml, 'r') as f:
            config = yaml.safe_load(f)
        log(f"   ✅ Configuración cargada", "INFO")
        log(f"   📊 Dataset path: {config.get('path', 'N/A')}", "INFO")
        log(f"   📊 Train: {config.get('train', 'N/A')}", "INFO")
        log(f"   📊 Val: {config.get('val', 'N/A')}", "INFO")
        log(f"   📊 Classes: {len(config.get('names', []))}", "INFO")
        if 'names' in config:
            log(f"   📊 Class names: {config['names']}", "INFO")
    except Exception as e:
        log(f"❌ ERROR al leer configuración: {e}", "ERROR")
        return 1
    
    log_separator()
    
    # Cargar modelo
    log("🤖 Cargando modelo YOLOv8...", "INFO")
    try:
        model_load_start = time.time()
        model = YOLO(model_path)
        model_load_time = time.time() - model_load_start
        log(f"   ✅ Modelo cargado en {model_load_time:.2f}s", "INFO")
    except Exception as e:
        log(f"❌ ERROR al cargar modelo: {e}", "ERROR")
        return 1
    
    # Registrar callbacks (solo los que funcionan)  # ✅ CAMBIADO: comentario actualizado
    log("📡 Registrando callbacks de monitoreo...", "INFO")
    model.add_callback("on_pretrain_routine_start", on_pretrain_routine_start)
    model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    # ❌ ELIMINADO: on_train_batch_start
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    # ❌ ELIMINADO: on_val_start, on_val_end, on_fit_epoch_end, on_model_save
    model.add_callback("on_train_end", on_train_end)
    log("   ✅ Callbacks registrados", "INFO")
    
    log_separator()
    
    # Mostrar configuración de entrenamiento
    log("⚙️  CONFIGURACIÓN DE ENTRENAMIENTO (HARDCODEADA):", "INFO")
    for key, value in TRAINING_PARAMS.items():
        log(f"   • {key}: {value}", "INFO")
    
    log_separator()
    
    # Preparar configuración final
    training_config = TRAINING_PARAMS.copy()
    training_config['data'] = dataset_yaml
    
    # Iniciar entrenamiento
    log("🏋️  INICIANDO ENTRENAMIENTO...", "INFO")
    log("   ⏳ Monitoreando cada paso del proceso...", "INFO")
    log_separator()
    
    try:
        results = model.train(**training_config)
        log_separator()
        log("✅ Script completado exitosamente", "INFO")
        log_separator()
        return 0
        
    except KeyboardInterrupt:
        log_separator()
        log("⚠️  Entrenamiento interrumpido por usuario", "WARN")
        log_separator()
        return 130
        
    except Exception as e:
        log_separator()
        log(f"❌ ERROR durante entrenamiento: {e}", "ERROR")
        log(f"   Tipo: {type(e).__name__}", "ERROR")
        import traceback
        log(f"   Traceback:\n{traceback.format_exc()}", "ERROR")
        log_separator()
        return 1

# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)