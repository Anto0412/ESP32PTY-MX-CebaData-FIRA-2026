#!/usr/bin/env python
"""
AGROCEBADA - EJECUTOR CLI DE LIMPIEZA DE DATOS
Interfaz de línea de comandos para ejecutar el pipeline de procesamiento geoespacial.
"""
import sys
import os

# Agregar la raíz del proyecto al path de Python
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.pipeline import run_master_geodata_pipeline

def main():
    print("[CLI] Iniciando la ejecución del pipeline de procesamiento AgroCebada...")
    df, audit = run_master_geodata_pipeline()
    print(f"[CLI] ¡Procesamiento completado con éxito! Total de registros: {len(df)}")

if __name__ == "__main__":
    main()
