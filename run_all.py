from pathlib import Path
import subprocess, sys, os
os.chdir(Path(__file__).resolve().parent)
if not all(Path('data/'+x+'.csv').exists() for x in ('train','validation','test')):
    subprocess.run([sys.executable,'src/preparar_datos.py'],check=True)
subprocess.run([sys.executable,'src/experimentos.py'],check=True)
