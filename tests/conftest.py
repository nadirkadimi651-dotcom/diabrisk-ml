import sys
from pathlib import Path

# Permet de lancer `pytest` depuis la racine sans installer le paquet `src`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
