"""Run the Together CLI (tg) with the key from a .env file, never printed.

  python tg.py models public --product dedicated --search gemma
"""
import os
import subprocess
import sys

from together_client import api_key

env = dict(os.environ, TOGETHER_API_KEY=api_key(), PYTHONIOENCODING="utf-8")
sys.exit(subprocess.call(["tg", *sys.argv[1:]], env=env))
