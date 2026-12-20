"""Download the default small model and convert it for Diaphane.

Usage:
    python tools/setup_model.py

Creates:
    models/tokenizer.model   the original SentencePiece tokenizer
    models/tokenizer.bin     the tokenizer in Diaphane's format
    models/stories15M.bin    the model in Diaphane's format
"""

import os
import subprocess
import sys
import urllib.request

HF_MODEL = "nickypro/tinyllama-15M"
TOKENIZER_URL = ("https://raw.githubusercontent.com/karpathy/llama2.c/"
                 "master/tokenizer.model")

here = os.path.dirname(os.path.abspath(__file__))
models = os.path.join(os.path.dirname(here), "models")


def run(script, *args):
    subprocess.run([sys.executable, os.path.join(here, script), *args], check=True)


def main():
    os.makedirs(models, exist_ok=True)
    sp_path = os.path.join(models, "tokenizer.model")
    if not os.path.exists(sp_path):
        print("downloading tokenizer.model ...")
        urllib.request.urlretrieve(TOKENIZER_URL, sp_path)
    run("export_tokenizer.py", sp_path, os.path.join(models, "tokenizer.bin"))
    run("export_model.py", HF_MODEL, os.path.join(models, "stories15M.bin"))
    print("done. Try:  build/diaphane -m models/stories15M.bin -t models/tokenizer.bin")


if __name__ == "__main__":
    main()
