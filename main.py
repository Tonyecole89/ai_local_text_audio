# Projet Audio et Texte : je pars d'une question parlée, je la transcris en texte,
# j'y réponds avec un LLM, puis je relis la réponse à voix haute (STT => LLM => TTS).

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import soundfile as sf
from transformers import pipeline
from transformers.utils import logging

logging.set_verbosity_error()  # sinon la console est noyée sous les warnings

# Speech-to-Text : je passe de l'audio au texte avec Whisper.
# Je lis le fichier d'entrée sample.mp3 (le sujet demande que la transcription parte d'un fichier).
stt = pipeline("automatic-speech-recognition", model="openai/whisper-small")
son, freq = sf.read("sample.mp3", dtype="float32")
question = stt({"raw": son, "sampling_rate": freq})["text"].strip()
print("Question transcrite :", question)

# le LLM lit la question transcrite et me rédige une réponse.
# La sortie est une structure imbriquée, je vais juste y chercher le texte de la réponse.
llm = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
reponse = llm([{"role": "user", "content": question}], max_new_tokens=500)[0]["generated_text"][-1]["content"].strip()
print("Réponse du LLM :", reponse)

# Text-to-Speech : je transforme la réponse écrite en audio et je l'enregistre.
tts = pipeline("text-to-speech", model="facebook/mms-tts-eng")
out = tts(reponse)
sf.write("output.mp3", out["audio"].squeeze(), out["sampling_rate"])
print("Audio généré : output.mp3")
