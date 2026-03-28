import whisper

model = whisper.load_model("small")
print("Whisper loaded successfully 🚀")
result = model.transcribe("sample.wav")
print(result["text"])