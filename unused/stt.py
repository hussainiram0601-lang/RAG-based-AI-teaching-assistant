import whisper
import json
model = whisper.load_model("large_v2")
Result = model.transcribe(audio ="audio_name" ,
                          language = "hi",
                          task= 'translate',
                          word_timestamps=False)
chunks= []
for segment in Result["segments"]:
    chunks.append({'start':segment['start'] ,
                   'end':segment['end'] ,
                   'text':segment['text'] ,})
print(chunks)
with open("output.json","w") as f:
    json.dump(chunks , f)