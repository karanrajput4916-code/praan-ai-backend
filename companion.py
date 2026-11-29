import os, io, edge_tts 
from google import genai 
from google.genai import types 
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY")) 
chat_history = [] 
SYSTEM_PROMPT = "You are Praan, Karan's warm, witty personal AI voice friend. Reply naturally in Marathi, Hindi, or English matching the user's language. Keep answers very short (1-2 spoken sentences max, no asterisks or markdown)." 
MODELS = [m.name.replace("models/","") for m in client.models.list() if "flash" in m.name and "image" not in m.name and "audio" not in m.name][:3] or ["gemini-2.5-flash","gemini-2.0-flash"] 
def detect_voice(t): 
    for c in t: 
        if '\u0900' <= c <= '\u097F': 
            return 'mr-IN-AarohiNeural' if any(w in t for w in ['???','???','??','????','?????','???','????','??','??','???']) else 'hi-IN-SwaraNeural' 
    return 'en-IN-NeerjaNeural' 

async def chat_and_speak(user_text: str) -> dict:
    global chat_history
    chat_history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
    if len(chat_history) > 8:
        chat_history = chat_history[-8:]
    reply = None
    for m in MODELS:
        try:
            res = client.models.generate_content(model=m, contents=chat_history, config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.7, max_output_tokens=150))
            if res.text:
                reply = res.text.strip().replace("*", "")
                break
        except Exception:
            continue
    if not reply:
        reply = "थोडा नेटवर्क प्रॉब्लेम आला, पुन्हा बोल ना!"
    chat_history.append(types.Content(role="model", parts=[types.Part.from_text(text=reply)]))
    try:
        communicate = edge_tts.Communicate(reply, detect_voice(reply))
        audio_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buf.write(chunk["data"])
        audio_bytes = audio_buf.getvalue()
    except Exception:
        audio_bytes = b""
    return {"reply": reply, "audio_bytes": audio_bytes}
