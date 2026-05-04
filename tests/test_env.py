from dotenv import load_dotenv
import os

load_dotenv()

print("Google Key:", os.getenv("GOOGLE_MAPS_API_KEY"))
print("Groq Key:", os.getenv("GROQ_API_KEY"))
