from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

print("Starting embedding...")

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents="Hello world"
)

print("Done")
print(len(response.embeddings[0].values))