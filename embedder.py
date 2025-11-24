import json
import os
from pathlib import Path
from typing import List, Dict, Any

# ==========================================
# 2. EMBEDDINGS - SKAPA VEKTORER
# ==========================================
#
# Nu har vi chunks (textbitar). För att kunna söka i dem "semantiskt"
# (betydelsebaserat) måste vi konvertera texten till tal (vektorer).
#
# Detta görs med en "Embedding Model" (t.ex. OpenAI text-embedding-3-small 
# eller en modell från Berget / HuggingFace).
#
# Uppgift:
# 1. Läs in chunks från data/chunks/chunks.jsonl
# 2. För varje chunk:
#    - Ta texten
#    - Skicka till ett API (OpenAI eller Berget) för att få en embedding (lista med floats)
#    - Spara text + embedding + metadata i en CSV-fil
#
# Varför CSV här? För att det är enkelt att inspektera för oss människor.
# I en riktig produktionsmiljö skulle vi skicka detta direkt till en Vektordatabas (Vector DB).

CHUNKS_FILE = Path("data/chunks/chunks.jsonl")
OUTPUT_CSV = Path("data/riksbank.se.csv")

# Exempel på API-konfiguration (använd .env för riktiga nycklar!)
# API_KEY = os.getenv("OPENAI_API_KEY") 
# EMBEDDING_MODEL = "text-embedding-3-small"

class Embedder:
    def __init__(self):
        # TODO: Initiera klient för API (t.ex. OpenAIClient eller requests session)
        pass

    def get_embedding(self, text: str) -> List[float]:
        """
        Anropar API för att få en embedding-vektor för given text.
        """
        # TODO:
        # 1. Hantera eventuella API-fel (try/except)
        # 2. Hantera rate limits (kanske en time.sleep(0.1)?)
        # 3. Returnera listan med floats
        raise NotImplementedError("Implementera API-anropet här!")

def main():
    print("Startar embedding-processen...")

    # Steg 1: Kontrollera att chunks.jsonl finns
    if not CHUNKS_FILE.exists():
        print(f"Filen {CHUNKS_FILE} saknas! Skapa den först.")
        return

    # Steg 2: Läs in alla chunks
    # chunks = []
    # with open(CHUNKS_FILE, "r") as f: ...
    
    # Steg 3: Loopa och skapa embeddings
    # Tänk på Idempotens!
    # Innan ni anropar API:et, kontrollera om denna chunk redan har en embedding 
    # (om ni kör skriptet flera gånger).
    # Tips: Spara undan processed_ids i ett set eller kolla om raden finns i output-filen.
    
    # För varje chunk:
    #   vector = embedder.get_embedding(chunk['text'])
    #   row = { 'text': ..., 'metadata': ..., 'embedding': vector }
    #   spara till lista
    
    # Steg 4: Spara allt till CSV
    # Använd pandas för enkelt CSV-skapande
    # df = pd.DataFrame(data)
    # df.to_csv(OUTPUT_CSV, index=False)
    
    # VIKTIGT:
    # Kravet är att CSV-filen ska ha kolumnerna:
    # content, metadata, embedding_1, embedding_2, ... embedding_N
    # (där N är dimensionen på vektorn, ofta 1536 för OpenAI).
    #
    # Detta gör filen VÄLDIGT bred, men det är bra för att förstå vad en vektor är.
    
    pass

if __name__ == "__main__":
    main()
