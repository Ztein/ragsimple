import os
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager
from pathlib import Path
from embedder import Embedder
from dotenv import load_dotenv

load_dotenv()

# Datamodeller
class ChunkInput(BaseModel):
    chunk_id: str
    text: str
    url: Optional[str] = None
    source_title: Optional[str] = None
    section_title: Optional[str] = None
    page_type: Optional[str] = None
    vector: List[float] # Vektorn skickas med vid add
    # Tillåt extra fält
    class Config:
        extra = "allow"

class QueryInput(BaseModel):
    query: str
    k: int = 5

# Global state
class VectorDB:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.df = pd.DataFrame()
        self.embeddings = None
        
        # Initiera embedder för queries
        api_key = os.getenv("BERGET_API_KEY")
        if not api_key:
            # I testmiljö kanske vi inte har nyckel, men appen bör faila om den ska starta på riktigt
            print("Varning: BERGET_API_KEY saknas")
            self.embedder = None
        else:
            self.embedder = Embedder()
            
        self.load_data()

    def load_data(self):
        if self.csv_path.exists():
            print(f"Laddar data från {self.csv_path}...")
            # Läs CSV
            try:
                self.df = pd.read_csv(self.csv_path)
                
                # Hitta embedding-kolumner
                emb_cols = [c for c in self.df.columns if c.startswith('embedding_') and c != 'embedding_magnitude']
                # Sortera dem för säkerhets skull: embedding_1, embedding_2...
                # Antag att de är rätt namngivna så att vanlig sort funkar okej om de är < 10 eller fixa logik
                # Bättre: använd regex eller bara ta dem om de är sorterade i filen.
                # Vi litar på create_embeddings.py
                
                if emb_cols:
                    self.embeddings = self.df[emb_cols].values.astype('float32')
                    print(f"Laddade {len(self.embeddings)} vektorer med dimension {self.embeddings.shape[1]}")
                else:
                    print("Inga embedding-kolumner hittades.")
                    self.embeddings = np.array([])
            except Exception as e:
                print(f"Fel vid laddning av DB: {e}")
                self.df = pd.DataFrame()
                self.embeddings = np.array([])
        else:
            print("Ingen databasfil hittad, startar tom.")
            self.df = pd.DataFrame()
            self.embeddings = np.array([])

    def add_chunk(self, chunk_data: Dict[str, Any], vector: List[float]):
        # Lägg till i DF
        new_row = chunk_data.copy()
        
        # Spara vektorkolumner
        # Detta är lite ineffektivt för varje request, men "simple_vector_DBMS" är kravet.
        # För minnet: lägg till i self.embeddings
        # För persistence: spara till CSV (kanske inte varje gång i prod, men här ok)
        
        # Uppdatera minnet
        vec_np = np.array(vector, dtype='float32')
        if self.embeddings is not None and self.embeddings.size > 0:
            if vec_np.shape[0] != self.embeddings.shape[1]:
                raise ValueError(f"Vektor dimension matchar inte: {vec_np.shape[0]} vs {self.embeddings.shape[1]}")
            self.embeddings = np.vstack([self.embeddings, vec_np])
        else:
            self.embeddings = vec_np.reshape(1, -1)

        # Spara metadata (utan embedding-kolumnerna först) i DF
        # Vi kanske borde hålla DF + embeddings synkade bättre
        # Enklast: Spara till CSV append-mode och ladda om? Nej för långsamt.
        # Vi lägger till i DF.
        
        # Lägg till embedding-kolumner i new_row för CSV-konsistens
        for i, val in enumerate(vector):
            new_row[f'embedding_{i+1}'] = val
        
        new_row['embedding_magnitude'] = np.linalg.norm(vector)
        
        new_df_row = pd.DataFrame([new_row])
        self.df = pd.concat([self.df, new_df_row], ignore_index=True)
        
        # Spara till disk
        # För pedagogiskt syfte: skriv över filen (eller appenda)
        # Vi skriver över för att hålla det enkelt med pandas
        self.df.to_csv(self.csv_path, index=False)
        
        return True

    def query(self, text: str, k: int) -> List[Dict[str, Any]]:
        if self.embedder is None:
            raise HTTPException(status_code=500, detail="Embedder ej konfigurerad")
            
        # Skapa embedding för frågan
        try:
            query_vec = np.array(self.embedder.create_embedding(text), dtype='float32')
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Embedding fel: {e}")

        if self.embeddings is None or len(self.embeddings) == 0:
            return []

        # Cosine similarity
        # Normer
        q_norm = np.linalg.norm(query_vec)
        
        # Vi kan ha förberäknade normer i DF, men i self.embeddings har vi bara råvektorerna.
        # Vi räknar on the fly med numpy (snabbt nog för detta demo)
        # Eller använd embedding_magnitude från DF om vi litar på ordningen.
        # Vi litar på index-matchning mellan DF och embeddings.
        
        d_norms = np.linalg.norm(self.embeddings, axis=1)
        
        # Dot product
        dot_products = np.dot(self.embeddings, query_vec)
        
        # Similarity
        # Undvik div/0
        d_norms[d_norms == 0] = 1e-10
        if q_norm == 0:
            q_norm = 1e-10
            
        similarities = dot_products / (d_norms * q_norm)
        
        # Top K
        # argsort ger index från lägst till högst, vi vill ha högst
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_indices:
            # Hämta data från DF
            row = self.df.iloc[idx]
            res = row.to_dict()
            
            # Ta bort embedding-kolumner från svaret för att minska storlek
            res = {k: v for k, v in res.items() if not k.startswith('embedding_')}
            
            res['similarity'] = float(similarities[idx])
            results.append(res)
            
        return results

# Singleton instance
db_instance = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_instance
    csv_path = Path("data/riksbank.se.csv")
    db_instance = VectorDB(csv_path)
    yield
    # Cleanup om det behövs

app = FastAPI(lifespan=lifespan)

def get_db():
    return db_instance

@app.post("/add_chunk")
def add_chunk(input: ChunkInput, db: VectorDB = Depends(get_db)):
    chunk_data = input.model_dump(exclude={'vector'})
    try:
        db.add_chunk(chunk_data, input.vector)
        return {"status": "success", "message": "Chunk added"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
def query(input: QueryInput, db: VectorDB = Depends(get_db)):
    try:
        results = db.query(input.query, input.k)
        return results
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


