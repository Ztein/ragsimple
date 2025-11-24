import sys
import requests
import argparse

API_URL = "http://localhost:8000/query"

def search_via_api(query: str, k: int = 5):
    payload = {"query": query, "k": k}
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        print("❌ Kunde inte ansluta till vektordatabasen!")
        print("   Se till att servern är igång: uvicorn vector_db:app --reload")
        raise
    except Exception as e:
        print(f"❌ Ett fel uppstod: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Sök efter liknande chunks via Vector DB API")
    parser.add_argument("query", nargs="*", help="Sökfrågan")
    parser.add_argument("--k", type=int, default=5, help="Antal resultat")
    
    args = parser.parse_args()
    
    if not args.query:
        print("Ange en sökfråga!")
        return

    query_text = " ".join(args.query)
    print(f"🔍 Söker efter: '{query_text}'")
    
    try:
        results = search_via_api(query_text, k=args.k)
        
        print(f"\nHittade {len(results)} resultat:\n")
        for i, res in enumerate(results, 1):
            print(f"{i}. [{res.get('similarity', 0):.4f}] {res.get('source_title', 'Okänd källa')}")
            print(f"   {res.get('text')[:200]}...")
            print("-" * 40)
            
    except:
        sys.exit(1)

if __name__ == "__main__":
    main()
