import json

from ollama import Client
from qdrant_client import QdrantClient, models

ollama = Client(host='http://localhost:11434')
qdrant = QdrantClient(url="http://localhost:6333", prefer_grpc=True)

collection_name = "musician_collection"

def chat_with_rag():
    prompt = input("Enter a prompt: ")
    adjusted_prompt = f"Represent this sentence for searching relevant passages: {prompt}"

    embed = ollama.embed(model='bge-m3:latest', input=adjusted_prompt)
    
    results = qdrant.query_points(
        collection_name=collection_name,
        query=embed.embeddings[0],
        with_payload=True,
        limit=2
    )
    
    print(results.model_dump_json(indent=2))
    
    relevant_passages = "\n".join([f"- {point.payload['text']}" for point in results.points])
    augmented_prompt = f"""
    The following are relevant passages:
    <retrieved-data>
    {relevant_passages}
    </retrieved-data>
    
    Here's the original user prompt, answer with help of retrieved passages:
    <user-prompt>
    {prompt}
    </user-prompt>
    """
    
    response = ollama.generate(model="gemma3:latest", prompt=augmented_prompt)
    
    print(response.model_dump_json(indent=2))
        
def main():
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=1024, 
                distance=models.Distance.COSINE
                )
        )

    with open("figures.json", "r", encoding="utf-8") as f:
        figures = json.load(f)
    
    for i, f in enumerate(figures):
        
        biography = f['biography'];
        tags = f['tags']
        
        embed = ollama.embed(model='bge-m3:latest', input=biography)
        qdrant.upsert(
            collection_name=collection_name,
            wait=True,
            points=[models.PointStruct(id=i, vector=embed.embeddings[0], payload={"text": biography, "tags": tags})]
        )
        
    embed = ollama.embed(model='bge-m3:latest', input="Who is bach?")
        
    results = qdrant.query_points(
        collection_name=collection_name,
        query=embed.embeddings[0],
         query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="tags",
                    match=models.MatchValue(value="musician")
                )
            ]
        ),
        with_payload=True,
        limit=2,
        score_threshold= 0.5
    )
    
    if (len(results.points) == 0): 
        print("Please ask about musicians only.")
    else:
        print(results.model_dump_json(indent=2))

if __name__ == "__main__":
    main()