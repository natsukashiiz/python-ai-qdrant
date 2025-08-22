from ollama import Client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

ollama = Client(host='http://localhost:11434')
qdrant = QdrantClient(url="http://localhost:6333", prefer_grpc=True)

collection_name = "demo_collection"

if not qdrant.collection_exists(collection_name):
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=1024, 
            distance=Distance.COSINE
            )
    )

dummy_data = [
    "My name is Max",
    "I like to eat pizza",
    "I like to play basketball",
    "I like to play football",
    "My name is Manuel"
]

for i, text in enumerate(dummy_data):
    embed = ollama.embed(model='bge-m3:latest', input=text)
    qdrant.upsert(
        collection_name=collection_name,
        wait=True,
        points=[PointStruct(id=i, vector=embed.embeddings[0], payload={"text": text})]
    )

def chat_with_ai():
    prompt = input("Enter a prompt: ")

    response = ollama.generate(model='gemma3:latest', prompt=prompt)
    
    print(response.model_dump_json(indent=2))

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
    


        
cmd_running = True
while cmd_running:
    user_input_menu = input(
"""
Menu
1. Chat with AI
2. Chat with RAG

Enter number of menu: """)
    
    match user_input_menu:
        case "1": 
            chat_with_ai()
            continue
        case "2":
            chat_with_rag()
            continue
        case _:
            cmd_running = False
            break