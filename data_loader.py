import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

def load_text_from_txt(file_path:str) -> str:
    """Load plain text from a .txt file."""
    with open(file_path, 'r',encoding='utf-8') as f:
        return f.read()

def load_text_from_pdf(file_path:str) -> str:
    """Extract text from a PDF using PyPDF2."""
    text = ""
    with open(file_path, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def split_text_into_chunks(text:str,chunk_size:int = 200, chunk_overlapping:int=100 ):
    """
    Use LangChain's RecursiveCharacterTextSplitter to create context-aware chunks.
    It splits on paragraph, sentence, and word boundaries when possible.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlapping,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?"]
    )
    chunks = text_splitter.split_text(text)
    return chunks

def load_all_documents(data_folder:str ="documents"):
    """Load all text or PDF files in the data folder and return chunks."""
    all_chunks = []
    for filename in os.listdir(data_folder):
        file_path= os.path.join(data_folder,filename)
        if filename.lower().endswith(".txt"):
            text = load_text_from_txt(file_path)
        elif filename.lower().endswith(".pdf"):
            text = load_text_from_pdf(file_path)    
        else:
            print(f"Skipping unsupported file: {filename}")
            continue

        chunks = split_text_into_chunks(text)
        print(f"Loaded {len(chunks)} chunks from {filename}")
        all_chunks.extend(chunks)
    return all_chunks

def create_embeddings_model():
    """
    Initialize OpenAI embeddings model.
    This converts text into numerical vectors (1536 dimensions).
    """
    print("\n STEP 3: Initializing Embeddings Model...")
    print("-" * 70)
    api_key = os.getenv("OPENAI_API_KEY")
    print("api key", api_key)
    if not api_key:
        raise Exception(" OPENAI_API_KEY not found in .env file!")
    
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",  
        openai_api_key=api_key
    )
    
    print("Embeddings model ready!")
    print("Model: text-embedding-3-small")
    
    return embeddings

def generate_embeddings_from_chunks(chunks,embedding_model):
    """
    Convert text chunks into embeddings (vectors).
    Each chunk becomes a list of 1536 numbers.
    """
    print(f"\n Generating embeddings for {len(chunks)} chunks...")
    print(" This may take a moment...")
    embeddings_list = embedding_model.embed_documents(chunks)
    print(f" Generated {len(embeddings_list)} embeddings")
    print(f" Each embedding has {len(embeddings_list[0])} dimensions")

    return embeddings_list

def setup_pinecone_index(index_name):
    """
    Create or connect to a Pinecone index for storing embeddings or vector.
    """
    print(f"\n🗄️  STEP 4: Setting up Pinecone Vector Database...")
    print("-" * 70)
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise Exception("PINECONE_API_KEY not found in .env file!") 
    pinecone = Pinecone(api_key=api_key, environment="us-west1-gcp")

    existing_indexes = [idx.name for idx in pinecone.list_indexes()]
    print(f"Existing indexes: {existing_indexes}")
    if index_name in existing_indexes:
        print(f"⚠️  Index '{index_name}' already exists. Using it...")
        status = pinecone.describe_index(index_name).status['ready']
        if not status:
            print("   Waiting for index to be ready...")
            while not pinecone.describe_index(index_name).status['ready']:
                time.sleep(1)
    else:    
        print(f"Creating new index '{index_name}'...")
        pinecone.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud='aws',region='us-east-1'))
    print(f"Index '{index_name}' is ready!")
    import time
    while not pinecone.describe_index(index_name).status.ready:
        print("Waiting for index to be ready...")
        time.sleep(1)
    print(f"✅ Pinecone index '{index_name}' is ready!")
    return pinecone,index_name

def upload_to_pinecode(pinecone,index_name,chunks,embeddings_list):
    """
    Upload embeddings to Pinecone index.
    Each embedding is stored with a unique ID.
    """
    print(f"\nUploading {len(embeddings_list)} embeddings to Pinecone index '{index_name}'...")
    index = pinecone.Index(index_name)
    vectors = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings_list)):
        vectors.append({"id":f"chunk_{i}","values":embedding,"metadata":{"text":chunk,"chunk_index":1}})
    print(f" Prepared vector {len(vectors)}")
    batch_size = 100
    total_batches = (len(vectors)  - 1) // batch_size + 1
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch)
        current_batch = i // batch_size + 1
        print(f" Uploaded batch  {current_batch // total_batches}")
    import time
    time.sleep(2)
    stats = index.describe_index_stats()
    print(f"\n✅ Upload complete!")
    print(f"   Total vectors in Pinecone: {stats['total_vector_count']}")



if __name__== "__main__":
    chunks = load_all_documents("documents")
    if not chunks:
        print("exit: no chunks") 
    else:
        embeddings_model = create_embeddings_model()
        embeddings_list = generate_embeddings_from_chunks(chunks,embeddings_model)
        pc, index_name = setup_pinecone_index("rag-chatbot-new")
        index = upload_to_pinecode(pc, index_name, chunks, embeddings_list)
        print(f"Generated {len(embeddings_list)} embeddings")
        print(f"Generated {pc,index_name} embeddings")
        print("chunks loaded")     
