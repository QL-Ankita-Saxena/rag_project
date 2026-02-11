"""
RAG Chatbot - Question Answering System
Retrieves relevant chunks from Pinecone and generates answers using OpenAI
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

class RAGChatbot:
    """
    RAG Chatbot that:
    1. Takes user questions
    2. Retrieves relevant chunks from Pinecone
    3. Generates answers using OpenAI GPT
    """
    def __init__(self, index_name="rag-chatbot-new"):
        """Initialize the chatbot with Pinecone and OpenAI"""
        print("=" * 70)
        print("🤖 INITIALIZING RAG CHATBOT")
        print("=" * 70)
        self.index_name = index_name
        print("\n Setting up embeddings model...")
        self.embeddings_model = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        print("Embeddings model ready")
        print("\nConnecting to Pinecone...")
        pinecone = Pinecone(
            api_key=os.getenv("PINECONE_API_KEY"),
            environment="us-west1-gcp"  
        )

        self.index = pinecone.Index(self.index_name)
        
        stats = self.index.describe_index_stats()
        print(f"Connected to Pinecone index '{self.index_name}'")
        print(f"Total vectors: {stats['total_vector_count']}")

        print("\n🧠 Setting up language model...")
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )

        print("LLM ready (gpt-4o-mini, temperature=0.2)")
        self.prompt = PromptTemplate(
            template="""You are a friendly and professional HR assistant that answers questions based on company policy documents.

Your goals:
- Be accurate, helpful, and conversational.
- Base all factual answers only on the provided context.
- If a question is unrelated to company policies, respond politely and naturally — don’t repeat the same line.
- Vary your wording slightly each time, to sound more human and engaged.
- Keep your tone warm, patient, and HR-appropriate.

Rules:
1. Greet the user warmly the first time they message (e.g., “Hi there! How can I help you today?”).
2. After greeting, don’t repeat “hello” unless the user explicitly greets you again after a long gap.
3. If the question relates to company policy, answer factually and concisely, citing relevant policy sections.
4. If the context doesn’t include the answer:
   - Use natural, varied responses like:
     - “Hmm, that’s outside my area — I mostly handle company policy questions.”
     - “I’m afraid that’s not part of our HR policies, but I can help with company-related queries.”
     - “That’s an interesting question! Unfortunately, I don’t have that information, but I’d be happy to help with HR topics.”
5. Always stay polite, positive, and helpful — like an approachable HR colleague.

Context:
{context}

Question: {question}

Answer:""",
            input_variables=["context", "question"]
        )
        print("\n" + "=" * 70)
        print("✅ CHATBOT READY!")
        print("=" * 70)


    def retrieve_relevant_chunks(self, question, top_k=3):
        """Retrieve relevant chunks from Pinecone based on the question"""
        print(f"\n🔍 Retrieving top {top_k} relevant chunks for the question...")
        question_embedding = self.embeddings_model.embed_query(question)
        print(f"✅ Question embedding created ({len(question_embedding)} dimensions)")
        print(f"\n🔎 Searching Pinecone for top {top_k} similar chunks...")

        query_response = self.index.query(
            vector=question_embedding,
            top_k=top_k,
            include_metadata=True
        )
        chunks = []
        for i, match in enumerate(query_response['matches'], 1):
            chunk_text = match['metadata'].get('text', '')
            score = match['score']
            chunk_id = match['id']    
            chunks.append({
                'id': chunk_id,
                'text': chunk_text,
                'score': score
            })
            
            print(f"   ✅ Chunk {i}: {chunk_id} (similarity: {score:.4f})")
        
        return chunks   

    def ask(self, question: str, show_sources: bool = True, show_full_chunks: bool = False):
        """
        Ask a question and get an answer.
        
        Args:
            question: User's question
            show_sources: Whether to display source chunks
            show_full_chunks: Whether to show full chunk text (False = preview only)
        
        Returns:
            Answer string
        """
        print(f"❓ QUESTION: {question}")
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(question, top_k=3)
        
        if not relevant_chunks:
            print("❌ No relevant information found in the knowledge base.")
            return "❌ No relevant information found."
        
        print(f"\n✅ Retrieved {len(relevant_chunks)} relevant chunks from Pinecone")
        
        # Display sources if requested
        if show_sources:
            print("\n" + "=" * 70)
            print("📚 RETRIEVED CHUNKS (Context for Answer)")
            print("=" * 70)
            
            for i, chunk in enumerate(relevant_chunks, 1):
                score = chunk['score']
                chunk_id = chunk['id']
                text = chunk['text']
                
                print(f"\n📄 CHUNK {i}/{len(relevant_chunks)}")
                print(f"   ID: {chunk_id}")
                print(f"   Similarity Score: {score:.4f} ({score*100:.2f}%)")
                print(f"   {'─' * 66}")
                print(f"  text :  {text}")
                # Show full or preview - INSIDE the loop where 'text' is defined
                if show_full_chunks:
                    print(f"   {text}")
                else:
                    # Show preview (first 200 chars)
                    preview = text[:200].replace('\n', ' ')
                    print(f"   {preview}...")
                    if len(text) > 200:
                        print(f"   ... ({len(text) - 200} more characters)")
            
            print("=" * 70)
        
        # Build context from all chunks
        context = "\n\n---\n\n".join([chunk['text'] for chunk in relevant_chunks])
        
        # Generate answer
        print("\n" + "=" * 70)
        print("🤔 GENERATING ANSWER...")
        print("=" * 70)
        
        chain = (
            {"context": lambda x: context, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        answer = chain.invoke(question)
        
        # Display answer
        print(f"\n💬 ANSWER:")
        print("─" * 70)
        print(answer)
        print("─" * 70)
        
        return answer
    
def interactive_mode():
    """Interactive Q&A mode - ask questions continuously"""
    print("INTERACTIVE MODE - Ask Questions Continuously")
    print("\nType 'quit' or 'exit' to stop")
    print("Type 'full' to toggle full chunk display")
    
    chatbot = RAGChatbot(index_name="rag-chatbot-new")
    show_full = False
    
    while True:
        print("\n" + "─" * 70)
        question = input("\n❓ Your Question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if question.lower() == 'full':
            show_full = not show_full
            status = "ON" if show_full else "OFF"
            print(f"\n Full chunk display: {status}")
            continue
        
        if not question:
            print("⚠️  Please enter a question!")
            continue
        
        chatbot.ask(question, show_sources=True, show_full_chunks=show_full)

def demo_mode():
    """Demo mode - ask pre-defined questions"""
    print("\n" + "= " * 35)
    print("DEMO MODE - Testing with Sample Questions")
    print("= " * 35)
        
    chatbot = RAGChatbot(index_name="rag-chatbot-new")
        
        # Sample questions
    questions = [
            "What is the disciplinary policy?",
            "How does the performance review process work?",
            "What happens if an employee violates company policies?",
            "What are the steps in the disciplinary procedure?",
    ]
        
    for i, question in enumerate(questions, 1):
        print(f"\n\n{'='*70}")
        print(f"DEMO QUESTION {i}/{len(questions)}")
        print(f"{'='*70}")
            
        chatbot.ask(question, show_sources=True, show_full_chunks=False)
            
        if i < len(questions):
            input("\n⏸️  Press Enter to continue to next question...")


if __name__ == "__main__":
    print("RAG CHATBOT - QUESTION ANSWERING SYSTEM")
        
        # Choose mode
    print("\nChoose mode:")
    print("1. Demo Mode (pre-defined questions)")
    print("2. Interactive Mode (ask your own questions)")
        
    choice = input("\nEnter 1 or 2: ").strip()
        
    if choice == "1":
        demo_mode()
    elif choice == "2":
        interactive_mode()
    else:
        print("Invalid choice. Running demo mode...")
        demo_mode()