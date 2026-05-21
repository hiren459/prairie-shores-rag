import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
INDEX_NAME = "prairieshoresapartments"
PDF_PATH = "PS Move Out Guidelines.pdf"

# load embedding model
print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# connect to pinecone and create index if it doesn't exist
pc = Pinecone(api_key=PINECONE_API_KEY)
existing_indexes = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print("Index created")

# upload PDF chunks to pinecone only if index is empty
index = pc.Index(INDEX_NAME)
vector_count = index.describe_index_stats().get("total_vector_count", 0)

if vector_count == 0:
    print("Loading and uploading PDF...")
    pages = PyPDFLoader(PDF_PATH).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(pages)
    vector_store = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY,
    )
    print(f"Uploaded {len(chunks)} chunks to Pinecone")
else:
    print(f"Index already has {vector_count} vectors, skipping upload")
    vector_store = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=PINECONE_API_KEY,
    )

# set up retriever and LLM
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, groq_api_key=GROQ_API_KEY)

# prompt template
prompt = PromptTemplate.from_template("""
You are a helpful assistant for Prairie Shores Apartments.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have that information in the move-out guidelines."

Context: {context}
Question: {question}
Answer:
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# build the RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def ask(question):
    print(f"\nQ: {question}")
    answer = rag_chain.invoke(question)
    print(f"A: {answer}")

# interactive loop
print("\n--- Ask your own questions (type quit to exit) ---")
while True:
    user_q = input("\nYour question: ").strip()
    if user_q.lower() in ["quit", "exit", "q"]:
        break
    if user_q:
        ask(user_q)