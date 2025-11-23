import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

PDF = "C:\Users\Lenovo\Downloads\EMPLOYEE TRAVEL EXPENSES POLICY.pdf"
CHROMA_DB = "./chroma_db_store"
LLM_MODEL = "gemma2:2b"
Embedding_model= "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

print("Starting Indexing Pipeline...")

try:
    loader = PyPDFLoader(PDF)
    documents = loader.load()
except FileNotFoundError:
    print(f"Error: The file {PDF} was not found")
    exit()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
docs = text_splitter.split_documents(documents)


embedding_model = HuggingFaceEmbeddings(model_name=Embedding_model)


vectorstore = Chroma.from_documents( documents = docs, embedding = embedding_model, persist_directory = CHROMA_DB)

retriever = vectorstore.as_retriever(search_kwargs = {"k": 3})
llm = ChatOllama(model = LLM_MODEL)

template = """
You are a helpful AI assistant. Use the following context to answer the question at the end. If you don't know the answer, just say you don't know, don't try to make up an answer.
---
Context: {context}
---
Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}

    | prompt

    | llm

    | StrOutputParser()
)

question = "What are the rules for employee travel expenses?"

print(f"\nUsing Query: {question}")

print("Response:")

answer = rag_chain.invoke(question)
print( f"RAG Answer: \n {answer}")

