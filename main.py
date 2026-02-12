import os
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


#loding doc
loader = TextLoader("data.txt")
documents = loader.load()

#splitting into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

#creating embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store in FAISS Vector DB
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Initialize Groq LLM (Updated Model)
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Create Prompt Template
prompt = ChatPromptTemplate.from_template("""
You are an AI assistant.
Answer ONLY using the provided context.
If the answer is not in the context, say "Not found in document."

Context:
{context}

Question:
{question}
""")

# Helper function to format retrieved docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 8Build RAG Chain (LCEL way - LangChain v1)
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Hardcoded Question
question = "What is Artifical Intelligence ?"

#Invoke RAG
response = rag_chain.invoke(question)

print("\n==============================")
print("Question:", question)
print("==============================\n")
print("Answer:\n")
print(response)
print("\n==============================")
