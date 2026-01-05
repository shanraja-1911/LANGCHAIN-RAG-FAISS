import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from operator import itemgetter
from dotenv import load_dotenv
import os
from PyPDF2 import PdfReader


# Load environment variables
load_dotenv()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def extract_text_from_file(uploaded_file):
    """Extract text from uploaded file (txt or pdf)"""
    if uploaded_file.type == 'application/pdf':
        # Handle PDF files
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    else:
        # Handle text files
        return uploaded_file.read().decode()

def generate_response(uploaded_file, groq_api_key, google_api_key, query_text):
    # Load document if file is uploaded
    if uploaded_file is not None:
        documents = [extract_text_from_file(uploaded_file)]
        # Split documents into chunks using recursive text splitter
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=100)
        texts = text_splitter.create_documents(documents)
        
        # Initialize Groq LLM
        llm = ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-safeguard-20b", temperature=0.1)
        
        # Create embeddings (Google Generative AI)
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", 
            api_key=google_api_key
        )
        
        # Create a FAISS vector store from documents with batching
        # Google API has a limit of 100 requests per batch
        if len(texts) <= 100:
            database = FAISS.from_documents(texts, embeddings)
        else:
            # Process documents in batches of 100
            batch_size = 100
            database = None
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                if database is None:
                    database = FAISS.from_documents(batch_texts, embeddings)
                else:
                    batch_db = FAISS.from_documents(batch_texts, embeddings)
                    database.merge_from(batch_db)
        
        # Create retriever interface
        retriever = database.as_retriever(search_type="similarity", search_kwargs={'k': 3})
        
        # Create RAG prompt template
        template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Use three sentences maximum and keep the answer as concise as possible.
Always say 'thanks for asking!' at the end of the answer.

{context}
Question: {question}

Helpful Answer:"""
        
        rag_prompt = PromptTemplate.from_template(template)
        
        # Create RAG chain using Groq and FAISS
        rag_chain = (
            {
                "context": itemgetter("question") | retriever | format_docs,
                "question": itemgetter("question")
            }
            | rag_prompt
            | llm
            | StrOutputParser()
        )
        
        # Invoke the chain
        response = rag_chain.invoke({"question": query_text})
        return response

# File upload
uploaded_file = st.file_uploader('Upload an article', type=['txt', 'pdf'])
# Query text
query_text = st.text_input('Enter your question:', placeholder = 'Please provide a short summary.', disabled=not uploaded_file)

# Get API keys from environment variables with optional override
groq_api_key_env = os.getenv('GROQ_API_KEY')
google_api_key_env = os.getenv('GOOGLE_API_KEY')

# Form input and query
result = None
with st.form('myform', clear_on_submit=False, border=False):
    groq_api_key = st.text_input(
        'Groq API Key (optional - uses .env if not provided)', 
        type='password', 
        disabled=not (uploaded_file and query_text),
        value=groq_api_key_env or ''
    )
    google_api_key = st.text_input(
        'Google API Key (optional - uses .env if not provided)', 
        type='password', 
        disabled=not (uploaded_file and query_text),
        value=google_api_key_env or ''
    )
    submitted = st.form_submit_button('Submit', disabled=not(uploaded_file and query_text))
    
    # Use provided keys or fall back to environment variables
    final_groq_key = groq_api_key or groq_api_key_env
    final_google_key = google_api_key or google_api_key_env
    
    if submitted and final_groq_key and final_google_key:
        with st.spinner('Calculating...'):
            response = generate_response(uploaded_file, final_groq_key, final_google_key, query_text)
            result = response
    elif submitted and (not final_groq_key or not final_google_key):
        st.error('Please provide API keys in the form or set them in your .env file')
        
if result:
    st.info(result)