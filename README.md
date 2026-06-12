# Enterprise Policy Knowledge Assistant (RAG)

AI-powered knowledge assistant that answers employee queries using Retrieval-Augmented Generation (RAG), FAISS vector search, and Google Gemini 2.5 Flash.

## Technologies

* Python
* Gemini 2.5 Flash
* FAISS
* Sentence Transformers
* NumPy

## Features

* Enterprise Policy Search
* SOP Document Retrieval
* RAG-based Question Answering
* Natural Language Queries

## Run

```cmd
pip install -r requirements.txt
python rag_assistant.py
```

## Architecture

Documents → Embeddings → FAISS → Retrieval → Gemini 2.5 Flash → Response

## Author

Siri
