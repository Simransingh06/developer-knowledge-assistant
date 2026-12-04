
# Developer Knowledge Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that enables developers to query technical documentation and receive context-grounded answers with source citations.


## Application Demo

### Application Interface
![Application Homepage](screenshots/homepage.png)

### Document Processing
![Document Processing](screenshots/processed.png)

### AI-Generated Response with Source Citations
![RAG Response](screenshots/response.png)


## Features

- PDF and TXT document ingestion
- Automated text extraction and document chunking
- Local vector embedding generation
- Persistent vector storage using ChromaDB
- Semantic similarity search
- Gemini-powered answer generation
- Filename and page-level source references
- Interactive Streamlit interface
- Duplicate document handling

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Large Language Model | Google Gemini |
| Vector Database | ChromaDB |
| Document Processing | PyMuPDF |
| Architecture | RAG |
| Embeddings | all-MiniLM-L6-v2 |

## System Architecture

```mermaid
flowchart TD
    A[PDF or TXT Upload] --> B[Text Extraction]
    B --> C[Document Chunking]
    C --> D[Vector Embeddings]
    D --> E[(ChromaDB)]
    F[User Question] --> G[Semantic Search]
    E --> G
    G --> H[Retrieved Context]
    H --> I[Gemini API]
    I --> J[Answer with Source Citations]
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Simransingh06/developer-knowledge-assistant.git
cd developer-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project directory.

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Obtain an API key from Google AI Studio.

### 5. Run the application

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## How It Works

1. Upload a technical document.
2. Extract and split the text into overlapping chunks.
3. Generate vector embeddings locally.
4. Store embeddings and metadata in ChromaDB.
5. Retrieve relevant chunks based on the user's question.
6. Pass the retrieved context to Gemini.
7. Generate an answer with source references.

## Security

API credentials are managed using environment variables and excluded from version control.

## Current Limitations

- Scanned PDFs without extractable text are not supported.
- Large documents may require longer processing times.
- API usage is subject to Gemini rate limits.
- Retrieval accuracy and answer grounding require further evaluation.

## Future Enhancements

- Docker containerization
- Automated testing and CI/CD
- Persistent conversation history
- Multi-document management
- Batch document processing
- Cloud deployment


