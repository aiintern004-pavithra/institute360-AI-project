
# 🌐 Institute360 – AI-Powered Institute Management and Knowledge Assistant

## 🚀 Overview

Institute360 is an AI-powered platform that integrates an interactive institute website, REST API, embedding model, automated data ingestion workflow, and Retrieval-Augmented Generation (RAG)-based Question Answering system. It transforms institutional documents into a searchable knowledge base and delivers intelligent, context-aware responses using Generative AI.

## 🏗️ System Architecture

```mermaid
flowchart TB
    A(["🎓 Institute360 Platform"])

    A --> B["🌐 Frontend Website<br/>HTML • CSS • JavaScript"]
    B --> C["⚡ REST API<br/>Python • FastAPI"]
    C --> D["💬 User Query"]

    subgraph KNOWLEDGE["📚 Knowledge Preparation Pipeline"]
        E["📂 Institutional Documents<br/>ZIP Files"]
        F["⚙️ Data Ingestion Workflow<br/>Extraction • Cleaning • Chunking"]
        G["🧠 Embedding Model<br/>nomic-embed-text"]
        H[("🗄️ Qdrant<br/>Vector Database")]

        E --> F --> G --> H
    end

    subgraph INTELLIGENCE["🤖 AI Question Answering Pipeline"]
        I["🔎 Semantic Search"]
        J["📄 Relevant Document Chunks"]
        K["✨ LLM<br/>Ollama • llama3.2"]
        L["💡 Context-Aware Answer"]

        I --> J --> K --> L
    end

    D --> M["🧠 Query Embedding"]
    M --> I
    H --> I
    L --> C
    C --> N(["📩 Response to User"])
    
    style A fill:#172554,color:#fff,stroke:#3b82f6
    style B fill:#1e40af,color:#fff
    style C fill:#075985,color:#fff
    style H fill:#065f46,color:#fff
    style K fill:#6b21a8,color:#fff
    style N fill:#166534,color:#fff
```

## 📦 Project Modules

### 1. 🌐 Institute360 Website
- Interactive frontend developed using HTML, CSS, and JavaScript.
- User-friendly institute chatbot interface.
- Communicates with the backend REST API.

### 2. ⚡ REST API
- Developed using Python and FastAPI.
- Handles chatbot requests and responses.
- Provides structured JSON communication.
- Includes interactive Swagger API documentation.

### 3. 🧠 Embedding Model
- Uses Ollama with `nomic-embed-text`.
- Converts text into 768-dimensional vectors.
- Enables semantic representation and similarity-based retrieval.

### 4. 📂 Data Ingestion Workflow
- Automated ZIP file discovery and extraction.
- Text extraction, cleaning, and chunking.
- Metadata generation.
- Embedding generation using Ollama.
- Vector storage in Qdrant.
- SQLite-based ingestion tracking.

### 5. 🤖 QA Workflow
- Implements Retrieval-Augmented Generation (RAG).
- Converts user queries into embeddings.
- Performs semantic search using Qdrant.
- Retrieves relevant document chunks.
- Generates context-aware answers using `llama3.2` through Ollama.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, FastAPI |
| Embedding Model | nomic-embed-text |
| Language Model | llama3.2 |
| AI Runtime | Ollama |
| Vector Database | Qdrant |
| Database | SQLite |
| API Documentation | Swagger UI |

## 🔄 End-to-End Workflow

1. Users access the Institute360 website.
2. The REST API receives and processes user queries.
3. The ingestion pipeline processes institutional documents.
4. The embedding model converts document chunks into vectors.
5. Qdrant stores the generated vectors.
6. The QA workflow performs semantic search.
7. Relevant information is retrieved from the knowledge base.
8. The LLM generates an intelligent response.
9. The response is returned to the user through the API.

## ✨ Key Features

- AI-powered institute chatbot.
- REST API integration.
- Automated document processing.
- Text embedding generation.
- Semantic search and vector retrieval.
- RAG-based question answering.
- Locally hosted AI models.
- Centralized institutional knowledge management.

## 🎯 Project Objectives

- Build an intelligent institute information platform.
- Integrate frontend and backend technologies.
- Understand and implement text embeddings.
- Automate document ingestion and processing.
- Explore vector database technology.
- Implement semantic search and RAG.
- Integrate Large Language Models for intelligent responses.

## 🔮 Future Enhancements

- User authentication and authorization.
- Advanced conversational memory.
- Administrative dashboard.
- Support for additional document formats.
- Cloud deployment and scalability.

## 🏁 Conclusion

Institute360 brings together Web Development, Backend Engineering, Natural Language Processing, Embeddings, Vector Databases, Semantic Search, and Generative AI to create an intelligent institutional knowledge assistant.

---

**Institute360 | Connecting Institutional Knowledge with Artificial Intelligence 🚀**
