# ClauseCheck

### AI-Powered Employee Policy Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-336791)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)

ClauseCheck is a locally hosted AI-powered employee policy assistant
built using Agentic Retrieval-Augmented Generation (RAG), LangGraph
and Large Language Models.

It helps employees understand organizational policies, check compliance,
identify approval requirements and retrieve relevant policy clauses
through a conversational interface.

The application runs locally, giving users control over their documents,
AI models and conversation history.





## Problem Statement

Employees often spend considerable time searching through lengthy
policy documents to find answers to simple questions.

Traditional document search relies heavily on matching keywords,
while general-purpose AI assistants may generate unsupported answers.

ClauseCheck addresses these challenges by combining semantic search,
keyword retrieval, structured reasoning and evidence verification.

## Key Features

- Natural language policy question answering
- Agentic RAG architecture
- Hybrid semantic and keyword search
- Multi-step reasoning using LangGraph
- Policy compliance checking
- Evidence-based answers with citations
- Policy-related calculations
- Conversation memory and follow-up questions
- User authentication and session management
- Persistent chat history
- Response caching
- Local AI inference through Ollama
- Docker-based installation


---
## Tech Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| Frontend | React, TypeScript |
| Styling | Tailwind CSS |
| Backend | FastAPI |
| AI Framework | LangChain |
| Agent Orchestration | LangGraph |
| Large Language Model | Qwen2.5-Coder 7B |
| Model Runtime | Ollama |
| Embedding Model | Nomic Embed Text |
| Vector Database | ChromaDB |
| Keyword Search | BM25 |
| Relational Database | PostgreSQL |
| PDF Processing | PyMuPDF |
| Data Validation | Pydantic |
| Containerization | Docker Compose |
| Testing | Pytest |

---

## System Architecture

```mermaid
flowchart TD
    A[Employee] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[Authentication and Session Management]
    D --> E[Conversation Memory]
    E <--> F[(PostgreSQL)]
    E --> G[LangGraph Workflow]

    G --> H[Hybrid Retrieval]
    H --> I[(ChromaDB)]
    H --> J[BM25 Keyword Search]

    I --> K[Relevant Policy Clauses]
    J --> K

    K --> L[Policy Reasoning and Planning]
    L --> M[Policy Analysis]
    L --> N[Rule-Based Calculations]

    M --> O[Evidence Verification]
    N --> O

    P[Local Ollama Models] --> L
    P --> M
    P --> O

    O --> Q[Response with Citations]
    Q --> F
    Q --> B
```

---

## How It Works

### 1. Document Ingestion

- Loads the approved employee policy PDF.
- Validates the document edition.
- Extracts policy text using PyMuPDF.
- Organizes the document into searchable clauses.
- Generates vector embeddings using Nomic Embed Text.
- Stores embeddings in ChromaDB.

### 2. Query Processing

The employee submits a question through the React interface.

FastAPI authenticates the user and retrieves recent conversation
context to understand follow-up questions.

### 3. Hybrid Retrieval

ClauseCheck combines two retrieval techniques.

| Technique | Purpose |
|-----------|---------|
| Semantic Search | Finds clauses with similar meaning |
| BM25 Search | Finds relevant keywords and exact terms |

The results are combined to identify relevant policy evidence.

### 4. Agentic Reasoning

LangGraph coordinates the different stages of decision-making.

The workflow determines whether the question requires a policy
explanation, compliance evaluation or supported calculation.

### 5. Evidence Verification

The system checks the proposed response against retrieved policy
clauses and validation rules.

When sufficient evidence is unavailable, the system can return
an insufficient-evidence response.

### 6. Response Generation

The employee receives a structured response containing the
decision, explanation and available supporting citations.

### 7. Conversation Storage

PostgreSQL stores the conversation under the authenticated
user's account for future reference.

---

## LangGraph Workflow

```mermaid
flowchart TD
    A[User Question] --> B[Retrieve Evidence]
    B --> C[Plan]
    C --> D{Operation Type}

    D -->|Policy Question| E[Policy Analysis]
    D -->|Calculation| F[Calculate]

    E --> G[Confirm Evidence]
    F --> H[Verify Calculation]

    G --> I[Final Response]
    H --> I

    B -->|Insufficient Evidence| I
    C -->|Missing Information| I
```

The workflow supports early termination when additional reasoning
would be inappropriate or insufficient information is available.

---

## Response Types

| Decision | Description |
|----------|-------------|
| ANSWER | Provides a policy explanation |
| APPROVAL_REQUIRED | Identifies an approval requirement |
| NON_COMPLIANT | Identifies a policy violation |
| INSUFFICIENT_INFORMATION | Requests additional information |
| INSUFFICIENT_EVIDENCE | Indicates insufficient policy support |

---

## Project Structure

```text
ClauseCheck/
│
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI application and API routes
│   ├── auth.py              # Authentication and sessions
│   ├── history.py           # Chat history and conversation memory
│   ├── answers.py           # Response caching
│   ├── monitoring.py        # Logging and monitoring
│   ├── local_db.py          # Local database configuration
│   ├── server.py            # Application startup
│   └── settings.py          # Application configuration
│
├── frontend/
│   ├── src/
│   │   ├── main.tsx         # Main chat interface
│   │   ├── Account.tsx      # Login and registration
│   │   ├── Answer.tsx       # Answer and citation display
│   │   ├── ServiceStatus.tsx
│   │   └── style.css        # Application styling
│   │
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── tsconfig.json
│   └── vite.config.js
│
├── docker/
│   └── init.sql             # PostgreSQL initialization
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_auth.py
│   ├── test_history.py
│   ├── test_monitoring.py
│   └── test_settings.py
│
├── data/                    # Private PDF added locally
│
├── agents.py                # LLM agents and structured responses
├── retrieval.py             # Document processing and hybrid search
├── workflow.py              # LangGraph reasoning workflow
├── validation.py            # Policy rules and evidence validation
│
├── Dockerfile               # Application container
├── docker-compose.yml       # Service orchestration
├── requirements.txt         # Python dependencies
├── requirements-dev.txt     # Testing dependencies
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Installation and Setup

### Prerequisites

Install the following applications.

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Ollama](https://ollama.com/download)
- [Git](https://git-scm.com/downloads) if cloning the repository

Python, Node.js and PostgreSQL are installed inside Docker
during the build process.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Ashu-Rajput08/ClauseCheck.git
cd ClauseCheck
```

Alternatively, download and extract the repository ZIP.

### Step 2 — Download the AI Models

Start Ollama and run the following commands.

```bash
ollama pull qwen2.5-coder:7b
```

```bash
ollama pull nomic-embed-text:latest
```

Verify the installation.

```bash
ollama list
```

### Step 3 — Add the Policy Document

Create a folder named `data` inside the project directory.

Place the approved policy document inside it.

```text
ClauseCheck/
└── data/
    └── Avenor_Employee_Policy_Manual.pdf
```

> The policy document is excluded from this repository for
> confidentiality. Obtain the approved edition separately.
> The application validates the document before startup.

### Step 4 — Start the Application

Ensure Docker Desktop and Ollama are running.

```bash
docker compose up --build -d
```

The first startup may take several minutes while dependencies
are installed and the document search index is created.

### Step 5 — Open the Website

| Service | URL |
|---------|-----|
| Web Application | http://127.0.0.1:8001 |
| Health Check | http://127.0.0.1:8001/health |
| Readiness Check | http://127.0.0.1:8001/ready |
| API Documentation | http://127.0.0.1:8001/docs |

Create an account and start asking questions.

---

## Running the Application Again

After restarting your computer, start Docker Desktop and Ollama.

Open a terminal inside the project folder and run:

```bash
docker compose up -d
```

### Stop the Application

```bash
docker compose down
```

### View Application Logs

```bash
docker compose logs -f
```

### Check Container Status

```bash
docker compose ps
```

> Avoid running `docker compose down -v` unless you intend
> to permanently delete the stored database and search index.

---

## Database and Storage

ClauseCheck uses two databases for different purposes.

### PostgreSQL

- User accounts
- Authentication sessions
- Conversation history
- Previous questions and responses

### ChromaDB

- Policy document embeddings
- Semantic search index
- Retrieval of relevant policy clauses

Docker volumes preserve the database and search index between
application restarts.

---

## Privacy and Security

- Local LLM inference through Ollama
- Password hashing
- Session-based authentication
- Account-specific conversation history
- Authentication rate limiting
- Request validation
- Local-only website access by default
- PostgreSQL without a publicly exposed port
- Private documents excluded from version control

Each installation operates independently on the user's computer.

Accounts and conversations are stored locally and are not
synchronized across different computers.

No external paid LLM API key is required.

---

## Testing

The project includes automated tests covering:

- API functionality
- Authentication
- Conversation history
- Monitoring
- Document configuration and validation

For development, install the testing dependencies in a Python
virtual environment.

```bash
pip install -r requirements-dev.txt
python -m pytest tests -v
```

Database integration tests require a configured test PostgreSQL
database and the `CC_TEST_DB` environment variable.

---

## Current Limitations

- Currently designed for a specific reviewed policy document.
- Response speed depends on local hardware.
- Unseen or ambiguous questions may affect accuracy.
- Accounts and chat history are local to each installation.
- Human review is recommended for important HR decisions.

---

## Future Improvements

- Support for multiple policy documents
- Improved generalization to unseen questions
- Advanced document reranking
- Streaming AI responses
- Multilingual support
- Administrative dashboard
- Document upload and management
- Automated RAG evaluation
- Further inference optimization

---

