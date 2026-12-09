# NLP Lecture RAG Question Answering System

An Evaluation-Driven Retrieval-Augmented Generation (RAG) system that answers questions from university lecture PDFs using hybrid dense and BM25 retrieval, reranking, and Large Language Models (LLMs).

The project also integrates **RAGAS evaluation** to assess the quality and reliability of generated answers.

## Project Overview

This system allows users to ask questions about their university lecture materials and receive context-based answers.

Instead of relying only on the LLM's pretrained knowledge, the system retrieves relevant information from uploaded lecture documents and uses that information to generate answers.

It also evaluates individual generated answers using RAGAS metrics.

## Key Features

- **PDF Document Processing:** Extracts text from university lecture PDFs.
- **Text Chunking:** Splits extracted documents into smaller overlapping chunks.
- **Dense Retrieval:** Uses Sentence Transformers to retrieve semantically relevant content.
- **BM25 Retrieval:** Retrieves relevant passages using keyword-based search.
- **Hybrid Retrieval:** Combines dense and BM25 retrieval results.
- **Passage Reranking:** Reranks retrieved passages to improve relevance.
- **LLM-Based Answer Generation:** Generates answers using retrieved lecture contexts.
- **RAGAS Evaluation:** Evaluates generated answers using three evaluation metrics.
- **Interactive Streamlit Interface:** Provides a user-friendly interface for asking questions and evaluating answers.

## System Architecture

The system follows this pipeline:

1. PDF Document Extraction
2. Text Chunking
3. Embedding Generation
4. Dense Retrieval
5. BM25 Retrieval
6. Hybrid Retrieval
7. Passage Reranking
8. LLM-Based Answer Generation
9. RAGAS Evaluation

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| BM25 | Keyword-based retrieval |
| Groq API | LLM inference and evaluation |
| RAGAS | RAG evaluation |
| Pandas | Evaluation result processing |
| Hugging Face | Embedding model support |

## RAGAS Evaluation

The system evaluates generated answers using three metrics:

### 1. Faithfulness
Measures whether the generated answer is supported by the retrieved contexts.

### 2. Answer Relevancy
Measures how relevant the generated answer is to the user's question.

### 3. Context Precision
Measures whether the retrieved contexts contain relevant information for answering the question.

Users can evaluate the answer generated for their own questions directly within the Streamlit application.

Evaluation scores are displayed on the interface and can be saved for further analysis.

## Project Structure

```text
RAG-Project/
│
├── Documents/
│   └── University lecture PDFs
│
├── Evaluation/
│   ├── test_questions.csv
│   ├── generated_answers.json
│   └── ragas_results.csv
│
├── src/
│   ├── ingest.py
│   ├── chunk.py
│   ├── vector_store.py
│   ├── hybrid_retrieval.py
│   ├── reranker.py
│   └── llm_generation.py
│
├── app.py
├── evaluation_dashboard.py
├── requirements.txt
├── .env
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ifraaabid/RAG-Project.git
```

### 2. Navigate to the Project Directory

```bash
cd RAG-Project
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_EVAL_API_KEY=your_groq_evaluation_api_key
```

Replace the placeholders with your own API keys.

**Important:** Never upload your `.env` file or expose API keys publicly.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the Streamlit application.
2. Add your university lecture PDFs to the `Documents` folder.
3. Click **Build / Refresh Vector Index** to process documents and generate embeddings.
4. Enter a question related to the lecture material.
5. Click **Get Answer** to retrieve relevant passages and generate an answer.
6. Click **Evaluate This Answer** to calculate RAGAS evaluation scores.
7. Review the Faithfulness, Answer Relevancy, and Context Precision scores.

## Project Objective

The main objective of this project is to develop and evaluate a Retrieval-Augmented Generation system that provides context-grounded answers from academic lecture materials.

By combining hybrid retrieval, reranking, and evaluation-driven analysis, the project explores ways to improve the relevance and reliability of RAG-based question answering systems.

---

**Developed as an academic project focused on Natural Language Processing, Information Retrieval, and Retrieval-Augmented Generation.**