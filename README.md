# RAG Based Clinical Q&A System

This project implements a Retrieval-Augmented Generation (RAG) system designed for clinical Question & Answer tasks. It leverages OpenAI's GPT-4o mini (via Azure) and ChromaDB to deliver factually accurate medical responses by retrieving relevant context, validating strategies, and generating answers.

## Features

-   **Semantic Search**: Uses `AzureOpenAIEmbeddings` and `ChromaDB` queries to find relevant clinical documents.
-   **Baseline Search Strategy**: Implements a TF-IDF based search (`hybrid_search`) as a baseline comparison.
-   **Dynamic Strategy Selection**: Automatically evaluates both Semantic and TF-IDF search strategies on a validation set (calculating Precision and Recall) and selects the best performing one for the final test set.
-   **Generative QA**: Uses GPT-4o mini to synthesize answers from the retrieved context.
-   **Evaluation Pipeline**: Built-in evaluation methodology using ground-truth reference contexts.

## Prerequisites

-   Python 3.8+
-   Azure OpenAI Service access (or standard OpenAI API with code adjustments)

## Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install dependencies**:
    ```bash
    pip install pandas langchain langchain-openai chromadb scikit-learn numpy
    ```

## Configuration

The script relies on several configuration variables that need to be defined (e.g., in a `.env` file or exported as environment variables) before running:

-   `EMBEDDINGS_DEPLOYMENT_NAME`: Deployment name for your embedding model.
-   `OPENAI_API_VERSION`: API version for Azure OpenAI.
-   `AZURE_OPENAI_ENDPOINT`: Your Azure OpenAI endpoint URL.
-   `token`: Azure AD token (or configure to use API Key).
-   `PROJECT_ID`: Project identifier for headers.
-   `CHAT_DEPLOYMENT_NAME`: Deployment name for the chat completion model (e.g., GPT-4o mini).
-   `chat_client`: An initialized OpenAI/AzureOpenAI client instance.

## Usage

1.  **Prepare Data**:
    Ensure the following CSV files are present in the `./Data/` directory:
    -   `rag_dataset.csv`: Contains the knowledge base (columns: `context`, `document_id`).
    -   `rag_validation.csv`: Validation set with ground truth (columns: `question`, `reference_context`).
    -   `rag_test_questions.csv`: Questions to answer (columns: `question`).

2.  **Run the Pipeline**:
    ```bash
    python rag_pipeline.py
    ```

3.  **Output**:
    The script will generate `submission.csv` containing:
    -   `question`
    -   `retrieved_documents`
    -   `generated_answer`

## How It Works

1.  **Ingestion**: Loads clinical documents from `rag_dataset.csv` and indexes them into a ChromaDB vector store.
2.  **Evaluation**: Runs both Semantic Search (Vector) and TF-IDF Search (Keyword) on the validation set. It calculates Mean Precision and Recall to determine the superior strategy.
3.  **Inference**: Applies the winning strategy to retrieve documents for the test set (`rag_test_questions.csv`).
4.  **Generation**: Constructs a prompt with the retrieved context and queries the LLM to generate the final clinical answer. 
