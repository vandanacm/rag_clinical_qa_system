import pandas as pd
 
# Load files
dataset_df = pd.read_csv("./Data/rag_dataset.csv")
validation_df = pd.read_csv("./Data/rag_validation.csv")
test_df = pd.read_csv("./Data/rag_test_questions.csv")
 
# Define a wrapper class for AzureOpenAIEmbeddings
from chromadb.api.types import EmbeddingFunction
class AzureEmbeddingWrapper(EmbeddingFunction):
 def __init__(self, azure_embeddings):
 self.azure_embeddings = azure_embeddings
 
 def __call__(self, input: list[str]) -> list[list[float]]:
 return self.azure_embeddings.embed_documents(input)
 
from langchain.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from chromadb import Client
from chromadb.config import Settings
from langchain.embeddings.openai import OpenAIEmbeddings
 
azure_embeddings = AzureOpenAIEmbeddings(
 azure_deployment=EMBEDDINGS_DEPLOYMENT_NAME,
 api_version=OPENAI_API_VERSION,
 azure_endpoint=AZURE_OPENAI_ENDPOINT,
 azure_ad_token=token,
 default_headers={
 "projectId": PROJECT_ID
 }
)
 
# Wrap embeddings for ChromaDB
embedding_function = AzureEmbeddingWrapper(azure_embeddings)
 
# Create ChromaDB client and collection
client = Client(Settings(anonymized_telemetry=False))
 
# Check if 'medical_docs' collection exists before deleting
existing_collections = [col.name for col in client.list_collections()]
if "medical_docs" in existing_collections:
 client.delete_collection(name="medical_docs")
 print("Deleted existing 'medical_docs' collection.")
else:
 print("No existing 'medical_docs' collection to delete.")
 
collection = client.create_collection(name="medical_docs", embedding_function=embedding_function)
 
# Add documents to the collection
documents = dataset_df['context'].tolist()
document_ids = dataset_df['document_id'].astype(str).tolist()
collection.add(documents=documents, ids=document_ids)
 
def semantic_search(query, top_k=3):
 results = collection.query(query_texts=[query], n_results=top_k)
 return results['documents'][0]
 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
 
vectorizer = TfidfVectorizer().fit(documents)
tfidf_matrix = vectorizer.transform(documents)
 
def hybrid_search(query, top_k=3):
 query_vec = vectorizer.transform([query])
 scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
 top_indices = scores.argsort()[::-1][:top_k]
 return [documents[i] for i in top_indices]
 
def generate_answer(question, retrieved_docs):
 context = "\n\n".join(retrieved_docs)
 prompt = f"""
You are a clinical assistant. Based on the following retrieved documents, answer the question factually and clearly. If the documents do not contain enough information, say so.
 
Question: {question}
 
Retrieved Documents:
{context}
 
Answer:"""
 response = chat_client.chat.completions.create(
 model=CHAT_DEPLOYMENT_NAME,
 messages=[{"role": "user", "content": prompt}],
 temperature=0.2
 )
 return response.choices[0].message.content
 
import ast
import numpy as np
 
def evaluate(strategy):
 precision, recall = [], []
 for _, row in validation_df.iterrows():
 question = row['question']
 try:
 reference = ast.literal_eval(row['reference_context'])
 except (ValueError, SyntaxError):
 print(f"Skipping malformed reference_context for question: {question}")
 continue
 retrieved = strategy(question)
 retrieved_set = set(retrieved)
 reference_set = set(reference)
 tp = len(retrieved_set & reference_set)
 precision.append(tp / len(retrieved_set) if retrieved_set else 0)
 recall.append(tp / len(reference_set) if reference_set else 0)
 return np.mean(precision), np.mean(recall)
 
# Evaluate both strategies
semantic_scores = evaluate(semantic_search)
hybrid_scores = evaluate(hybrid_search)
 
# Choose best strategy
best_strategy = semantic_search if sum(semantic_scores) > sum(hybrid_scores) else hybrid_search
 
results = []
for _, row in test_df.iterrows():
 
 question = row['question']
 retrieved_docs = best_strategy(question)
 answer = generate_answer(question, retrieved_docs)
 results.append({
 "question": question,
 "retrieved_documents": retrieved_docs,
 "generated_answer": answer
 })
 
submission_df = pd.DataFrame(results)
submission_df.to_csv("submission.csv", index=False)