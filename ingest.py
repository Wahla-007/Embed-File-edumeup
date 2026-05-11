import os
import json
import docx2txt
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client, Client
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

load_dotenv()

SUPABASE_URL = "https://swznivteqozjpytalbeg.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InN3em5pdnRlcW96anB5dGFsYmVnIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc3NjUwMTkyMSwiZXhwIjoyMDkyMDc3OTIxfQ.qXjr1i7OWT5nZyXvkrQFGBdaWXkVbw244AWwEwW3xBo"

# Check API Keys
openai_api_key = os.environ.get("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable is missing. Please set it before running this script.")

# Initialize Supabase and OpenAI Embeddings
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Folders to process
folders = ["KB-1-NonExtended", "KB-2-Extended", "Subjectptopic-Maps"]
base_dir = Path(".")

# Setup splitters for DOCX (which we'll treat as markdown after some formatting)
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

def extract_metadata_from_filename(filename, folder):
    subject = "general"
    lower_name = filename.lower()
    if "phys" in lower_name: subject = "physics"
    elif "chem" in lower_name: subject = "chemistry"
    elif "bio" in lower_name: subject = "biology"
    elif "math" in lower_name: subject = "math"
    elif "econ" in lower_name: subject = "economics"
    elif "bus" in lower_name: subject = "business"
    elif "eng" in lower_name: subject = "english"
    
    return {
        "source_folder": folder,
        "file_name": filename,
        "subject": subject
    }

def process_json(file_path, base_metadata):
    with open(file_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except Exception as e:
            print(f"Error parsing JSON {file_path}: {e}")
            return []
            
    documents = []
    
    # Check for "chunks" array (e.g., from ATP KB files)
    if "chunks" in data and isinstance(data["chunks"], list):
        for chunk in data["chunks"]:
            content = chunk.get("chunk_text", "")
            if not content: continue
            
            meta = base_metadata.copy()
            meta["topic"] = chunk.get("topic", "")
            meta["subtopic"] = chunk.get("subtopic", "")
            meta["ao_level"] = chunk.get("ao_level", "")
            meta["error_type"] = chunk.get("error_type", "")
            
            documents.append({"content": content, "metadata": meta})
            
    # Check for "topics" or "topic_map" array (e.g., from Topic Maps)
    elif "topics" in data or "topic_map" in data:
        topics_array = data.get("topics") or data.get("topic_map")
        for topic in topics_array:
            topic_name = topic.get("topic_name", "")
            subtopics = ", ".join(topic.get("subtopics", []))
            risk_reason = topic.get("risk_reason", "")
            
            content = f"Topic: {topic_name}. Subtopics: {subtopics}."
            if risk_reason:
                content += f" Risk/Common Errors: {risk_reason}"
                
            meta = base_metadata.copy()
            meta["topic"] = topic_name
            meta["difficulty"] = topic.get("difficulty", "")
            meta["frequency"] = topic.get("frequency", "")
            
            documents.append({"content": content, "metadata": meta})
            
    else:
        # Fallback for other flat JSONs
        content = json.dumps(data, indent=2)
        documents.append({"content": content, "metadata": base_metadata})
        
    return documents

def process_docx(file_path, base_metadata):
    try:
        text = docx2txt.process(file_path)
    except Exception as e:
        print(f"Error processing DOCX {file_path}: {e}")
        return []
        
    # We will just split it as text since docx2txt drops most formatting
    chunks = text_splitter.split_text(text)
    
    documents = []
    for chunk in chunks:
        documents.append({"content": chunk, "metadata": base_metadata})
        
    return documents

def ingest_to_supabase(documents):
    if not documents:
        return
        
    print(f"Embedding {len(documents)} chunks...")
    texts = [doc["content"] for doc in documents]
    
    # Generate embeddings in batches of 100 to avoid API limits
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i+batch_size]
        batch_texts = texts[i:i+batch_size]
        
        vectors = embeddings.embed_documents(batch_texts)
        
        # Prepare records for Supabase
        records = []
        for doc, vector in zip(batch_docs, vectors):
            records.append({
                "content": doc["content"],
                "metadata": doc["metadata"],
                "embedding": vector
            })
            
        # Upsert to Supabase
        result = supabase.table("documents").insert(records).execute()
        print(f"Inserted batch {i//batch_size + 1}")

def main():
    all_documents = []
    for folder in folders:
        folder_path = base_dir / folder
        if not folder_path.exists():
            continue
            
        print(f"Processing folder: {folder}")
        for file_path in folder_path.iterdir():
            if file_path.is_file():
                meta = extract_metadata_from_filename(file_path.name, folder)
                print(f"  -> Reading {file_path.name}")
                if file_path.suffix.lower() == ".json":
                    docs = process_json(file_path, meta)
                    all_documents.extend(docs)
                elif file_path.suffix.lower() == ".docx":
                    if "~$" not in file_path.name: # Skip temporary word files
                        docs = process_docx(file_path, meta)
                        all_documents.extend(docs)
                        
    print(f"Total chunks extracted: {len(all_documents)}")
    ingest_to_supabase(all_documents)
    print("Ingestion complete!")

if __name__ == "__main__":
    main()
