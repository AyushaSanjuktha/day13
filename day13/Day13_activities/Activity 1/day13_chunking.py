from pathlib import Path
from ai_project_skeleton.embedding_utils import embed
import chromadb

SOURCE_DIR = Path("data/markdown")
TEST_DIR = Path("data/day13_test")
TEST_DIR.mkdir(parents=True, exist_ok=True)

groups = {
    "ai_fundamentals.md": [
        "artificial_intelligence.md",
        "machine_learning.md",
        "deep_learning.md",
        "neural_networks.md",
        "data_science.md"
    ],
    "rag_systems.md": [
        "embeddings.md",
        "vector_database.md",
        "chromadb.md",
        "rag.md",
        "generative_ai.md",
        "nlp.md"
    ],
    "web_technologies.md": [
        "python.md",
        "html_css.md",
        "javascript.md",
        "web_development.md",
        "database.md",
        "sql.md"
    ],
    "computing_security.md": [
        "cloud_computing.md",
        "cybersecurity.md",
        "software_engineering.md"
    ]
}

for output_file, input_files in groups.items():

    combined_text = ""

    for filename in input_files:
        file_path = SOURCE_DIR / filename

        content = file_path.read_text(encoding="utf-8")

        combined_text += "\n\n" + content

    (TEST_DIR / output_file).write_text(
        combined_text,
        encoding="utf-8"
    )

    print(output_file, ":", len(combined_text), "characters")

print("\nTest corpus created successfully!")


# Load Markdown documents
DATA_DIR = Path("data/day13_test")
documents = []

for file_path in sorted(DATA_DIR.glob("*.md")):
    content = file_path.read_text(encoding="utf-8")

    documents.append({
        "source": file_path.name,
        "text": content
    })

print("Documents loaded:", len(documents))


# Chunker A: Fixed-size chunking
def fixed_chunk(text, chunk_size=500):
    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
    ]


# Chunker B: Recursive-style chunking
def recursive_chunk(text, chunk_size=800, overlap=100):
    separators = ["\n\n", "\n", ". ", " ", ""]

    chunks = []

    def split_text(text, separators):
        if len(text) <= chunk_size:
            return [text]

        if not separators:
            return [
                text[i:i + chunk_size]
                for i in range(0, len(text), chunk_size - overlap)
            ]

        separator = separators[0]

        if separator == "":
            return [
                text[i:i + chunk_size]
                for i in range(0, len(text), chunk_size - overlap)
            ]

        if separator not in text:
            return split_text(text, separators[1:])

        parts = text.split(separator)
        result = []
        current = ""

        for part in parts:
            candidate = current + separator + part if current else part

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    result.extend(split_text(current, separators[1:]))

                current = part

        if current:
            result.extend(split_text(current, separators[1:]))

        return result

    chunks = split_text(text, separators)

    # Add overlap between consecutive chunks
    final_chunks = []

    for i, chunk in enumerate(chunks):
        if i > 0:
            chunk = chunks[i - 1][-overlap:] + chunk

        final_chunks.append(chunk)

    return final_chunks


# Generate chunks for both strategies
fixed_data = []
recursive_data = []

for doc in documents:
    source = doc["source"]
    text = doc["text"]

    for i, chunk in enumerate(fixed_chunk(text)):
        fixed_data.append({
            "id": f"{source}_fixed_{i}",
            "text": chunk,
            "source": source
        })

    for i, chunk in enumerate(recursive_chunk(text)):
        recursive_data.append({
            "id": f"{source}_recursive_{i}",
            "text": chunk,
            "source": source
        })


print("\nFixed chunks:", len(fixed_data))
print("Recursive chunks:", len(recursive_data))


# Generate embeddings (cached by embedding_utils.py)
all_chunks = fixed_data + recursive_data

all_embeddings = embed([item["text"] for item in all_chunks])

fixed_embeddings = all_embeddings[:len(fixed_data)]
recursive_embeddings = all_embeddings[len(fixed_data):]


# Create temporary ChromaDB collections
client = chromadb.Client()

fixed_collection = client.create_collection(
    name="day13_fixed"
)

recursive_collection = client.create_collection(
    name="day13_recursive"
)


# Store fixed-size chunks
fixed_collection.add(
    ids=[item["id"] for item in fixed_data],
    documents=[item["text"] for item in fixed_data],
    embeddings=fixed_embeddings,
    metadatas=[{"source": item["source"]} for item in fixed_data]
)


# Store recursive chunks
recursive_collection.add(
    ids=[item["id"] for item in recursive_data],
    documents=[item["text"] for item in recursive_data],
    embeddings=recursive_embeddings,
    metadatas=[{"source": item["source"]} for item in recursive_data]
)


# Five comparison queries
queries = [
    "What is artificial intelligence and how does it work?",
    "How do vector databases store and retrieve information?",
    "What is machine learning and what are its applications?",
    "How are embeddings used to measure text similarity?",
    "What is retrieval augmented generation and how does it work?"
]

query_embeddings = embed(queries)


# Compare top-3 results
for i, query in enumerate(queries):

    fixed_results = fixed_collection.query(
        query_embeddings=[query_embeddings[i]],
        n_results=3
    )

    recursive_results = recursive_collection.query(
        query_embeddings=[query_embeddings[i]],
        n_results=3
    )

    print("\n" + "=" * 65)
    print(f"QUERY {i + 1}: {query}")

    print("\nFixed 500 - Top 3:")
    for j, chunk_id in enumerate(fixed_results["ids"][0]):
        print(f"\n{chunk_id}")
        print("Distance:", round(fixed_results["distances"][0][j], 4))
        print("Text:", fixed_results["documents"][0][j][:250])

    print("\nRecursive 800/100 - Top 3:")
    for j, chunk_id in enumerate(recursive_results["ids"][0]):
        print(f"\n{chunk_id}")
        print("Distance:", round(recursive_results["distances"][0][j], 4))
        print("Text:", recursive_results["documents"][0][j][:250])

print("\nDay 13 chunking comparison completed!")
