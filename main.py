# import os
# from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# loader=PyPDFLoader("myfile.pdf")
# doc=loader.load()
# print(doc[0].page_content)


# splits=RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=100
# )

# chunks=splits.split_documents(doc)
# embeddings =HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
    
# )

# db= FAISS.from_documents(chunks,embeddings)

# # save hq abh nimkana ha
# retriever=db.as_retriever(
#     search_type="mmr",
#     search_kwargs=
#     {
#         "k":3,
#         "lambda_mult":0.5
#     }
# )
# query="who is ram"
# result=retriever.invoke(query)
# print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
# print(result)



import os

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import template_try # type: ignore

load_dotenv()

print(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
# 🔹 STEP 1: LOAD PDF
print("\n🔹 STEP 1: Loading PDF...\n")

loader = PyPDFLoader("myfile.pdf")
documents = loader.load()

print(f"Total pages loaded: {len(documents)}\n")

for i, doc in enumerate(documents):
    print(f"--- Page {i} ---")
    print(doc.page_content[:300])  # first 300 chars
    print()


# 🔹 STEP 2: CHUNKING
print("\n🔹 STEP 2: Splitting into chunks...\n")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}\n")

for i, chunk in enumerate(chunks[:3]):  # first 3 chunks
    print(f"--- Chunk {i} ---")
    print(chunk.page_content[:300])
    print()


# 🔹 STEP 3: EMBEDDINGS
print("\n🔹 STEP 3: Creating embeddings...\n")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# test embedding
test_vector = embeddings.embed_query("test query")
print(f"Embedding vector length: {len(test_vector)}\n")


# 🔹 STEP 4: VECTOR STORE (FAISS)
print("\n🔹 STEP 4: Storing in FAISS...\n")

db = FAISS.from_documents(chunks, embeddings)

print("FAISS index created successfully!\n")


# 🔹 STEP 5: RETRIEVAL (MMR)
print("\n🔹 STEP 5: Retrieval...\n")

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.5
    }
)

query = "Who is Ram?"

print(f"Query: {query}\n")

results = retriever.invoke(query)

print(f"Total results retrieved: {len(results)}\n")

for i, r in enumerate(results):
    print(f"--- Result {i} (Page {r.metadata.get('page')}) ---")
    print(r.page_content)
    print()


# 🔹 STEP 6: CONTEXT BUILD
print("\n🔹 STEP 6: Building context...\n")

context = "\n\n".join([doc.page_content for doc in results])

print("Context preview:\n")
print(context[:500])
print()




llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",   # ✅ FREE + supported
    task="text-generation",
    max_new_tokens=100
)

model = ChatHuggingFace(llm=llm)
prompt = template_try.chat_template.invoke({
    "domain": "Religion",
    "topic": context,
    "question": query
})
print("**********************************8")
result = model.invoke(context)
print(result.content)