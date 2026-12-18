from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pymongo import MongoClient
from langchain_mongodb import MongoDBAtlasVectorSearch

client = MongoClient("",tlsAllowInvalidCertificates=True )

api_key=""
embeddings = OpenAIEmbeddings(api_key=api_key)
db=client["LDRPRag"]
collection = db["textDoc"]


vector_store = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embeddings,
    index_name="LDRP_index"
)

query = "What is the age of mehul?"

ans= vector_store.similarity_search(query=query, k=3)

context = "".join(doc.page_content for doc in ans)
print(context)

prompt = f"""answer based on following context only.
if answer is not found in the context say you don't know
Context:{context}
Question:{query}
"""

llm = ChatOpenAI(model="gpt-4.1-mini", api_key=api_key)
response = llm.invoke(prompt)
print("Answer", response.content)