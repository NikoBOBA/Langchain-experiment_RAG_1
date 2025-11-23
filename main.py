from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model = "gemma2:2b")

template = """ 
 You are an expert in answering questions based on provided context. Use the context below to provide accurate and concise answers.

 Here are some relevant reviews: {reviews}

 Here is the question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt| model 

while True:
    user_question = input("Ask (q to quit):")
    if user_question.lower()== "q":
        break
    
    reviews = retriever.invoke(user_question)
    reviews_text = "\n".join([doc.page_content for doc in reviews])
    result = chain.invoke({"reviews": reviews_text, "question": user_question})

print(result)