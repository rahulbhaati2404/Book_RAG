# Databricks notebook source
from databricks import sdk
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
import json

def ask_llm(question, context):
    print("inside ask llm")
    w = WorkspaceClient()
    host = f"https://{spark.conf.get('spark.databricks.workspaceUrl')}"
    token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

    # Initialize client with explicit credentials
    w = WorkspaceClient(host=host, token=token)
    
    MODEL_NAME = "databricks-gpt-oss-120b"
    # This is a 'Prompt Template'
    prompt = f"""You are a helpful bookstore assistant. 
    Use the following book details to answer the user's question.
    If the answer isn't in the details, just say you don't know.

    BOOK DETAILS:
    {context}

    USER QUESTION:
    {question}
    """
    
    response = w.serving_endpoints.query(
        name=MODEL_NAME,
        messages=[
            ChatMessage(role=ChatMessageRole.USER, content=prompt)
        ]
    )
    # 1. Get the raw string from the response
    raw_output = response.choices[0].message.content
    
    try:
        # 2. Parse the JSON string into a Python list
        parsed_output = json.loads(raw_output)
        
        # 3. Loop through the list to find the 'text' type entry
        for item in parsed_output:
            if item.get('type') == 'text':
                return item.get('text')
                
    except (json.JSONDecodeError, TypeError):
        # Fallback: if it's already a plain string, just return it
        return raw_output

    return "I'm sorry, I couldn't process that response."

    return raw_content