# Databricks notebook source
# MAGIC %pip install gradio databricks-sdk --upgrade
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./rag-prompt

# COMMAND ----------

# MAGIC %run ./similarity-search

# COMMAND ----------

# 1. RUN the other notebook to load the search_books and ask_llm functions
# Make sure the path is correct (e.g., ./RAG-prompt)

import gradio as gr

# 2. Define a Wrapper Function
# This function handles the "Middle Man" work that Gradio can't do alone
def master_process(user_query):
    try:
        # 1. RETRIEVAL
        # This returns the top books
        search_results = search_books(user_query, num_results=5) 
        print("search result executed")
        # 2. FORMATTING (The Fix is here)
        # Check if search_results is a DataFrame or a List
        if hasattr(search_results, "select"):
            # It's a Spark DataFrame
            rows = search_results.select("final_text").collect()
        else:
            # It's already a List (from a previous .collect())
            rows = search_results
            
        # Combine the text into one string for the LLM
        # Handle cases where rows might be empty
        if not rows:
            return "I couldn't find any books matching your request in our database."
            
        context_str = "\n\n".join([row["final_text"] for row in rows])
        
        # 3. GENERATION
        answer = ask_llm(user_query, context_str)
        return answer
        
    except Exception as e:
        return f"Error in RAG Pipeline: {str(e)}"

# 3. GRADIO UI SETUP
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📚 AI BookBot Assistant")
    gr.Markdown("Ask me anything about our collection (e.g., 'Find me a mystery book under £10')")
    
    with gr.Row():
        input_text = gr.Textbox(label="Your Question", placeholder="Search for books...")
    
    submit_btn = gr.Button("Ask BookBot", variant="primary")
    output_text = gr.Textbox(label="BookBot's Answer", interactive=False)
    
    # We point the button to our WRAPPER function instead of ask_llm directly
    submit_btn.click(fn=master_process, inputs=input_text, outputs=output_text)

# Launch
demo.launch(share=True, inline=True)