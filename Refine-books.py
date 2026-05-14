# Databricks notebook source
# MAGIC %pip install databricks-vectorsearch
# MAGIC %pip install sentence-transformers
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

df = spark.read.table("workspace.default.books_structured")
display(df)

# COMMAND ----------

from sentence_transformers import SentenceTransformer
import os

# Create a folder in your personal Workspace
# Replace 'your_email@example.com' with your actual Databricks login email
workspace_path = "/Workspace/Users/rahulbhaati2404@gmail.com/models/all-MiniLM-L6-v2"

# Ensure the directory exists
os.makedirs(os.path.dirname(workspace_path), exist_ok=True)

# Download and save
model = SentenceTransformer('all-MiniLM-L6-v2')
model.save(workspace_path)

print(f"Model saved successfully to: {workspace_path}")

# COMMAND ----------

import pandas as pd
from pyspark.sql.functions import col, concat, lit, pandas_udf
from sentence_transformers import SentenceTransformer

# Use the EXACT same path you used in Step 1
model_location = "/Workspace/Users/rahulbhaati2404@gmail.com/models/all-MiniLM-L6-v2"

@pandas_udf("array<float>")
def get_embeddings_workspace(texts: pd.Series) -> pd.Series:
    # Load the model from the Workspace path
    # Using a singleton pattern to keep it fast
    if not hasattr(get_embeddings_workspace, 'model'):
        get_embeddings_workspace.model = SentenceTransformer(model_location)
    
    vectors = get_embeddings_workspace.model.encode(texts.tolist(), show_progress_bar=False)
    return pd.Series(vectors.tolist())

# Execute the transformation
df_indexed = df.fillna("") \
    .withColumn("final_text", 
        concat(
            lit("Title: "), col("name"), lit(" | "),
            lit("Description: "), col("`description`"), lit(" | "),
            lit("Price: "), col("Price_excl_tax")
        )
    ) \
    .withColumn("embedding", get_embeddings_workspace(col("final_text")))

# Save to your Delta Table
df_indexed.write.format("delta").mode("overwrite").saveAsTable("books_silver_indexed")

print("RAG table with embeddings is ready!")

# COMMAND ----------

# MAGIC %md
# MAGIC