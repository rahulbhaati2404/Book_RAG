# Databricks notebook source
# MAGIC %pip install databricks-vectorsearch
# MAGIC %pip install sentence-transformers
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import numpy as np
from pyspark.sql.functions import udf, col, lit  
from pyspark.sql.types import FloatType
from sentence_transformers import SentenceTransformer
import os

# 1. Function to calculate similarity between two vectors (Cosine Similarity)
def cosine_similarity(v1, v2):
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

# 2. Register it as a Spark UDF
similarity_udf = udf(cosine_similarity, FloatType())

def search_books(query_text, num_results=5):
    # Turn the user's question into a vector
    print("inside search result")
    workspace_path = "/Workspace/Users/rahulbhaati2404@gmail.com/models/all-MiniLM-L6-v2"

    # 2. Load the model directly from that folder
    model = SentenceTransformer(workspace_path)

    print("Model loaded successfully from Workspace!")
    query_vector = model.encode(query_text).tolist()
    
    # Load your indexed table
    df_indexed = spark.table("books_silver_indexed")
    
    # Calculate similarity for every row
    # We pass the query_vector as a 'lit' (literal) to compare against the 'embedding' column
    results = df_indexed.withColumn("score", similarity_udf(col("embedding"), lit(query_vector))) \
                        .orderBy(col("score").desc()) \
                        .limit(num_results)

    print("search result return")
    return results  