# Databricks notebook source
# MAGIC %md
# MAGIC **Step-by-step summary of this notebook:**
# MAGIC
# MAGIC 1. **Install Libraries:** Install `requests` and `beautifulsoup4` for web scraping.
# MAGIC 2. **Fetch Book HTML:** Scrape book pages from "books.toscrape.com" and collect their HTML.
# MAGIC 3. **Create DataFrame:** Store the HTML content in a Spark DataFrame.
# MAGIC 4. **Extract Book Info:** Parse each book's HTML to extract details like title, description, price, and availability.
# MAGIC 5. **Clean DataFrame:** Rename columns for clarity and consistency.
# MAGIC 6. **Save Structured Data:** Write the cleaned DataFrame to a Delta table named `books_structured`.

# COMMAND ----------

# Install required libraries for web scraping
%pip install requests beautifulsoup4

# COMMAND ----------

def fetch_books_html_df():
    import requests
    from bs4 import BeautifulSoup

    base_url = "https://books.toscrape.com/catalogue"
    html_pages = []

    for page_num in range(1, 51):
        url = f"{base_url}/page-{page_num}.html"
        response = requests.get(url)
        html_pages.append(response.text)

    book_links = []

    for html in html_pages:
        soup = BeautifulSoup(html, "html.parser")
        for a_tag in soup.select('article.product_pod h3 a'):
            href = a_tag.get('href')
            if href:
                book_links.append(f"{base_url}/{href}")

    book_htmls = []

    for link in book_links:
        resp = requests.get(link)
        book_htmls.append(resp.text)

    df_books_html = spark.createDataFrame([(html,) for html in book_htmls], ["html"])
    #display(df_books_html)
    return df_books_html

# COMMAND ----------

df=fetch_books_html_df()

# COMMAND ----------

from bs4 import BeautifulSoup

def extract_book_info(html):
    soup = BeautifulSoup(html, "html.parser")
    # Title
    name = soup.select_one('div.col-sm-6.product_main h1')
    name = name.text.strip() if name else None
    # Description
    desc_tag = soup.find('div', id='product_description')
    description = None
    if desc_tag:
        desc_p = desc_tag.find_next_sibling('p')
        description = desc_p.text.strip() if desc_p else None
    # Table values
    table = soup.select_one('table.table-striped')
    table_dict = {}
    if table:
        for row in table.select('tr'):
            th = row.find('th')
            td = row.find('td')
            if th and td:
                table_dict[th.text.strip()] = td.text.strip()
    return (
        name,
        description,
        table_dict.get('UPC'),
        table_dict.get('Product Type'),
        table_dict.get('Price (excl. tax)'),
        table_dict.get('Price (incl. tax)'),
        table_dict.get('Tax'),
        table_dict.get('Availability'),
        table_dict.get('Number of reviews')
    )

from pyspark.sql.functions import udf
from pyspark.sql.types import StructType, StructField, StringType

schema = StructType([
    StructField("name", StringType(), True),
    StructField("description", StringType(), True),
    StructField("UPC", StringType(), True),
    StructField("Product Type", StringType(), True),
    StructField("Price (excl. tax)", StringType(), True),
    StructField("Price (incl. tax)", StringType(), True),
    StructField("Tax", StringType(), True),
    StructField("Availability", StringType(), True),
    StructField("Number of reviews", StringType(), True)
])

extract_udf = udf(extract_book_info, schema)

df_filtered = df.withColumn("extracted", extract_udf("html")) \
    .select(
        "extracted.name",
        "extracted.description",
        "extracted.UPC",
        "extracted.`Product Type`",
        "extracted.`Price (excl. tax)`",
        "extracted.`Price (incl. tax)`",
        "extracted.Tax",
        "extracted.Availability",
        "extracted.`Number of reviews`"
    )

display(df_filtered)

# COMMAND ----------

df_filtered_clean = df_filtered.withColumnRenamed("Product Type", "Product_Type") \
    .withColumnRenamed("Price (excl. tax)", "Price_excl_tax") \
    .withColumnRenamed("Price (incl. tax)", "Price_incl_tax") \
    .withColumnRenamed("Number of reviews", "Number_of_reviews")

df_filtered_clean.write.format("delta").mode("overwrite").saveAsTable("books_structured")