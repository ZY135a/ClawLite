import psycopg

conn = psycopg.connect(
    host="127.0.0.1",
    port=5432,
    dbname="clawlite",
    user="postgres",
    password="postgres",
)

with conn.cursor() as cur:
    cur.execute("SELECT version();")
    row = cur.fetchone()
    print("Connected:", row[0])

conn.close()