import sqlite3
import os

db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'guidora.db')
print(f"Database: {db_path}")

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

try:
    cursor.execute('ALTER TABLE venues ADD COLUMN sentiment_score FLOAT DEFAULT 0.0')
    print('Added sentiment_score ')
except Exception as e:
    print(f'sentiment_score: {e}')

try:
    cursor.execute("ALTER TABLE venues ADD COLUMN sentiment_label VARCHAR(20) DEFAULT 'neutral'")
    print('Added sentiment_label ')
except Exception as e:
    print(f'sentiment_label: {e}')

conn.commit()
conn.close()
print('Done')