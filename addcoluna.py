import sqlite3

conn = sqlite3.connect('signals.db')
cursor = conn.cursor()

try:
    cursor.execute("ALTER TABLE signals ADD COLUMN aviso TEXT;")
    print("Coluna 'aviso' adicionada com sucesso.")
except sqlite3.OperationalError as e:
    print(f"Erro ao adicionar coluna: {e}")
finally:
    conn.commit()
    conn.close()