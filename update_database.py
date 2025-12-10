# update_database.py
import sqlite3
from pathlib import Path

db_path = Path("signals.db")
if not db_path.exists():
    print("signals.db não encontrado. Crie o banco primeiro com create_database.py")
    exit()

conn = sqlite3.connect("signals.db")
c = conn.cursor()

print("Adicionando colunas open_price e close_price...")

c.execute("PRAGMA table_info(signals)")
columns = [col[1] for col in c.fetchall()]

if "open_price" not in columns:
    c.execute("ALTER TABLE signals ADD COLUMN open_price REAL")
if "close_price" not in columns:
    c.execute("ALTER TABLE signals ADD COLUMN close_price REAL")

conn.commit()
conn.close()
print("Banco atualizado com sucesso!")
print("Agora os sinais vão salvar abertura e fechamento reais.")
print("Você pode deletar este arquivo depois.")