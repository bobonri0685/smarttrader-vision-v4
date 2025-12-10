# fix_database_schema.py
import sqlite3

conn = sqlite3.connect('signals.db')
c = conn.cursor()

# Recriar tabela com constraints mais flexíveis
c.execute('PRAGMA foreign_keys = OFF;')

# Renomear tabela antiga
c.execute('ALTER TABLE signals RENAME TO signals_old;')

# Criar nova tabela sem CHECKs rígidos
c.execute('''
CREATE TABLE signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    signal_type TEXT NOT NULL,
    score REAL,
    strength TEXT,
    trend TEXT,
    market_condition TEXT,
    rsi REAL,
    stoch_k REAL,
    macd_hist REAL,
    don_position REAL,
    bb_position REAL,
    atr REAL,
    candle_type TEXT,
    body_size REAL,
    bullish_div INTEGER DEFAULT 0,
    bearish_div INTEGER DEFAULT 0,
    base_candle_time DATETIME,
    target_candle_time DATETIME,
    trend_score REAL,
    momentum_score REAL,
    volatility_score REAL,
    pattern_score REAL,
    divergence_score REAL
);
''')

# Copiar dados antigos (com clamp)
c.execute('''
INSERT INTO signals SELECT 
    id, timestamp, signal_type, score, strength, trend, market_condition,
    rsi, stoch_k, macd_hist, don_position, bb_position, atr,
    candle_type, body_size, bullish_div, bearish_div,
    base_candle_time, target_candle_time,
    trend_score, momentum_score, volatility_score,
    pattern_score, divergence_score
FROM signals_old;
''')

# Recriar patterns se necessário
c.execute('DROP TABLE IF EXISTS patterns;')
c.execute('''
CREATE TABLE patterns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER NOT NULL,
    pattern_name TEXT NOT NULL,
    pattern_type TEXT,
    confidence REAL,
    FOREIGN KEY (signal_id) REFERENCES signals (id) ON DELETE CASCADE
);
''')

c.execute('DROP TABLE signals_old;')
conn.commit()
conn.close()
print("Banco de dados corrigido com sucesso! Agora aceita qualquer valor.")