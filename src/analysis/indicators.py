from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import numpy as np


def ema(values: List[float], period: int) -> List[float]:
    """
    Calcula EMA simples (lista completa).
    Retorna uma lista do mesmo tamanho de 'values'.
    Elementos iniciais podem ser None onde não há dados suficientes.
    """
    if period <= 0:
        raise ValueError("period deve ser > 0")
    n = len(values)
    if n == 0:
        return []

    alpha = 2.0 / (period + 1.0)
    out: List[float | None] = [None] * n

    # seed: média simples dos primeiros 'period' valores
    if n >= period:
        seed = sum(values[:period]) / period
        out[period - 1] = seed
        prev = seed
        for i in range(period, n):
            v = values[i]
            prev = alpha * v + (1.0 - alpha) * prev
            out[i] = prev
    else:
        # poucos pontos: não calcula EMA
        return [None] * n

    # type ignore for return – sabemos que depois do período teremos floats
    return out  # type: ignore[return-value]


@dataclass
class DonchianChannel:
    upper: List[float | None]
    lower: List[float | None]
    middle: List[float | None]


def donchian_channel(highs: List[float], lows: List[float], period: int) -> DonchianChannel:
    """
    Calcula Donchian Channel.
    upper[i] = máx(high[i-period+1:i+1])
    lower[i] = mín(low[i-period+1:i+1])
    middle[i] = (upper+lower)/2
    """
    n = len(highs)
    if n != len(lows):
        raise ValueError("highs e lows devem ter o mesmo tamanho")

    if period <= 0:
        raise ValueError("period deve ser > 0")

    upper: List[float | None] = [None] * n
    lower: List[float | None] = [None] * n
    middle: List[float | None] = [None] * n

    for i in range(n):
        start = i - period + 1
        if start < 0:
            continue
        window_high = highs[start:i + 1]
        window_low = lows[start:i + 1]
        uh = max(window_high)
        ll = min(window_low)
        upper[i] = uh
        lower[i] = ll
        middle[i] = (uh + ll) / 2.0

    return DonchianChannel(upper=upper, lower=lower, middle=middle)

# ====
# RSI (Relative Strength Index)
# ====

def rsi(closes: List[float], period: int = 14) -> List[float | None]:
    """
    Calcula o RSI (Relative Strength Index).
    
    O RSI é um oscilador de momentum que mede a velocidade e magnitude das 
    mudanças de preço. Varia entre 0 e 100.
    - RSI > 70: zona de sobrecompra (overbought)
    - RSI < 30: zona de sobrevenda (oversold)
    
    Args:
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 14)
    
    Returns:
        Lista com valores RSI (0-100). Elementos iniciais são None onde não há dados suficientes.
    """
    if period <= 0:
        raise ValueError("period deve ser > 0")
    
    n = len(closes)
    if n < period + 1:
        return [None] * n
    
    # Converte para numpy array para cálculos eficientes
    closes_arr = np.array(closes)
    
    # Calcula as diferenças de preço (delta)
    deltas = np.diff(closes_arr)
    
    # Separa ganhos e perdas
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    # Lista de saída
    rsi_values: List[float | None] = [None] * n
    
    # Primeira média simples para seed
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    
    # Calcula primeiro RSI
    if avg_loss == 0:
        rsi_values[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi_values[period] = 100.0 - (100.0 / (1.0 + rs))
    
    # Calcula RSI subsequentes usando média exponencial (Wilder's smoothing)
    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        
        if avg_loss == 0:
            rsi_values[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi_values[i] = 100.0 - (100.0 / (1.0 + rs))
    
    return rsi_values


# ====
# MACD (Moving Average Convergence Divergence)
# ====

@dataclass
class MACD:
    macd: List[float | None]
    signal: List[float | None]
    histogram: List[float | None]


def macd(closes: List[float], fast: int = 12, slow: int = 26, signal_period: int = 9) -> MACD:
    """
    Calcula o MACD (Moving Average Convergence Divergence).
    
    O MACD é um indicador de momentum que mostra a relação entre duas médias móveis.
    - MACD Line: EMA(fast) - EMA(slow)
    - Signal Line: EMA do MACD Line
    - Histogram: MACD Line - Signal Line
    
    Sinais:
    - Cruzamento de MACD acima da Signal: sinal de compra
    - Cruzamento de MACD abaixo da Signal: sinal de venda
    
    Args:
        closes: Lista de preços de fechamento
        fast: Período da EMA rápida (padrão: 12)
        slow: Período da EMA lenta (padrão: 26)
        signal_period: Período da linha de sinal (padrão: 9)
    
    Returns:
        Objeto MACD com listas macd, signal e histogram
    """
    if fast <= 0 or slow <= 0 or signal_period <= 0:
        raise ValueError("Todos os períodos devem ser > 0")
    
    n = len(closes)
    if n < slow:
        # Dados insuficientes
        return MACD(
            macd=[None] * n,
            signal=[None] * n,
            histogram=[None] * n
        )
    
    # Calcula EMAs rápida e lenta
    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    
    # Calcula linha MACD
    macd_line: List[float | None] = []
    for i in range(n):
        if ema_fast[i] is not None and ema_slow[i] is not None:
            macd_line.append(ema_fast[i] - ema_slow[i])
        else:
            macd_line.append(None)
    
    # Calcula linha de sinal (EMA do MACD)
    # Remove None values para calcular EMA
    macd_valid = [v for v in macd_line if v is not None]
    
    if len(macd_valid) < signal_period:
        # Não há dados suficientes para a linha de sinal
        return MACD(
            macd=macd_line,
            signal=[None] * n,
            histogram=[None] * n
        )
    
    signal_line_values = ema(macd_valid, signal_period)
    
    # Reconstrói a lista de sinal com None nos índices corretos
    signal_line: List[float | None] = [None] * n
    signal_idx = 0
    for i in range(n):
        if macd_line[i] is not None:
            if signal_idx < len(signal_line_values):
                signal_line[i] = signal_line_values[signal_idx]
                signal_idx += 1
    
    # Calcula histograma
    histogram: List[float | None] = []
    for i in range(n):
        if macd_line[i] is not None and signal_line[i] is not None:
            histogram.append(macd_line[i] - signal_line[i])
        else:
            histogram.append(None)
    
    return MACD(macd=macd_line, signal=signal_line, histogram=histogram)


# ====
# Bollinger Bands
# ====

@dataclass
class BollingerBands:
    upper: List[float | None]
    middle: List[float | None]
    lower: List[float | None]


def bollinger_bands(closes: List[float], period: int = 20, std_dev: float = 2.0) -> BollingerBands:
    """
    Calcula as Bandas de Bollinger.
    
    As Bandas de Bollinger são formadas por:
    - Banda do meio: SMA (média móvel simples)
    - Banda superior: SMA + (desvio padrão × multiplicador)
    - Banda inferior: SMA - (desvio padrão × multiplicador)
    
    Uso:
    - Preço tocando banda superior: possível sobrecompra
    - Preço tocando banda inferior: possível sobrevenda
    - Squeeze (bandas se estreitando): possível movimento forte próximo
    
    Args:
        closes: Lista de preços de fechamento
        period: Período para cálculo da SMA e desvio padrão (padrão: 20)
        std_dev: Multiplicador do desvio padrão (padrão: 2.0)
    
    Returns:
        Objeto BollingerBands com listas upper, middle e lower
    """
    if period <= 0:
        raise ValueError("period deve ser > 0")
    
    n = len(closes)
    if n < period:
        return BollingerBands(
            upper=[None] * n,
            middle=[None] * n,
            lower=[None] * n
        )
    
    closes_arr = np.array(closes)
    
    upper: List[float | None] = [None] * n
    middle: List[float | None] = [None] * n
    lower: List[float | None] = [None] * n
    
    # Calcula para cada janela de 'period' elementos
    for i in range(period - 1, n):
        window = closes_arr[i - period + 1:i + 1]
        
        # Média móvel simples (banda do meio)
        sma = np.mean(window)
        
        # Desvio padrão
        std = np.std(window, ddof=0)  # ddof=0 para desvio padrão populacional
        
        # Bandas
        middle[i] = float(sma)
        upper[i] = float(sma + std_dev * std)
        lower[i] = float(sma - std_dev * std)
    
    return BollingerBands(upper=upper, middle=middle, lower=lower)


# ====
# Stochastic Oscillator (Estocástico)
# ====

@dataclass
class Stochastic:
    k: List[float | None]  # %K (linha rápida)
    d: List[float | None]  # %D (linha lenta - SMA do %K)


def stochastic(highs: List[float], lows: List[float], closes: List[float], 
               period: int = 14, smooth: int = 3) -> Stochastic:
    """
    Calcula o Oscilador Estocástico.
    
    O Estocástico compara o preço de fechamento com a faixa de preços em um período.
    
    Fórmula:
    - %K = 100 * (Close - Lowest Low) / (Highest High - Lowest Low)
    - %D = SMA(%K, smooth)
    
    Interpretação:
    - %K > 80: zona de sobrecompra
    - %K < 20: zona de sobrevenda
    - Cruzamento de %K acima de %D: sinal de compra
    - Cruzamento de %K abaixo de %D: sinal de venda
    
    Args:
        highs: Lista de preços máximos
        lows: Lista de preços mínimos
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 14)
        smooth: Período para suavização do %D (padrão: 3)
    
    Returns:
        Objeto Stochastic com listas k (%K) e d (%D)
    """
    if period <= 0 or smooth <= 0:
        raise ValueError("period e smooth devem ser > 0")
    
    n = len(closes)
    if n != len(highs) or n != len(lows):
        raise ValueError("highs, lows e closes devem ter o mesmo tamanho")
    
    if n < period:
        return Stochastic(k=[None] * n, d=[None] * n)
    
    highs_arr = np.array(highs)
    lows_arr = np.array(lows)
    closes_arr = np.array(closes)
    
    k_values: List[float | None] = [None] * n
    
    # Calcula %K para cada posição
    for i in range(period - 1, n):
        window_high = highs_arr[i - period + 1:i + 1]
        window_low = lows_arr[i - period + 1:i + 1]
        
        highest_high = np.max(window_high)
        lowest_low = np.min(window_low)
        
        # Evita divisão por zero
        if highest_high == lowest_low:
            k_values[i] = 50.0  # Valor neutro
        else:
            k_values[i] = 100.0 * (closes_arr[i] - lowest_low) / (highest_high - lowest_low)
    
    # Calcula %D (SMA do %K)
    d_values: List[float | None] = [None] * n
    
    # Coleta valores válidos de %K
    k_valid = [v for v in k_values if v is not None]
    
    if len(k_valid) >= smooth:
        k_arr = np.array(k_valid)
        
        # Calcula SMA para %D
        for i in range(smooth - 1, len(k_valid)):
            window = k_arr[i - smooth + 1:i + 1]
            d_value = np.mean(window)
            
            # Mapeia de volta para a lista original
            # Encontra o índice correspondente na lista original
            valid_count = 0
            for j in range(n):
                if k_values[j] is not None:
                    if valid_count == i:
                        d_values[j] = float(d_value)
                        break
                    valid_count += 1
    
    return Stochastic(k=k_values, d=d_values)


# ====
# ATR (Average True Range)
# ====

def atr(highs: List[float], lows: List[float], closes: List[float], period: int = 14) -> List[float | None]:
    """
    Calcula o ATR (Average True Range).
    
    O ATR mede a volatilidade do mercado através da média das faixas verdadeiras (True Range).
    
    True Range é o maior valor entre:
    1. High - Low (faixa do candle atual)
    2. |High - Close anterior| (extensão para cima)
    3. |Low - Close anterior| (extensão para baixo)
    
    Uso:
    - ATR alto: alta volatilidade (movimentos grandes)
    - ATR baixo: baixa volatilidade (mercado calmo)
    - Útil para definir stop-loss e take-profit
    
    Args:
        highs: Lista de preços máximos
        lows: Lista de preços mínimos
        closes: Lista de preços de fechamento
        period: Período para média (padrão: 14)
    
    Returns:
        Lista com valores ATR. Elementos iniciais são None onde não há dados suficientes.
    """
    if period <= 0:
        raise ValueError("period deve ser > 0")
    
    n = len(closes)
    if n != len(highs) or n != len(lows):
        raise ValueError("highs, lows e closes devem ter o mesmo tamanho")
    
    if n < period + 1:
        return [None] * n
    
    highs_arr = np.array(highs)
    lows_arr = np.array(lows)
    closes_arr = np.array(closes)
    
    # Calcula True Range para cada candle
    true_ranges = []
    
    for i in range(1, n):
        # Três possíveis valores de True Range
        tr1 = highs_arr[i] - lows_arr[i]  # Faixa do candle atual
        tr2 = abs(highs_arr[i] - closes_arr[i - 1])  # Extensão para cima
        tr3 = abs(lows_arr[i] - closes_arr[i - 1])  # Extensão para baixo
        
        tr = max(tr1, tr2, tr3)
        true_ranges.append(tr)
    
    # Lista de saída
    atr_values: List[float | None] = [None] * n
    
    # Primeiro ATR é a média simples dos primeiros 'period' TRs
    if len(true_ranges) >= period:
        first_atr = np.mean(true_ranges[:period])
        atr_values[period] = float(first_atr)
        
        # ATR subsequentes usam smoothing de Wilder
        prev_atr = first_atr
        for i in range(period + 1, n):
            # Wilder's smoothing: ATR = ((ATR anterior × (period-1)) + TR atual) / period
            current_tr = true_ranges[i - 1]
            current_atr = (prev_atr * (period - 1) + current_tr) / period
            atr_values[i] = float(current_atr)
            prev_atr = current_atr
    
    return atr_values




# ============================================================
# WRAPPERS para compatibilidade com engine_1m
# ============================================================

def calculate_ema(values: List[float], period: int) -> float:
    """
    Retorna o último valor da EMA calculada.
    Usado pela engine para obter EMA atual.
    """
    ema_list = ema(values, period)
    # Pega o último valor não-None
    for val in reversed(ema_list):
        if val is not None:
            return val
    # Se não houver nenhum valor válido, retorna 0 (ou levanta erro)
    return 0.0


def calculate_donchian(values: List[float], period: int) -> tuple[float, float]:
    """
    Retorna (upper, lower) do último candle do Donchian Channel.
    Usado pela engine para obter posição no canal.
    
    Assume que 'values' são os closes (usamos como proxy para high/low).
    """
    # Como só temos 'closes', usamos eles como high e low
    # (simplificação: em dados reais você passaria highs e lows separados)
    channel = donchian_channel(values, values, period)
    
    # Pega o último valor não-None
    upper = None
    lower = None
    
    for val in reversed(channel.upper):
        if val is not None:
            upper = val
            break
    
    for val in reversed(channel.lower):
        if val is not None:
            lower = val
            break
    
    if upper is None or lower is None:
        return (0.0, 0.0)
    
    return (upper, lower)



def calculate_rsi(closes: List[float], period: int = 14) -> float:
    """
    Retorna o último valor RSI calculado.
    Usado pela engine para obter RSI atual.
    
    Args:
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 14)
    
    Returns:
        Valor RSI (0-100), ou 0.0 se não houver dados suficientes
    """
    rsi_values = rsi(closes, period)
    
    # Pega o último valor não-None
    for val in reversed(rsi_values):
        if val is not None:
            return val
    
    return 0.0


def calculate_macd(closes: List[float], fast: int = 12, slow: int = 26, 
                   signal_period: int = 9) -> Dict[str, float]:
    """
    Retorna o último valor MACD calculado.
    Usado pela engine para obter MACD atual.
    
    Args:
        closes: Lista de preços de fechamento
        fast: Período da EMA rápida (padrão: 12)
        slow: Período da EMA lenta (padrão: 26)
        signal_period: Período da linha de sinal (padrão: 9)
    
    Returns:
        Dicionário com 'macd', 'signal', 'histogram'
    """
    macd_data = macd(closes, fast, slow, signal_period)
    
    # Pega os últimos valores não-None
    macd_val = 0.0
    signal_val = 0.0
    histogram_val = 0.0
    
    for val in reversed(macd_data.macd):
        if val is not None:
            macd_val = val
            break
    
    for val in reversed(macd_data.signal):
        if val is not None:
            signal_val = val
            break
    
    for val in reversed(macd_data.histogram):
        if val is not None:
            histogram_val = val
            break
    
    return {
        'macd': macd_val,
        'signal': signal_val,
        'histogram': histogram_val
    }


def calculate_bollinger_bands(closes: List[float], period: int = 20, 
                              std_dev: float = 2.0) -> Dict[str, float]:
    """
    Retorna os últimos valores das Bandas de Bollinger.
    Usado pela engine para obter posição nas bandas.
    
    Args:
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 20)
        std_dev: Multiplicador do desvio padrão (padrão: 2.0)
    
    Returns:
        Dicionário com 'upper', 'middle', 'lower'
    """
    bb_data = bollinger_bands(closes, period, std_dev)
    
    # Pega os últimos valores não-None
    upper_val = 0.0
    middle_val = 0.0
    lower_val = 0.0
    
    for val in reversed(bb_data.upper):
        if val is not None:
            upper_val = val
            break
    
    for val in reversed(bb_data.middle):
        if val is not None:
            middle_val = val
            break
    
    for val in reversed(bb_data.lower):
        if val is not None:
            lower_val = val
            break
    
    return {
        'upper': upper_val,
        'middle': middle_val,
        'lower': lower_val
    }


def calculate_stochastic(highs: List[float], lows: List[float], closes: List[float], 
                        period: int = 14, smooth: int = 3) -> Dict[str, float]:
    """
    Retorna os últimos valores do Oscilador Estocástico.
    Usado pela engine para obter %K e %D atuais.
    
    Args:
        highs: Lista de preços máximos
        lows: Lista de preços mínimos
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 14)
        smooth: Período para suavização (padrão: 3)
    
    Returns:
        Dicionário com '%K' e '%D'
    """
    stoch_data = stochastic(highs, lows, closes, period, smooth)
    
    # Pega os últimos valores não-None
    k_val = 0.0
    d_val = 0.0
    
    for val in reversed(stoch_data.k):
        if val is not None:
            k_val = val
            break
    
    for val in reversed(stoch_data.d):
        if val is not None:
            d_val = val
            break
    
    return {
        '%K': k_val,
        '%D': d_val
    }


def calculate_atr(highs: List[float], lows: List[float], closes: List[float], 
                  period: int = 14) -> float:
    """
    Retorna o último valor ATR calculado.
    Usado pela engine para obter ATR atual (volatilidade).
    
    Args:
        highs: Lista de preços máximos
        lows: Lista de preços mínimos
        closes: Lista de preços de fechamento
        period: Período para cálculo (padrão: 14)
    
    Returns:
        Valor ATR, ou 0.0 se não houver dados suficientes
    """
    atr_values = atr(highs, lows, closes, period)
    
    # Pega o último valor não-None
    for val in reversed(atr_values):
        if val is not None:
            return val
    
    return 0.0
