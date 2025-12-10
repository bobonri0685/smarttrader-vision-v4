#!/usr/bin/env python3
"""
SmartTrader Vision - Motor de Sinais M1

Sistema completo de geração de sinais para trading de opções binárias com:
- Múltiplos indicadores técnicos (EMA, Donchian, RSI, MACD, Bollinger, Estocástico, ATR)
- Detecção de padrões de candlestick
- Sistema de scoring de qualidade (0-100)
- Detecção de divergências RSI vs preço
- Confluência de sinais múltiplos
- Filtros de qualidade avançados

Autor: Diogo Mendes
Data: 2025
"""

import time
from datetime import datetime, timedelta
from typing import Literal, Optional, List, Dict, Tuple
from dataclasses import dataclass
import sqlite3

from src.capture.screen_capture import ScreenCapture
from src.processing.image_processor import ImageProcessor
from src.analysis.indicators import (
    rsi,
    macd,
    bollinger_bands,
    stochastic,
    atr,
    ema,
    donchian_channel,
)
from src.analysis.patterns import detect_patterns, PatternConfig, Pattern


# Type hints
SignalType = Literal["COMPRAR", "VENDER", "SINAL_FRACO"]
TrendType = Literal["ALTA", "BAIXA", "LATERAL"]
SignalStrength = Literal["FORTE", "MODERADO", "FRACO"]
MarketConditionType = Literal["EM_TENDENCIA", "LATERAL", "VOLATIL"]


@dataclass
class SignalScore:
    """
    Armazena os componentes do score de qualidade de um sinal.
  
    Componentes:
    - trend_score: Força da tendência (EMA, Donchian)
    - momentum_score: Momentum (RSI, Estocástico, MACD)
    - volatility_score: Volatilidade (ATR, Bollinger)
    - pattern_score: Padrões de candlestick detectados
    - divergence_score: Divergências RSI vs preço
    - final_score: Score final ponderado (0-100)
    - aviso: Mensagem explicativa
    """
    trend_score: float = 0.0
    momentum_score: float = 0.0
    volatility_score: float = 0.0
    pattern_score: float = 0.0
    divergence_score: float = 0.0
    final_score: float = 0.0
    strength: SignalStrength = "FRACO"
    aviso: str = ""
  
    def calculate_final_score(self) -> float:
        """
        Calcula o score final como média ponderada dos componentes.
      
        Pesos:
        - Tendência: 25%
        - Momentum: 30%
        - Volatilidade: 15%
        - Padrões: 20%
        - Divergências: 10%
        """
        weights = {
            "trend": 0.25,
            "momentum": 0.30,
            "volatility": 0.15,
            "pattern": 0.20,
            "divergence": 0.10,
        }
      
        self.final_score = (
            self.trend_score * weights["trend"] +
            self.momentum_score * weights["momentum"] +
            self.volatility_score * weights["volatility"] +
            self.pattern_score * weights["pattern"] +
            self.divergence_score * weights["divergence"]
        )
      
        # Classificar força do sinal
        if self.final_score >= 70:
            self.strength = "FORTE"
        elif self.final_score >= 50:
            self.strength = "MODERADO"
        else:
            self.strength = "FRACO"
      
        return self.final_score


@dataclass
class MarketCondition:
    """
    Identifica condições de mercado.
  
    - TRENDING: Mercado em tendência clara (alta ou baixa)
    - RANGING: Mercado lateral, sem direção clara
    - VOLATILE: Mercado com alta volatilidade
    """
    condition: MarketConditionType = "LATERAL"
    atr_value: float = 0.0
    ema_spread: float = 0.0
    donchian_position: float = 0.5
  
    def classify(self, atr_val: float, ema_diff: float, don_pos: float) -> MarketConditionType:
        """
        Classifica a condição do mercado baseado em indicadores.
      
        Args:
            atr_val: Valor do ATR (volatilidade)
            ema_diff: Diferença entre EMAs (tendência)
            don_pos: Posição no canal Donchian (0-1)
      
        Returns:
            Tipo de condição de mercado
        """
        self.atr_value = atr_val
        self.ema_spread = abs(ema_diff)
        self.donchian_position = don_pos
      
        # Alta volatilidade (ATR alto)
        if atr_val > 0.015:  # Threshold ajustável
            self.condition = "VOLATIL"
            return self.condition
      
        # Tendência forte (EMAs afastadas)
        if self.ema_spread > 0.005:  # Threshold ajustável
            self.condition = "EM_TENDENCIA"
            return self.condition
      
        # Lateral (posição central no Donchian)
        if 0.3 <= don_pos <= 0.7:
            self.condition = "LATERAL"
      
        return self.condition


@dataclass
class DivergenceDetector:
    """Detecta divergências entre preço e RSI."""
    lookback: int = 10  # Período de análise
    rsi_threshold_low: int = 40  # Oversold
    rsi_threshold_high: int = 60  # Overbought
  
    def detect(
        self,
        closes: List[float],
        highs: List[float],
        lows: List[float],
        rsi_list: List[float | None],
    ) -> Tuple[bool, bool]:
        """
        Detecta divergências bullish e bearish.
      
        Args:
            closes: Lista de preços de fechamento
            highs: Lista de preços máximos
            lows: Lista de preços mínimos
            rsi_list: Lista de valores RSI
      
        Returns:
            Tupla (bullish_divergence, bearish_divergence)
        """
        bullish = self._detect_bullish_divergence(lows, rsi_list)
        bearish = self._detect_bearish_divergence(highs, rsi_list)
        return bullish, bearish
  
    def _detect_bullish_divergence(
        self, lows: List[float], rsi_list: List[float | None]
    ) -> bool:
        """
        Detecta divergência de alta: Preço faz low mais baixo, mas RSI faz low mais alto.
      
        Args:
            lows: Lista de lows
            rsi_list: Lista de RSI
      
        Returns:
            True se divergência bullish detectada
        """
        n = len(lows)
        if n < self.lookback:
            return False
      
        # Pegar os últimos valores válidos
        recent_lows = lows[-self.lookback:]
        recent_rsi = [r for r in rsi_list[-self.lookback:] if r is not None]
      
        if len(recent_rsi) < 2:
            return False
      
        # Encontrar mínimos recentes
        min_low_idx = recent_lows.index(min(recent_lows))
        prev_min_low_idx = min_low_idx - 1 if min_low_idx > 0 else None
      
        if prev_min_low_idx is None:
            return False
      
        price_div = recent_lows[min_low_idx] < recent_lows[prev_min_low_idx]
        rsi_div = recent_rsi[min_low_idx] > recent_rsi[prev_min_low_idx]
      
        # Verificar se RSI está oversold
        oversold = recent_rsi[min_low_idx] < self.rsi_threshold_low
      
        return price_div and rsi_div and oversold
  
    def _detect_bearish_divergence(
        self, highs: List[float], rsi_list: List[float | None]
    ) -> bool:
        """
        Detecta divergência de baixa: Preço faz high mais alto, mas RSI faz high mais baixo.
      
        Args:
            highs: Lista de highs
            rsi_list: Lista de RSI
      
        Returns:
            True se divergência bearish detectada
        """
        n = len(highs)
        if n < self.lookback:
            return False
      
        recent_highs = highs[-self.lookback:]
        recent_rsi = [r for r in rsi_list[-self.lookback:] if r is not None]
      
        if len(recent_rsi) < 2:
            return False
      
        # Encontrar máximos recentes
        max_high_idx = recent_highs.index(max(recent_highs))
        prev_max_high_idx = max_high_idx - 1 if max_high_idx > 0 else None
      
        if prev_max_high_idx is None:
            return False
      
        price_div = recent_highs[max_high_idx] > recent_highs[prev_max_high_idx]
        rsi_div = recent_rsi[max_high_idx] < recent_rsi[prev_max_high_idx]
      
        # Verificar se RSI está overbought
        overbought = recent_rsi[max_high_idx] > self.rsi_threshold_high
      
        return price_div and rsi_div and overbought


class SignalEngine1M:
    """
    Engine principal para geração de sinais em timeframe de 1 minuto.
  
    Integra:
    - Captura de tela
    - Processamento de imagem
    - Cálculo de indicadores
    - Detecção de padrões
    - Detecção de divergências
    - Geração de sinais com scoring
    """
  
    def __init__(
        self,
        capturer: ScreenCapture,
        processor: ImageProcessor,
        ema_rapida: int = 9,
        ema_lenta: int = 21,
        donchian_period: int = 20,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_period: int = 20,
        bb_std: float = 2.0,
        stoch_k: int = 14,
        stoch_d: int = 3,
        atr_period: int = 14,
        min_candles: int = 50,
        signal_window_start: int = 57,
        signal_window_end: int = 59,
        min_score_threshold: float = 60.0,
        on_signal_callback: Optional[callable] = None,
    ):
        self.capturer = capturer
        self.processor = processor
        self.last_signal_candle_time = None  # datetime do último candle que gerou sinal
        self.signal_emitted_this_candle = False  # flag para bloquear múltiplos sinais
        self.force_all_minutes = True  # Forçar análise em todos os minutos
      
        # Parâmetros dos indicadores
        self.ema_rapida = ema_rapida
        self.ema_lenta = ema_lenta
        self.donchian_period = donchian_period
        self.rsi_period = rsi_period
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.stoch_k = stoch_k
        self.stoch_d = stoch_d
        self.atr_period = atr_period
      
        # Configurações
        self.min_candles = min_candles
        self.signal_window_start = signal_window_start
        self.signal_window_end = signal_window_end
        self.min_score_threshold = min_score_threshold
      
        # Detecção de divergências
        self.divergence_detector = DivergenceDetector()
      
        # Config de padrões
        self.pattern_config = PatternConfig()
      
        # Log de último sinal para evitar repetições
        self.last_logged_signal: SignalType = "SINAL_FRACO"
        self.last_logged_trend: TrendType = "LATERAL"
        self.last_logged_condition: MarketConditionType = "LATERAL"
      
        # Tempos atuais
        self.current_candle_time: Optional[datetime] = None
        self.last_closed_candle_time: Optional[datetime] = None
      
        # Callback para sinal gerado
        self.on_signal_callback = on_signal_callback
      
    def extract_candles_data(self) -> Optional[Dict]:
        """
        Captura frame e extrai dados normalizados dos candles.
      
        Retorna um dicionário com listas de OHLC e tipos, ou None se falhar.
        """
        print("[DEBUG] extract_candles_data chamado")
        try:
            frame = self.capturer.grab()
            print(f"[DEBUG] Frame capturado: {frame.shape if frame is not None else 'None'}")
            synthetic = self.processor.extract_synthetic_ohlc(frame)
            print(f"[DEBUG] Candles sintéticos extraídos: {len(synthetic) if synthetic else 0}")
          
            if len(synthetic) < self.min_candles:
                print(f"[DEBUG] Candles insuficientes: {len(synthetic)} < {self.min_candles}")
                return None
          
            data = {
                "opens": [c.open for c in synthetic],
                "highs": [c.high for c in synthetic],
                "lows": [c.low for c in synthetic],
                "closes": [c.close for c in synthetic],
                "types": [c.ctype for c in synthetic],
            }
            print(f"[DEBUG] Dados extraídos: {len(data['closes'])} candles")
            return data
      
        except Exception as e:
            print(f"[DEBUG] Erro em extract_candles_data: {e}")
            return None
  
    def calculate_all_indicators(self, candles_data: Dict) -> Optional[Dict]:
        """
        Calcula todos os indicadores necessários.
      
        Args:
            candles_data: Dicionário com listas de OHLC e tipos
      
        Returns:
            Dicionário com valores atuais e listas históricas dos indicadores, ou None se falhar.
        """
        try:
            opens = candles_data["opens"]
            highs = candles_data["highs"]
            lows = candles_data["lows"]
            closes = candles_data["closes"]
          
            # EMA
            ema_fast_list = ema(closes, self.ema_rapida)
            ema_slow_list = ema(closes, self.ema_lenta)
            ema_fast = ema_fast_list[-1] if ema_fast_list[-1] is not None else 0.0
            ema_slow = ema_slow_list[-1] if ema_slow_list[-1] is not None else 0.0
            ema_diff = ema_fast - ema_slow
          
            # Donchian Channel
            donchian = donchian_channel(highs, lows, self.donchian_period)
            don_upper = donchian.upper[-1] if donchian.upper[-1] is not None else 0.0
            don_lower = donchian.lower[-1] if donchian.lower[-1] is not None else 0.0
            don_middle = donchian.middle[-1] if donchian.middle[-1] is not None else 0.0
            don_position = (closes[-1] - don_lower) / (don_upper - don_lower) if (don_upper - don_lower) != 0 else 0.5
          
            # RSI
            rsi_list = rsi(closes, self.rsi_period)
            rsi_val = rsi_list[-1] if rsi_list[-1] is not None else 50.0
          
            # MACD
            macd_data = macd(closes, self.macd_fast, self.macd_slow, self.macd_signal)
            macd_line = macd_data.macd[-1] if macd_data.macd[-1] is not None else 0.0
            macd_signal = macd_data.signal[-1] if macd_data.signal[-1] is not None else 0.0
            macd_histogram = macd_data.histogram[-1] if macd_data.histogram[-1] is not None else 0.0
          
            # Bollinger Bands
            bb_data = bollinger_bands(closes, self.bb_period, self.bb_std)
            bb_upper = bb_data.upper[-1] if bb_data.upper[-1] is not None else 0.0
            bb_middle = bb_data.middle[-1] if bb_data.middle[-1] is not None else 0.0
            bb_lower = bb_data.lower[-1] if bb_data.lower[-1] is not None else 0.0
            bb_position = (closes[-1] - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) != 0 else 0.5
          
            # Stochastic Oscillator
            stoch_data = stochastic(highs, lows, closes, self.stoch_k, self.stoch_d)
            stoch_k_val = stoch_data.k[-1] if stoch_data.k[-1] is not None else 50.0
            stoch_d_val = stoch_data.d[-1] if stoch_data.d[-1] is not None else 50.0
          
            # ATR
            atr_val = atr(highs, lows, closes, self.atr_period)[-1] or 0.0
          
            return {
                # Valores atuais
                "ema_fast": ema_fast,
                "ema_slow": ema_slow,
                "ema_diff": ema_diff,
                "don_upper": don_upper,
                "don_lower": don_lower,
                "don_middle": don_middle,
                "don_position": don_position,
                "rsi": rsi_val,
                "macd_line": macd_line,
                "macd_signal": macd_signal,
                "macd_histogram": macd_histogram,
                "bb_upper": bb_upper,
                "bb_middle": bb_middle,
                "bb_lower": bb_lower,
                "bb_position": bb_position,
                "stoch_k": stoch_k_val,
                "stoch_d": stoch_d_val,
                "atr": atr_val,
              
                # Listas históricas (para divergências e plots)
                "ema_fast_list": ema_fast_list,
                "ema_slow_list": ema_slow_list,
                "rsi_list": rsi_list,
                "macd_histogram_list": macd_data.histogram,
            }
      
        except Exception:
            return None
  
    def get_last_candle_info(self) -> Optional[Dict]:
        """
        Extrai informações do último candle.
      
        Retorna dicionário com OHLC normalizado, tipo e tamanho do corpo, ou None se falhar.
        """
        try:
            frame = self.capturer.grab()
            synthetic = self.processor.extract_synthetic_ohlc(frame)
          
            if not synthetic:
                return None
          
            last = synthetic[-1]
          
            return {
                "open": last.open,
                "high": last.high,
                "low": last.low,
                "close": last.close,
                "candle_type": last.ctype,
                "corpo": abs(last.close - last.open),
            }
      
        except Exception:
            return None
  
    def detect_candlestick_patterns(self, candles_data: Dict) -> List[Pattern]:
        """
        Detecta padrões de candlestick nos últimos candles.
      
        Args:
            candles_data: Dicionário com listas de OHLC e tipos
      
        Returns:
            Lista de padrões detectados
        """
        # Converter para formato esperado pela lib de patterns
        candles = [
            {
                "open": o,
                "high": h,
                "low": l,
                "close": c,
            }
            for o, h, l, c in zip(
                candles_data["opens"],
                candles_data["highs"],
                candles_data["lows"],
                candles_data["closes"],
            )
        ]
      
        return detect_patterns(
            candles,
            config=self.pattern_config,
            min_confidence=60.0,  # Threshold mínimo de confiança
        )
  
    def check_divergences(
        self, candles_data: Dict, indicators: Dict
    ) -> Tuple[bool, bool]:
        """
        Verifica divergências entre preço e RSI.
      
        Args:
            candles_data: Dados dos candles
            indicators: Indicadores calculados
      
        Returns:
            Tupla (bullish_divergence, bearish_divergence)
        """
        return self.divergence_detector.detect(
            candles_data["closes"],
            candles_data["highs"],
            candles_data["lows"],
            indicators["rsi_list"]
        )
  
    def detect_trend(self, indicators: Dict) -> TrendType:
        """
        Detecta a tendência atual baseada em EMA e Donchian.
      
        Args:
            indicators: Indicadores calculados
      
        Returns:
            Tipo de tendência: "ALTA" | "BAIXA" | "LATERAL"
        """
        ema_diff = indicators["ema_diff"]
        don_pos = indicators["don_position"]
      
        if ema_diff > 0 and don_pos > 0.6:
            return "ALTA"
        elif ema_diff < 0 and don_pos < 0.4:
            return "BAIXA"
        else:
            return "LATERAL"
  
    def detect_market_condition(self, indicators: Dict) -> MarketCondition:
        """
        Detecta a condição de mercado.
      
        Args:
            indicators: Indicadores calculados
      
        Returns:
            Objeto MarketCondition com classificação
        """
        atr_val = indicators["atr"]
        ema_diff = indicators["ema_diff"]
        don_pos = indicators["don_position"]
      
        condition = MarketCondition()
        condition.classify(atr_val, ema_diff, don_pos)
        return condition
  
    def generate_signal(
        self,
        trend: TrendType,
        indicators: Dict,
        candle_info: Dict,
        patterns: List[Pattern],
        bullish_div: bool,
        bearish_div: bool,
    ) -> Tuple[SignalType, SignalScore]:
        """
        Gera sinal com base em confluência de indicadores e padrões.
      
        Args:
            trend: Tendência atual
            indicators: Indicadores calculados
            candle_info: Informações do último candle
            patterns: Padrões detectados
            bullish_div: Divergência de alta
            bearish_div: Divergência de baixa
      
        Returns:
            Tupla (tipo de sinal, score do sinal)
        """
        # Contagem dos fatores de compra e venda
        buy_factors = 0
        sell_factors = 0

        # Fator 1: Tendência
        if trend == "ALTA":
            buy_factors += 1
        elif trend == "BAIXA":
            sell_factors += 1

        # Fator 2: EMA cruzamento
        ema_diff = indicators["ema_diff"]
        if ema_diff > 0:
            buy_factors += 1
        elif ema_diff < 0:
            sell_factors += 1

        # Fator 3: RSI
        rsi_val = indicators["rsi"]
        if rsi_val < 30:
            buy_factors += 1
        elif rsi_val > 70:
            sell_factors += 1

        # Fator 4: MACD histograma
        macd_hist = indicators["macd_histogram"]
        if macd_hist > 0:
            buy_factors += 1
        elif macd_hist < 0:
            sell_factors += 1

        # Fator 5: Stochastic
        stoch_k = indicators["stoch_k"]
        if stoch_k < 20:
            buy_factors += 1
        elif stoch_k > 80:
            sell_factors += 1

        # Fator 6: Padrões de candlestick
        bullish_patterns = [p for p in patterns if p.type == "bullish"]
        bearish_patterns = [p for p in patterns if p.type == "bearish"]
      
        if bullish_patterns:
            buy_factors += len(bullish_patterns)
        if bearish_patterns:
            sell_factors += len(bearish_patterns)

        # Fator 7: Divergências
        if bullish_div:
            buy_factors += 1
        if bearish_div:
            sell_factors += 1

        # Decisão final
        min_confluence = 3
        signal_type: SignalType = "SINAL_FRACO"
        aviso = ""

        if buy_factors >= min_confluence and buy_factors > sell_factors:
            signal_type = "COMPRAR"
        elif sell_factors >= min_confluence and sell_factors > buy_factors:
            signal_type = "VENDER"
        else:
            aviso = "Confluência insuficiente"

        # Calcular score
        score = self.calculate_signal_score(indicators, patterns, bullish_div, bearish_div, signal_type)

        # Verificar score mínimo
        if score.final_score < self.min_score_threshold:
            signal_type = "SINAL_FRACO"
            aviso = f"Sinal com baixa confiança (score: {score.final_score:.1f})"

        score.aviso = aviso

        return signal_type, score
  
    def calculate_signal_score(
        self,
        indicators: Dict,
        patterns: List[Pattern],
        bullish_div: bool,
        bearish_div: bool,
        signal_type: SignalType,
    ) -> SignalScore:
        """
        Calcula o score de qualidade do sinal.
      
        Args:
            indicators: Indicadores calculados
            patterns: Padrões detectados
            bullish_div: Divergência de alta
            bearish_div: Divergência de baixa
            signal_type: Tipo de sinal gerado
      
        Returns:
            Objeto SignalScore com scores calculados
        """
        score = SignalScore()
      
        # Score de tendência (0-100)
        ema_diff = abs(indicators["ema_diff"])
        don_pos = indicators["don_position"]
        trend_strength = min(ema_diff * 10000, 100)  # Normalizar
        if signal_type == "COMPRAR" and don_pos < 0.5:
            score.trend_score = trend_strength
        elif signal_type == "VENDER" and don_pos > 0.5:
            score.trend_score = trend_strength
        else:
            score.trend_score = 50  # Neutro
      
        # Score de momentum (0-100)
        rsi = indicators["rsi"]
        stoch_k = indicators["stoch_k"]
        macd_hist = indicators["macd_histogram"]
      
        if signal_type == "COMPRAR":
            rsi_score = max(0, 50 - rsi) * 2
            stoch_score = max(0, 50 - stoch_k) * 2
            macd_score = min(macd_hist * 10000, 100) if macd_hist > 0 else 0
        elif signal_type == "VENDER":
            rsi_score = max(0, rsi - 50) * 2
            stoch_score = max(0, stoch_k - 50) * 2
            macd_score = min(-macd_hist * 10000, 100) if macd_hist < 0 else 0
        else:
            rsi_score = stoch_score = macd_score = 50
      
        score.momentum_score = (rsi_score + stoch_score + macd_score) / 3
      
        # Score de volatilidade (0-100)
        atr = indicators["atr"]
        bb_pos = indicators["bb_position"]
        vol_score = min(atr * 5000, 100)  # Baixa vol = baixo score?
        if signal_type == "COMPRAR" and bb_pos < 0.5:
            vol_score += 20
        elif signal_type == "VENDER" and bb_pos > 0.5:
            vol_score += 20
        score.volatility_score = min(vol_score, 100)
      
        # Score de padrões (0-100)
        relevant_patterns = [
            p for p in patterns
            if (signal_type == "COMPRAR" and p.type == "bullish") or
               (signal_type == "VENDER" and p.type == "bearish")
        ]
        if relevant_patterns:
            avg_conf = sum(p.confidence for p in relevant_patterns) / len(relevant_patterns)
            score.pattern_score = avg_conf
        else:
            score.pattern_score = 0
      
        # Score de divergências (0-100)
        if (signal_type == "COMPRAR" and bullish_div) or (signal_type == "VENDER" and bearish_div):
            score.divergence_score = 100
        else:
            score.divergence_score = 0
      
        # Calcular final
        score.calculate_final_score()
      
        return score
  
    def should_log(
        self,
        signal: SignalType,
        trend: TrendType,
        condition: MarketConditionType,
    ) -> bool:
        """
        Verifica se deve logar (apenas se houver mudança significativa).
      
        Args:
            signal: Sinal atual
            trend: Tendência atual
            condition: Condição de mercado atual
      
        Returns:
            True se deve logar
        """
        if (
            signal != self.last_logged_signal or
            trend != self.last_logged_trend or
            condition != self.last_logged_condition
        ):
            self.last_logged_signal = signal
            self.last_logged_trend = trend
            self.last_logged_condition = condition
            return True
        return False
  
    def print_signal_log(
        self,
        now: datetime,
        signal: SignalType,
        score: SignalScore,
        trend: TrendType,
        market_condition: MarketCondition,
        indicators: Dict,
        candle_info: Dict,
        patterns: List[Pattern],
        bullish_div: bool,
        bearish_div: bool,
    ):
        """
        Imprime log com preços reais e salva no banco.
        """
        # === PREÇOS REAIS DO ÚLTIMO CANDLE ===
        frame = self.capturer.grab()
        real_candles = self.processor.get_real_ohlc(frame)
        if real_candles:
            last = real_candles[-1]
            open_price = last["open"]
            close_price = last["close"]
            price_move = f"{open_price:.5f} → {close_price:.5f}"
            direction = "↑" if close_price > open_price else "↓" if close_price < open_price else "─"
        else:
            open_price = close_price = 0.0
            price_move = "N/D"
            direction = ""

        # === LOG BONITO ===
        traducao_padrao = {
            "Hammer": "Martelo", "Inverted Hammer": "Martelo Invertido",
            "Shooting Star": "Estrela Cadente", "Hanging Man": "Enforcado",
            "Bullish Engulfing": "Engolfo de Alta", "Bearish Engulfing": "Engolfo de Baixa",
            "Piercing Line": "Linha de Perfuração", "Dark Cloud Cover": "Nuvem Negra",
            "Morning Star": "Estrela da Manhã", "Evening Star": "Estrela da Tarde",
            "Doji": "Doji", "Dragonfly Doji": "Doji Libélula", "Gravestone Doji": "Doji Lápide",
            "Bullish Harami": "Harami de Alta", "Bearish Harami": "Harami de Baixa",
        }

        print("\n" + "—" * 80)
        print(f" {now.strftime('%H:%M:%S')} | SINAL: {signal} {direction}")
        print(f"   Preço: {price_move}")
        print(f"   Score: {score.final_score:.1f}% | Força: {score.strength}")
        print(f"   Tendência: {trend} | Mercado: {market_condition.condition}")
        print(f"   RSI: {indicators['rsi']:.1f} | Stochastic %K: {indicators['stoch_k']:.1f}")
        print(f"   MACD Hist: {indicators['macd_histogram']:.6f}")
        print(f"   Donchian Pos: {indicators['don_position']:.2f} | BB Pos: {indicators['bb_position']:.2f}")
        print(f"   ATR: {indicators['atr']:.6f}")
        print(f"   Candle: {candle_info['candle_type']} | Corpo: {candle_info['corpo']:.6f}")
        if patterns:
            nomes = [traducao_padrao.get(p.name, p.name) for p in patterns]
            print(f"   Padrões: {', '.join(nomes)}")
        if bullish_div or bearish_div:
            div = []
            if bullish_div: div.append("Bullish")
            if bearish_div: div.append("Bearish")
            print(f"   Divergências: {', '.join(div)}")
        if score.aviso:
            print(f"   ⚠️  Aviso: {score.aviso}")
        print("—" * 80 + "\n")

        # === SALVAR NO BANCO COM PREÇOS REAIS ===
        data_para_banco = {
            'timestamp': now,
            'signal': signal,
            'score': score,
            'trend': trend,
            'market_condition': market_condition,
            'indicators': indicators,
            'candle_info': candle_info,
            'bullish_div': bullish_div,
            'bearish_div': bearish_div,
            'base_candle_time': self.current_candle_time,
            'target_candle_time': self.current_candle_time + timedelta(minutes=1),
            'patterns': patterns,
            'open_price': open_price,
            'close_price': close_price
        }
        self.insert_signal(data_para_banco)

    def insert_signal(self, data: dict):
        """Salva sinal com preços reais e aviso (funciona mesmo com score baixo)."""
        conn = None
        try:
            conn = sqlite3.connect('signals.db', timeout=10.0)
            c = conn.cursor()

            def clamp(v, min_v=0.0, max_v=1.0):
                return max(min_v, min(max_v, float(v or 0.0)))

            don_pos = clamp(data['indicators']['don_position'])
            bb_pos = clamp(data['indicators']['bb_position'])

            # Novo campo "aviso" (execute uma vez: ALTER TABLE signals ADD COLUMN aviso TEXT)
            aviso = getattr(data['score'], 'aviso', '')

            c.execute('''
            INSERT INTO signals (
                timestamp, signal_type, score, strength, trend, market_condition,
                rsi, stoch_k, macd_hist, don_position, bb_position, atr,
                candle_type, body_size, bullish_div, bearish_div,
                base_candle_time, target_candle_time,
                trend_score, momentum_score, volatility_score,
                pattern_score, divergence_score,
                open_price, close_price, aviso
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data['timestamp'],
                data['signal'] if data['signal'] in ['COMPRAR', 'VENDER', 'SINAL_FRACO'] else 'SINAL_FRACO',
                data['score'].final_score,
                data['score'].strength,
                data['trend'],
                data['market_condition'].condition,
                data['indicators']['rsi'],
                data['indicators']['stoch_k'],
                float(data['indicators']['macd_histogram'] or 0),
                don_pos, bb_pos, float(data['indicators']['atr'] or 0),
                data['candle_info']['candle_type'],
                float(data['candle_info']['corpo'] or 0),
                1 if data['bullish_div'] else 0,
                1 if data['bearish_div'] else 0,
                data['base_candle_time'],
                data['target_candle_time'],
                data['score'].trend_score,
                data['score'].momentum_score,
                data['score'].volatility_score,
                data['score'].pattern_score,
                data['score'].divergence_score,
                data.get('open_price', 0.0),
                data.get('close_price', 0.0),
                aviso
            ))

            signal_id = c.lastrowid

            for pattern in data['patterns']:
                c.execute('INSERT INTO patterns (signal_id, pattern_name, pattern_type, confidence) VALUES (?, ?, ?, ?)',
                          (signal_id, pattern.name, pattern.type, pattern.confidence))

            conn.commit()
            print(f" Análise salva → ID {signal_id} | Score: {data['score'].final_score:.1f}%")

        except Exception as e:
            print(f" Erro ao salvar no banco: {e}")
        finally:
            if conn:
                conn.close()

    def run_debug_loop(self):
        """
        Loop principal de execução do motor de sinais.
        Executa análise em todos os minutos e salva resultados no banco.
        """
        print("\n" + "═" * 80)
        print(" SMARTTRADER VISION 1M - ENGINE DE SINAIS (ANÁLISE TODOS OS MINUTOS)")
        print("═" * 80)
        print(f" Janela de sinal : {self.signal_window_start}s → {self.signal_window_end}s")
        print("═" * 80 + "\n")

        try:
            while True:
                now = datetime.now()
                sec = now.second

                # Define candle atual
                self.current_candle_time = now.replace(second=0, microsecond=0)

                # Reset flag ao mudar de candle
                if self.current_candle_time != self.last_signal_candle_time:
                    self.signal_emitted_this_candle = False
                    self.last_signal_candle_time = self.current_candle_time

                # Só analisa na janela 57-59s
                if self.signal_window_start <= sec <= self.signal_window_end:
                    print(f"[CHK] Hora certa: {now.strftime('%H:%M:%S')} (segundo {sec})")
                  
                    # Evita múltiplas análises no mesmo candle
                    if self.signal_emitted_this_candle:
                        print("[CHK] Sinal já emitido neste candle - pulando...")
                        time.sleep(0.5)
                        continue

                    print("[CHK] Iniciando extração de candles...")
                    # === EXECUTA ANÁLISE SEMPRE ===
                    candles_data = self.extract_candles_data()
                    if not candles_data or not candles_data.get('closes') or len(candles_data['closes']) == 0:
                        print("[CHK] ❌ Falha na extração de candles")
                        time.sleep(0.5)
                        continue
                    print(f"[CHK] ✅ Candles extraídos: {len(candles_data['closes'])} candles")

                    print("[CHK] Calculando indicadores...")
                    indicators = self.calculate_all_indicators(candles_data)
                    if not indicators:
                        print("[CHK] ❌ Falha no cálculo de indicadores")
                        time.sleep(0.5)
                        continue
                    print("[CHK] ✅ Indicadores calculados")

                    print("[CHK] Obtendo info do último candle...")
                    candle_info = self.get_last_candle_info()
                    if not candle_info:
                        print("[CHK] ❌ Falha ao obter info do candle")
                        time.sleep(0.5)
                        continue
                    print(f"[CHK] ✅ Info do candle: {candle_info['candle_type']}")

                    print("[CHK] Detectando padrões...")
                    patterns = self.detect_candlestick_patterns(candles_data)
                    print(f"[CHK] ✅ Padrões detectados: {len(patterns)}")

                    print("[CHK] Verificando divergências...")
                    bullish_div, bearish_div = self.check_divergences(candles_data, indicators)
                    print(f"[CHK] ✅ Divergências: bullish={bullish_div}, bearish={bearish_div}")

                    print("[CHK] Detectando tendência...")
                    trend = self.detect_trend(indicators)
                    print(f"[CHK] ✅ Tendência: {trend}")

                    print("[CHK] Detectando condição de mercado...")
                    market_condition = self.detect_market_condition(indicators)
                    print(f"[CHK] ✅ Condição: {market_condition.condition}")

                    print("[CHK] Gerando sinal...")
                    signal, score = self.generate_signal(
                        trend, indicators, candle_info, patterns, bullish_div, bearish_div
                    )
                    print(f"[CHK] ✅ Sinal gerado: {signal} (score: {score.final_score:.1f})")

                    # === SEMPRE LOGA (porque force_all_minutes = True) ===
                    print("[CHK] Registrando log...")
                    self.print_signal_log(
                        now, signal, score, trend, market_condition,
                        indicators, candle_info, patterns, bullish_div, bearish_div
                    )
                  
                    self.signal_emitted_this_candle = True  # bloqueia mais de 1 por candle
                    print("[CHK] Sinal marcado como emitido")

                    if self.on_signal_callback:
                        print("[CHK] Chamando callback...")
                        self.on_signal_callback({
                            "signal": signal,
                            "timestamp": now,
                            "score": score,
                            "market_condition": market_condition,
                            "has_pattern": len(patterns) > 0,
                            "has_divergence": bullish_div or bearish_div,
                            "base_candle_time": self.current_candle_time,
                            "target_candle_time": self.current_candle_time + timedelta(minutes=1),
                        })

                time.sleep(0.5)

        except KeyboardInterrupt:
            print("\n⏹️  Engine interrompida pelo usuário.")
        except Exception as e:
            print(f"\n❌ ERRO INESPERADO: {e}")
            import traceback
            traceback.print_exc()