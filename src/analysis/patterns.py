"""
Módulo de Detecção de Padrões de Candlestick

Implementa detecção de padrões clássicos de candlestick para análise técnica em opções binárias.
Suporta padrões de reversão de alta, reversão de baixa e indecisão.

Autor: SmartTrader Vision
Data: 2025
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Literal, Optional
import numpy as np


PatternType = Literal["bullish", "bearish", "neutral"]


@dataclass
class Pattern:
    """
    Representa um padrão de candlestick detectado.
    """
    name: str
    type: PatternType
    confidence: float  # 0-100
    index: int
    description: str = ""
    
    def __repr__(self) -> str:
        return f"Pattern({self.name}, {self.type}, conf={self.confidence:.1f}%, idx={self.index})"


@dataclass
class PatternConfig:
    """
    Configurações para detecção de padrões.
    """
    price_tolerance: float = 0.1
    body_shadow_ratio: float = 2.0
    small_body_ratio: float = 0.3
    doji_body_ratio: float = 0.05
    engulfing_threshold: float = 0.7
    piercing_threshold: float = 0.5


default_config = PatternConfig()


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def body_size(candle: Dict) -> float:
    return abs(candle['close'] - candle['open'])


def upper_shadow(candle: Dict) -> float:
    return candle['high'] - max(candle['open'], candle['close'])


def lower_shadow(candle: Dict) -> float:
    return min(candle['open'], candle['close']) - candle['low']


def total_range(candle: Dict) -> float:
    return candle['high'] - candle['low']


def is_bullish(candle: Dict) -> bool:
    return candle['close'] > candle['open']


def is_bearish(candle: Dict) -> bool:
    return candle['close'] < candle['open']


def is_small_body(candle: Dict, config: PatternConfig = default_config) -> bool:
    body = body_size(candle)
    total = total_range(candle)
    if total == 0:
        return True
    return (body / total) < config.small_body_ratio


# =============================================================================
# PADRÕES DE REVERSÃO DE ALTA
# =============================================================================

def is_hammer(candle: Dict, config: PatternConfig = default_config) -> Optional[Pattern]:
    body = body_size(candle)
    lower_sh = lower_shadow(candle)
    upper_sh = upper_shadow(candle)
    total = total_range(candle)
    
    if total == 0 or body == 0:
        return None
    
    if lower_sh < (body * config.body_shadow_ratio):
        return None
    
    if upper_sh > (body * 0.5):
        return None
    
    body_position = (max(candle['open'], candle['close']) - candle['low']) / total
    if body_position < 0.6:
        return None
    
    confidence = min(95, 60 + (lower_sh / body) * 5)
    
    return Pattern(
        name="Hammer",
        type="bullish",
        confidence=confidence,
        index=0,
        description="Martelo - Reversão de baixa para alta"
    )


def is_piercing_line(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 2:
        return None
    
    prev = candles[-2]
    curr = candles[-1]
    
    if not is_bearish(prev) or not is_bullish(curr):
        return None
    
    if curr['open'] >= prev['close']:
        return None
    
    prev_midpoint = (prev['open'] + prev['close']) / 2
    if curr['close'] <= prev_midpoint:
        return None
    
    penetration = (curr['close'] - prev['close']) / (prev['open'] - prev['close'])
    confidence = min(95, 50 + penetration * 50)
    
    return Pattern(
        name="Piercing Line",
        type="bullish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Linha Perfurante - Reversão de baixa para alta"
    )


def is_morning_star(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 3:
        return None
    
    first = candles[-3]
    middle = candles[-2]
    last = candles[-1]
    
    if not is_bearish(first) or not is_small_body(middle, config) or not is_bullish(last):
        return None
    
    has_gap_down = middle['open'] < first['close']
    first_midpoint = (first['open'] + first['close']) / 2
    if last['close'] <= first_midpoint:
        return None
    
    recovery = (last['close'] - first['close']) / (first['open'] - first['close'])
    confidence = 60 + recovery * 25
    if has_gap_down:
        confidence += 10
    confidence = min(95, confidence)
    
    return Pattern(
        name="Morning Star",
        type="bullish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Estrela da Manhã - Reversão forte de baixa para alta"
    )


def is_bullish_engulfing(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 2:
        return None
    
    prev = candles[-2]
    curr = candles[-1]
    
    if not is_bearish(prev) or not is_bullish(curr):
        return None
    
    if curr['open'] >= prev['close'] or curr['close'] <= prev['open']:
        return None
    
    prev_body = body_size(prev)
    curr_body = body_size(curr)
    if prev_body == 0:
        return None
    
    engulfing_ratio = curr_body / prev_body
    if engulfing_ratio < config.engulfing_threshold:
        return None
    
    confidence = min(95, 50 + engulfing_ratio * 30)
    
    return Pattern(
        name="Bullish Engulfing",
        type="bullish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Engolfo de Alta - Reversão de baixa para alta"
    )


# =============================================================================
# PADRÕES DE REVERSÃO DE BAIXA
# =============================================================================

def is_shooting_star(candle: Dict, config: PatternConfig = default_config) -> Optional[Pattern]:
    body = body_size(candle)
    upper_sh = upper_shadow(candle)
    lower_sh = lower_shadow(candle)
    total = total_range(candle)
    
    if total == 0 or body == 0:
        return None
    
    if upper_sh < (body * config.body_shadow_ratio):
        return None
    
    if lower_sh > (body * 0.5):
        return None
    
    body_position = (candle['high'] - min(candle['open'], candle['close'])) / total
    if body_position < 0.6:
        return None
    
    confidence = min(95, 60 + (upper_sh / body) * 5)
    
    return Pattern(
        name="Shooting Star",
        type="bearish",
        confidence=confidence,
        index=0,
        description="Estrela Cadente - Reversão de alta para baixa"
    )


def is_dark_cloud_cover(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    """
    Detecta padrão Dark Cloud Cover (Nuvem Negra).
    """
    if len(candles) < 2:
        return None
    
    prev = candles[-2]
    curr = candles[-1]
    
    if not is_bullish(prev) or not is_bearish(curr):
        return None
    
    if curr['open'] <= prev['high']:
        return None
    
    prev_midpoint = (prev['open'] + prev['close']) / 2
    if curr['close'] >= prev_midpoint:
        return None
    
    penetration = (prev['close'] - curr['close']) / (prev['close'] - prev['open'])
    confidence = min(95, 50 + penetration * 50)
    
    return Pattern(
        name="Dark Cloud Cover",
        type="bearish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Nuvem Negra - Reversão de alta para baixa"
    )


def is_evening_star(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 3:
        return None
    
    first = candles[-3]
    middle = candles[-2]
    last = candles[-1]
    
    if not is_bullish(first) or not is_small_body(middle, config) or not is_bearish(last):
        return None
    
    has_gap_up = middle['open'] > first['close']
    first_midpoint = (first['open'] + first['close']) / 2
    if last['close'] >= first_midpoint:
        return None
    
    decline = (first['close'] - last['close']) / (first['close'] - first['open'])
    confidence = 60 + decline * 25
    if has_gap_up:
        confidence += 10
    confidence = min(95, confidence)
    
    return Pattern(
        name="Evening Star",
        type="bearish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Estrela da Noite - Reversão forte de alta para baixa"
    )


def is_bearish_engulfing(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 2:
        return None
    
    prev = candles[-2]
    curr = candles[-1]
    
    if not is_bullish(prev) or not is_bearish(curr):
        return None
    
    if curr['open'] <= prev['close'] or curr['close'] >= prev['open']:
        return None
    
    prev_body = body_size(prev)
    curr_body = body_size(curr)
    if prev_body == 0:
        return None
    
    engulfing_ratio = curr_body / prev_body
    if engulfing_ratio < config.engulfing_threshold:
        return None
    
    confidence = min(95, 50 + engulfing_ratio * 30)
    
    return Pattern(
        name="Bearish Engulfing",
        type="bearish",
        confidence=confidence,
        index=len(candles) - 1,
        description="Engolfo de Baixa - Reversão de alta para baixa"
    )


# =============================================================================
# PADRÕES DE INDECISÃO
# =============================================================================

def is_doji(candle: Dict, config: PatternConfig = default_config) -> Optional[Pattern]:
    body = body_size(candle)
    total = total_range(candle)
    
    if total == 0:
        return None
    
    body_ratio = body / total
    if body_ratio > config.doji_body_ratio:
        return None
    
    confidence = max(70, min(95, 100 - (body_ratio / config.doji_body_ratio) * 30))
    
    upper_sh = upper_shadow(candle)
    lower_sh = lower_shadow(candle)
    
    doji_type = "Doji"
    if upper_sh > lower_sh * 2:
        doji_type = "Dragonfly Doji"
    elif lower_sh > upper_sh * 2:
        doji_type = "Gravestone Doji"
    elif abs(upper_sh - lower_sh) / total < 0.1:
        doji_type = "Long-Legged Doji"
    
    return Pattern(
        name=doji_type,
        type="neutral",
        confidence=confidence,
        index=0,
        description=f"{doji_type} - Indecisão do mercado"
    )


def is_harami(candles: List[Dict], config: PatternConfig = default_config) -> Optional[Pattern]:
    if len(candles) < 2:
        return None
    
    prev = candles[-2]
    curr = candles[-1]
    
    prev_body = body_size(prev)
    if prev_body == 0:
        return None
    
    prev_high_body = max(prev['open'], prev['close'])
    prev_low_body = min(prev['open'], prev['close'])
    curr_high_body = max(curr['open'], curr['close'])
    curr_low_body = min(curr['open'], curr['close'])
    
    if curr_low_body < prev_low_body or curr_high_body > prev_high_body:
        return None
    
    curr_body = body_size(curr)
    size_ratio = curr_body / prev_body
    if size_ratio > 0.5:
        return None
    
    if is_bearish(prev):
        pattern_type: PatternType = "bullish"
        name = "Bullish Harami"
        description = "Harami de Alta - Possível reversão de baixa para alta"
    else:
        pattern_type = "bearish"
        name = "Bearish Harami"
        description = "Harami de Baixa - Possível reversão de alta para baixa"
    
    confidence = min(90, 50 + (1 - size_ratio) * 50)
    
    return Pattern(
        name=name,
        type=pattern_type,
        confidence=confidence,
        index=len(candles) - 1,
        description=description
    )


# =============================================================================
# FUNÇÃO PRINCIPAL DE DETECÇÃO
# =============================================================================

def detect_patterns(
    candles: List[Dict],
    config: PatternConfig = default_config,
    min_confidence: float = 50.0
) -> List[Pattern]:
    if not candles:
        raise ValueError("Lista de candles não pode estar vazia")
    
    required_fields = ['open', 'high', 'low', 'close']
    for i, candle in enumerate(candles):
        for field in required_fields:
            if field not in candle:
                raise ValueError(f"Candle {i} não possui campo '{field}'")
    
    detected_patterns: List[Pattern] = []
    
    # Padrões de 1 candle
    for i, candle in enumerate(candles):
        for detector in (is_hammer, is_shooting_star, is_doji):
            pattern = detector(candle, config)
            if pattern and pattern.confidence >= min_confidence:
                pattern.index = i
                detected_patterns.append(pattern)
    
    # Padrões de 2 candles
    if len(candles) >= 2:
        for i in range(1, len(candles)):
            window = candles[i-1:i+1]
            for detector in (is_piercing_line, is_dark_cloud_cover, is_bullish_engulfing, is_bearish_engulfing, is_harami):
                pattern = detector(window, config)
                if pattern and pattern.confidence >= min_confidence:
                    pattern.index = i
                    detected_patterns.append(pattern)
    
    # Padrões de 3 candles
    if len(candles) >= 3:
        for i in range(2, len(candles)):
            window = candles[i-2:i+1]
            for detector in (is_morning_star, is_evening_star):
                pattern = detector(window, config)
                if pattern and pattern.confidence >= min_confidence:
                    pattern.index = i
                    detected_patterns.append(pattern)
    
    # Remover duplicatas no mesmo índice (mantém o de maior confiança)
    seen = {}
    for p in detected_patterns:
        if p.index not in seen or p.confidence > seen[p.index].confidence:
            seen[p.index] = p
    
    final_patterns = list(seen.values())
    final_patterns.sort(key=lambda p: p.index)
    
    return final_patterns


def get_pattern_summary(patterns: List[Pattern]) -> Dict[str, int]:
    summary = {"total": len(patterns), "bullish": 0, "bearish": 0, "neutral": 0}
    for pattern in patterns:
        summary[pattern.type] += 1
    return summary


def filter_patterns_by_type(patterns: List[Pattern], pattern_type: PatternType) -> List[Pattern]:
    return [p for p in patterns if p.type == pattern_type]


def get_latest_pattern(patterns: List[Pattern]) -> Optional[Pattern]:
    if not patterns:
        return None
    return max(patterns, key=lambda p: p.index)