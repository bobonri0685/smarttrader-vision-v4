# src/processing/image_processor.py
import cv2
import numpy as np
import json
from dataclasses import dataclass
from typing import Tuple, List, Literal, Dict, Optional
from pathlib import Path

@dataclass
class CandleColorRange:
    """Faixas de cor para candles em HSV."""
    green_lower: Tuple[int, int, int] = (40, 40, 40)
    green_upper: Tuple[int, int, int] = (90, 255, 255)
    red_lower1: Tuple[int, int, int] = (0, 50, 50)
    red_upper1: Tuple[int, int, int] = (10, 255, 255)
    red_lower2: Tuple[int, int, int] = (170, 50, 50)
    red_upper2: Tuple[int, int, int] = (180, 255, 255)

CandleType = Literal["bull", "bear", "neutral"]

@dataclass
class CandleDetectionConfig:
    body_threshold_ratio: float = 0.3
    min_run_ratio: float = 0.6
    min_body_lines: int = 3
    max_body_gap: int = 1

default_candle_config = CandleDetectionConfig()

@dataclass
class SyntheticCandle:
    index: int
    x_center: int
    open: float
    high: float
    low: float
    close: float
    ctype: CandleType

# Arquivo de calibração de preço
CALIBRATION_FILE = Path("price_calibration.json")

# -------------------------
# FUNÇÕES AUXILIARES (module-level)
# -------------------------
def _find_candle_columns(mask: np.ndarray, min_height: int = 5) -> List[Tuple[int, int]]:
    """
    Detecta colunas/segmentos horizontais na máscara binária que representam candles.
    Retorna lista de tuplas (x_start, x_end).
    """
    if mask is None:
        return []

    h, w = mask.shape
    candle_columns = []
    in_candle = False
    start_x = 0

    # Para cada coluna, conta pixels não zero (vertical)
    for x in range(w):
        column = mask[:, x]
        nonzero = np.count_nonzero(column)
        if nonzero >= min_height:
            if not in_candle:
                in_candle = True
                start_x = x
        else:
            if in_candle:
                in_candle = False
                candle_columns.append((start_x, x - 1))
    if in_candle:
        candle_columns.append((start_x, w - 1))

    # Mescla colunas muito próximas (pequenos gaps)
    merged = []
    if candle_columns:
        cur_start, cur_end = candle_columns[0]
        for s, e in candle_columns[1:]:
            if s <= cur_end + 2:  # pequeno gap tolerado
                cur_end = e
            else:
                merged.append((cur_start, cur_end))
                cur_start, cur_end = s, e
        merged.append((cur_start, cur_end))
    return merged

def _extract_candle_from_region(x_start: int, x_end: int,
                                mask_green: np.ndarray, mask_red: np.ndarray,
                                config: CandleDetectionConfig) -> Dict:
    """
    Extrai propriedades do candle em uma região (x_start..x_end).
    Retorna um dict com chaves: x_start, x_end, x_center, y_top, y_bottom,
    y_top_body, y_bottom_body, type.
    """
    h, w_total = mask_green.shape
    width = x_end - x_start + 1
    x_center = (x_start + x_end) // 2

    # Slices da região
    green_slice = mask_green[:, x_start:x_end+1]
    red_slice = mask_red[:, x_start:x_end+1]
    combined_slice = cv2.bitwise_or(green_slice, red_slice)

    # Projeção vertical: quantos pixels por linha na região
    row_counts = np.count_nonzero(combined_slice, axis=1)
    rows_nonzero = np.where(row_counts > 0)[0]

    if rows_nonzero.size == 0:
        return {
            "x_start": x_start, "x_end": x_end, "x_center": x_center,
            "y_top": None, "y_bottom": None,
            "y_top_body": None, "y_bottom_body": None,
            "type": "neutral"
        }

    y_top = int(rows_nonzero.min())
    y_bottom = int(rows_nonzero.max())

    # Para identificar o "corpo": linhas dentro de y_top..y_bottom com bastante pixels
    # threshold: min pixels na linha para considerar parte do corpo (proporcional à largura)
    threshold_pixels = max(1, int(width * config.min_run_ratio))

    candidate_body_rows = np.where(row_counts[y_top:y_bottom+1] >= threshold_pixels)[0]
    if candidate_body_rows.size == 0:
        # fallback: tentar utilizar linhas com ao menos 1 pixel
        candidate_body_rows = np.where(row_counts[y_top:y_bottom+1] >= 1)[0]

    # Ajusta índices para referência absoluta
    if candidate_body_rows.size > 0:
        # encontra maior run consecutivo dentro de candidate_body_rows
        runs = []
        run_start = candidate_body_rows[0]
        run_prev = candidate_body_rows[0]
        for r in candidate_body_rows[1:]:
            if r == run_prev + 1:
                run_prev = r
            else:
                runs.append((run_start, run_prev))
                run_start = r
                run_prev = r
        runs.append((run_start, run_prev))
        # escolhe maior run
        best_run = max(runs, key=lambda rr: rr[1] - rr[0])
        y_top_body = y_top + int(best_run[0])
        y_bottom_body = y_top + int(best_run[1])
    else:
        y_top_body = None
        y_bottom_body = None

    # Determina tipo pelo corpo (ou pela região central)
    # Conta pixels verdes vs vermelhos na região do corpo se existir, senão na região completa
    if y_top_body is not None and y_bottom_body is not None:
        green_count = int(np.count_nonzero(green_slice[y_top_body - y_top:y_bottom_body - y_top + 1, :]))
        red_count = int(np.count_nonzero(red_slice[y_top_body - y_top:y_bottom_body - y_top + 1, :]))
    else:
        green_count = int(np.count_nonzero(green_slice))
        red_count = int(np.count_nonzero(red_slice))

    if green_count > red_count:
        ctype = "bull"
    elif red_count > green_count:
        ctype = "bear"
    else:
        ctype = "neutral"

    return {
        "x_start": int(x_start),
        "x_end": int(x_end),
        "x_center": int(x_center),
        "y_top": int(y_top),
        "y_bottom": int(y_bottom),
        "y_top_body": (int(y_top_body) if y_top_body is not None else None),
        "y_bottom_body": (int(y_bottom_body) if y_bottom_body is not None else None),
        "type": ctype
    }

# -------------------------
# CLASSE PRINCIPAL
# -------------------------
class ImageProcessor:
    def __init__(self, color_range: CandleColorRange | None = None):
        self.color_range = color_range or CandleColorRange()

    # === MÉTODOS ORIGINAIS (mantidos) ===
    def detect_candle_colors(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cr = self.color_range

        mask_green = cv2.inRange(hsv, cr.green_lower, cr.green_upper)
        mask_red1 = cv2.inRange(hsv, cr.red_lower1, cr.red_upper1)
        mask_red2 = cv2.inRange(hsv, cr.red_lower2, cr.red_upper2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        kernel = np.ones((3, 3), np.uint8)
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel, iterations=1)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask_green, mask_red

    def highlight_candles(self, frame: np.ndarray) -> np.ndarray:
        mask_green, mask_red = self.detect_candle_colors(frame)
        green_highlight = cv2.bitwise_and(frame, frame, mask=mask_green)
        red_highlight = cv2.bitwise_and(frame, frame, mask=mask_red)
        combined = cv2.addWeighted(green_highlight, 1.0, red_highlight, 1.0, 0)
        gray_bg = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(gray_bg, 0.3, combined, 0.7, 0)

    def extract_candles(self, frame: np.ndarray, min_height: int = 5,
                        config: CandleDetectionConfig = default_candle_config) -> List[Dict]:
        try:
            if frame is None:
                print("[EXCEÇÃO] frame is None")
                return []

            mask_green, mask_red = self.detect_candle_colors(frame)
            if mask_green is None or mask_red is None:
                print("[ERRO] Máscaras de cor não foram geradas corretamente.")
                return []

            mask_combined = cv2.bitwise_or(mask_green, mask_red)
            candle_columns = _find_candle_columns(mask_combined, min_height=min_height)

            if not candle_columns:
                print("[ERRO] Nenhuma coluna de candle detectada.")
                return []

            candles = []
            for idx, (x_start, x_end) in enumerate(candle_columns):
                width = x_end - x_start + 1
                adaptive_ratio = max(0.35, min(0.75, 0.3 + (width * 0.02)))

                temp_config = CandleDetectionConfig(
                    min_run_ratio=adaptive_ratio,
                    min_body_lines=config.min_body_lines,
                    max_body_gap=config.max_body_gap
                )

                candle_info = _extract_candle_from_region(x_start, x_end, mask_green, mask_red, config=temp_config)
                if candle_info["y_top"] is not None:
                    candles.append(candle_info)
                else:
                    print(f"[AVISO] Candle na coluna {idx} ({x_start}-{x_end}) não possui y_top definido.")

            if not candles:
                print("[ERRO] Nenhum candle válido extraído após análise das colunas.")
            else:
                print(f"[INFO] {len(candles)} candles extraídos com sucesso.")

            return candles

        except Exception as e:
            print(f"[EXCEÇÃO] Erro durante extração de candles: {e}")
            return []

    def draw_candles_overlay(self, frame: np.ndarray, candles: List[Dict]) -> np.ndarray:
        out = frame.copy()
        for c in candles:
            color = (0, 255, 0) if c["type"] == "bull" else (0, 0, 255) if c["type"] == "bear" else (255, 255, 0)
            cv2.rectangle(out, (c["x_start"], c["y_top"]), (c["x_end"], c["y_bottom"]), color, 1)
            cv2.line(out, (c["x_center"], c["y_top"]), (c["x_center"], c["y_bottom"]), color, 1)
            if c["y_top_body"] is not None and c["y_bottom_body"] is not None:
                cv2.rectangle(out, (c["x_start"], c["y_top_body"]), (c["x_end"], c["y_bottom_body"]), (0, 255, 255), 2)
        return out

    def extract_synthetic_ohlc(self, frame: np.ndarray, min_height: int = 5,
                               config: CandleDetectionConfig = default_candle_config) -> List[SyntheticCandle]:
        h, w, _ = frame.shape
        raw_candles = self.extract_candles(frame, min_height=min_height, config=config)
        raw_candles.sort(key=lambda c: c["x_center"])

        synthetic = []
        for idx, c in enumerate(raw_candles):
            yt = c["y_top"]
            yb = c["y_bottom"]
            yt_body = c["y_top_body"]
            yb_body = c["y_bottom_body"]
            ctype = c["type"]
            xc = c["x_center"]

            # proteção de índices caso valores None
            if yt is None or yb is None:
                continue
            if yt_body is None or yb_body is None:
                # fallback simples: dividir em 4 partes para aproximar o corpo
                yt_body = int((yt + yb) / 2 - (yb - yt) * 0.1)
                yb_body = int((yt + yb) / 2 + (yb - yt) * 0.1)

            high_n = 1.0 - (yt / (h - 1))
            low_n = 1.0 - (yb / (h - 1))
            top_body_n = 1.0 - (yt_body / (h - 1))
            bottom_body_n = 1.0 - (yb_body / (h - 1))

            if ctype == "bull":
                open_n = bottom_body_n
                close_n = top_body_n
            elif ctype == "bear":
                open_n = top_body_n
                close_n = bottom_body_n
            else:
                mid = (top_body_n + bottom_body_n) / 2.0
                open_n = close_n = mid

            synthetic.append(SyntheticCandle(
                index=idx, x_center=xc, open=open_n, high=high_n,
                low=low_n, close=close_n, ctype=ctype
            ))

        return synthetic

    # === NOVO: CONVERSÃO DE PREÇO REAL ===
    def normalized_to_real_price(self, normalized: float) -> float:
        """
        Converte valor normalizado (0.0 a 1.0) para preço real usando calibração.
        """
        if not CALIBRATION_FILE.exists():
            print("Aviso: Arquivo price_calibration.json não encontrado. Usando fallback.")
            return round(normalized * 10000, 5)  # fallback genérico

        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                calib = json.load(f)

            price_range = calib["price_top"] - calib["price_bottom"]
            pixel_range = calib["y_bottom"] - calib["y_top"]
            if pixel_range == 0:
                return calib["price_bottom"]

            # Inverte Y: 0.0 = topo, 1.0 = fundo
            price = calib["price_bottom"] + (1.0 - normalized) * price_range
            return round(price, 5)

        except Exception as e:
            print(f"Erro ao carregar calibração de preço: {e}")
            return round(normalized * 10000, 5)

    def get_real_ohlc(self, frame: np.ndarray) -> List[Dict]:
        """
        Retorna OHLC com preços reais (em vez de normalizados).
        """
        synthetic = self.extract_synthetic_ohlc(frame)
        real_candles = []
        for c in synthetic:
            real_candles.append({
                "index": c.index,
                "open": self.normalized_to_real_price(c.open),
                "high": self.normalized_to_real_price(c.high),
                "low": self.normalized_to_real_price(c.low),
                "close": self.normalized_to_real_price(c.close),
                "type": c.ctype
            })
        return real_candles

    def verificar_tamanho_candles(self, frame: np.ndarray) -> None:
        """
        Detecta candles verdes e vermelhos no frame, imprime a área de cada candle
        e exibe a imagem com retângulos desenhados ao redor dos candles detectados.
        """
        if frame is None:
            print("[ERRO] frame is None")
            return

        # Converte para HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Máscaras para verde e vermelho (ajuste se necessário)
        mask_green = cv2.inRange(hsv, self.color_range.green_lower, self.color_range.green_upper)
        mask_red1 = cv2.inRange(hsv, self.color_range.red_lower1, self.color_range.red_upper1)
        mask_red2 = cv2.inRange(hsv, self.color_range.red_lower2, self.color_range.red_upper2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        # Combina as máscaras
        mask = cv2.bitwise_or(mask_green, mask_red)

        # Encontra contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Copia do frame para desenhar
        output = frame.copy()

        print("Candles detectados e suas áreas:")
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 0:
                x, y, w, h = cv2.boundingRect(contour)
                # Desenha retângulo
                cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 255), 2)
                print(f"Candle {i+1}: Área = {area:.2f} pixels")

        # Exibe a imagem com retângulos
        cv2.imshow("Verificação de tamanho dos candles", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()