# calibrate_price.py
"""
Script para calibrar o eixo de preço com apenas 2 cliques.
Execute uma vez por gráfico.
"""

import cv2
import json
from datetime import datetime
from src.capture.screen_capture import ScreenCapture

def calibrate():
    print("=== CALIBRAÇÃO DE PREÇO ===")
    print("1. Clique no preço MAIS ALTO visível no gráfico")
    print("2. Digite o valor exato (ex: 1.09234)")
    print("3. Clique no preço MAIS BAIXO visível")
    print("4. Digite o valor")
    print("→ Arquivo 'price_calibration.json' será criado\n")

    cap = ScreenCapture()
    frame = cap.grab().copy()

    points = []
    prices = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
            cv2.putText(frame, f"Ponto {len(points)}", (x + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow("Calibração de Preço", frame)

            price = input(f"Digite o preço para o ponto em Y={y}: ").strip().replace(",", ".")
            try:
                prices.append(float(price))
                print(f"   Registrado: Y={y} → {prices[-1]}")
            except:
                print("   Valor inválido!")
                points.pop()
                prices.pop()

    cv2.namedWindow("Calibração de Preço", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibração de Preço", mouse_callback)
    cv2.imshow("Calibração de Preço", frame)
    print("Clique em 2 pontos no eixo de preço (alto → baixo)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(points) != 2 or len(prices) != 2:
        print("Calibração cancelada.")
        return

    y_top, y_bottom = sorted([p[1] for p in points])
    price_top = max(prices)
    price_bottom = min(prices)

    calibration = {
        "y_top": int(y_top),
        "y_bottom": int(y_bottom),
        "price_top": price_top,
        "price_bottom": price_bottom,
        "calibrated_at": datetime.now().isoformat(),
        "note": "Calibrado manualmente com 2 cliques"
    }

    with open("price_calibration.json", "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=4)

    print("\nCALIBRAÇÃO CONCLUÍDA E SALVA!")
    print(f"price_calibration.json criado com sucesso")
    print(f"Topo: {price_top} → pixel {y_top}")
    print(f"Base: {price_bottom} → pixel {y_bottom}")

if __name__ == "__main__":
    calibrate()