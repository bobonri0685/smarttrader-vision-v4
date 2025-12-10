import time
from typing import Optional, Tuple

import mss
import numpy as np
import cv2

from src.utils.config import capture_config, save_config, load_config


class ScreenCapture:
    def __init__(
        self,
        monitor: Optional[int] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
    ):
        """
        monitor: índice do monitor (1 = principal)
        region: (left, top, width, height) em pixels. Se None, usa config global.
        """
        # carregar config do arquivo, se existir
        load_config()

        self.sct = mss.mss()
        self.monitor_index = monitor if monitor is not None else capture_config.monitor
        self.region = region if region is not None else capture_config.region

    def _get_monitor_bbox(self) -> dict:
        """
        Retorna o bounding box do monitor ou da região configurada no formato que o mss usa.
        """
        if self.region is not None:
            left, top, width, height = self.region
            return {"left": left, "top": top, "width": width, "height": height}

        monitors = self.sct.monitors
        if self.monitor_index >= len(monitors):
            raise ValueError(
                f"Monitor {self.monitor_index} não existe. Monitores disponíveis: {len(monitors) - 1}"
            )

        return monitors[self.monitor_index]

    def grab(self):
        """
        Captura uma imagem da tela (ou região) e retorna como numpy array em BGR.
        """
        bbox = self._get_monitor_bbox()
        img = self.sct.grab(bbox)
        frame = np.array(img)[:, :, :3]
        return frame

    def grab_loop(self, callback, interval_seconds: Optional[float] = None):
        """
        Loop contínuo de captura.
        callback: função que recebe um frame (numpy array) a cada captura.
        """
        interval = interval_seconds if interval_seconds is not None else capture_config.interval_seconds
        try:
            while True:
                frame = self.grab()
                callback(frame)
                time.sleep(interval)
        except KeyboardInterrupt:
            print("Loop de captura interrompido pelo usuário.")


# ---------------------------
# Seleção de região na tela
# ---------------------------

_selection_state = {
    "selecting": False,
    "start": None,
    "end": None,
    "current_frame": None,
}


def _mouse_callback(event, x, y, flags, param):
    """
    Callback do mouse para selecionar região na janela OpenCV.
    """
    global _selection_state

    if event == cv2.EVENT_LBUTTONDOWN:
        _selection_state["selecting"] = True
        _selection_state["start"] = (x, y)
        _selection_state["end"] = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and _selection_state["selecting"]:
        _selection_state["end"] = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        _selection_state["selecting"] = False
        _selection_state["end"] = (x, y)


def select_region_and_save():
    """
    Abre uma janela com a tela e permite selecionar uma região.
    - Clique e arraste com o botão esquerdo do mouse para marcar.
    - Solte para fixar.
    - Pressione 's' para salvar a região.
    - Pressione 'q' para sair sem salvar.
    """
    global _selection_state

    cap = ScreenCapture()  # usa monitor + region do config
    window_name = "Selecione a região do gráfico (arraste com o mouse)"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _mouse_callback)

    print("Instruções:")
    print("- Clique e arraste com o botão esquerdo para marcar a região.")
    print("- Solte o botão para finalizar a seleção.")
    print("- Pressione 's' para salvar a região selecionada.")
    print("- Pressione 'q' para sair.")

    selected_region = None

    while True:
        frame = cap.sct.grab(cap.sct.monitors[capture_config.monitor])
        frame = np.array(frame)[:, :, :3]
        _selection_state["current_frame"] = frame.copy()

        display_frame = frame.copy()

        if _selection_state["start"] and _selection_state["end"]:
            x1, y1 = _selection_state["start"]
            x2, y2 = _selection_state["end"]
            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Saindo sem salvar região.")
            break

        if key == ord("s"):
            if _selection_state["start"] and _selection_state["end"]:
                x1, y1 = _selection_state["start"]
                x2, y2 = _selection_state["end"]
                left = min(x1, x2)
                top = min(y1, y2)
                width = abs(x2 - x1)
                height = abs(y2 - y1)

                if width > 10 and height > 10:
                    selected_region = (left, top, width, height)
                    capture_config.region = selected_region
                    save_config()
                    print(f"Região salva: {selected_region}")
                    break
                else:
                    print("Região muito pequena, selecione novamente.")

    cv2.destroyAllWindows()
    return selected_region


# ---------------------------
# Testes
# ---------------------------

def test_show_live_capture():
    cap = ScreenCapture()
    print("Iniciando captura de tela. Pressione 'q' na janela para sair.")
    while True:
        frame = cap.grab()
        cv2.imshow("SmartTrader Vision - Captura de Tela", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def test_capture_and_save(filename: str = "screenshot_test.png"):
    cap = ScreenCapture()
    frame = cap.grab()
    cv2.imwrite(filename, frame)
    print(f"Screenshot salva em: {filename}")