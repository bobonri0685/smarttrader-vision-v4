#!/usr/bin/env python3
"""
SmartTrader Vision - Sistema Profissional de Análise Técnica Visual
Versão 5.0 - Motor de Sinais Aprimorado

Sistema de análise técnica em tempo real para trading de opções binárias
com detecção visual de candles, 7 indicadores técnicos, 9 padrões de candlestick,
sistema de scoring avançado e métricas de performance.

Autor: SmartTrader Vision Team
Data: Dezembro 2024
"""

import os
import sys
import time
import json
import logging
from datetime import datetime
from typing import Optional
from pathlib import Path
import signal as sys_signal

# Imports locais com estrutura de pacotes Python
try:
    from src.capture.screen_capture import ScreenCapture, select_region_and_save
    from src.processing.image_processor import ImageProcessor
    from src.signals.engine_1m import SignalEngine1M
    from src.utils.config import load_config, save_config, capture_config
except ImportError as e:
    print(f"❌ ERRO DE IMPORTAÇÃO: {e}")
    print("Certifique-se de que a estrutura de pacotes está correta.")
    print("Execute a partir da raiz do projeto com: python main.py")
    sys.exit(1)


# ====
# CONFIGURAÇÕES GLOBAIS
# ====

VERSION = "2.0.0"
APP_NAME = "SmartTrader Vision"
LOG_DIR = Path("./logs")
METRICS_DIR = Path("./metrics")
CONFIG_FILE = "config.json"

# Criar diretórios necessários
LOG_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)


# ====
# SISTEMA DE LOGGING
# ====

def setup_logging(debug_mode: bool = False) -> logging.Logger:
    """
    Configura sistema de logging estruturado (arquivo + console).
    
    Args:
    debug_mode: Se True, habilita nível DEBUG
    
    Returns:
    Logger configurado
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"smarttrader_{timestamp}.log"
    
    # Configurar formato
    log_format = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    # Configurar nível
    level = logging.DEBUG if debug_mode else logging.INFO
    
    # Configurar handlers
    logging.basicConfig(
        level=level,
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(APP_NAME)
    logger.info(f"Sistema de logging inicializado: {log_file}")
    
    return logger


# ====
# BANNER E UI
# ====

def print_banner():
    """Exibe banner ASCII do SmartTrader Vision."""
    banner = f"""
{'=' * 80}
   ____ __  __    _    ____ ____ ____ ____    _    ____  ____ ____  
  / ____|  \/  |  / \  |  _ \_   _|_   _|  _ \    / \  |  _ \| ____|  _ \ 
  \___ \| |\/| | / _ \ | |_) || |   | | | |_) |  / _ \ | | | |  _| | |_) |
   ___) | |  | |/ ___ \|  _ < | |   | | |  _ <  / ___ \| |_| | |___|  _ < 
  |____/|_|  |_/_/   \_\_| \_\|_|   |_| |_| \_\/_/   \_\____/|____|_| \_\
    
    VISION - Sistema de Análise Técnica Visual
{'=' * 80}
  Versão: {VERSION}
  Sistema: Análise técnica em tempo real para opções binárias
  Motor: 7 indicadores + 9 padrões + Scoring avançado + Divergências
{'=' * 80}
"""
    print(banner)


def print_section_header(title: str, emoji: str = "📊"):
    """Imprime cabeçalho de seção visual."""
    print(f"\n{emoji} {title}")
    print("─" * 80)


def print_config_info():
    """Exibe informações de configuração do sistema."""
    print_section_header("CONFIGURAÇÕES DO SISTEMA", "⚙️")
    
    if capture_config.region:
        left, top, width, height = capture_config.region
        print(f"  📺 Região de captura: ({left}, {top}) | {width}x{height}px")
    else:
        print(f"  📺 Região de captura: Monitor {capture_config.monitor} (tela completa)")
    
    print(f"  ⏱️  Intervalo de captura: {capture_config.interval_seconds}s")
    print(f"  📁 Diretório de logs: {LOG_DIR.absolute()}")
    print(f"  📊 Diretório de métricas: {METRICS_DIR.absolute()}")
    print()


def print_welcome_message():
    """Mensagem de boas-vindas e instruções."""
    print_section_header("BEM-VINDO AO SMARTTRADER VISION", "👋")
    print("""
  Este sistema captura e analisa gráficos de trading em tempo real, detectando
  padrões de candlestick, calculando indicadores técnicos e gerando sinais de
  entrada para opções binárias (timeframe 1M).
  
  Recursos principais:
    • 📊 7 indicadores técnicos (EMA, RSI, MACD, Bollinger, Stochastic, ATR, Donchian)
    • 🔍 9 padrões de candlestick (Hammer, Engulfing, Doji, Morning/Evening Star, etc)
    • 🎯 Sistema de scoring 0-100 com classificação de força
    • ⚡ Detecção de divergências RSI vs preço
    • 📈 Métricas avançadas de performance (win rate, profit factor)
    • 🔄 Sincronização com relógio do broker
  
  Requisitos:
    ✓ Gráfico de trading visível na tela
    ✓ Região de captura configurada
    ✓ Conexão com broker (para validação de sinais)
""")


# ====
# MENU PRINCIPAL
# ====

def show_main_menu():
    print_section_header("MENU PRINCIPAL", "📋")
    print("""
  1️⃣  Selecionar/alterar região do gráfico
  2️⃣  Testar captura da região atual
  3️⃣  Testar processamento (detecção de candles por cor)
  4️⃣  Testar extração de candles (retângulos sobre candles)
  5️⃣  Debug: extrair OHLC sintético (1 frame)
  6️⃣  INICIAR MOTOR DE SINAIS 1M (PRODUÇÃO)
  7️⃣  Visualizar métricas salvas
  8️⃣  Configurações avançadas
  9️⃣  Ajuda e documentação
 10️⃣  Calibrar eixo de preço (preços reais)
 11️⃣  Verificar tamanho dos candles
  0️⃣  Sair
""")


# ====
# FUNÇÕES DO MENU
# ====

def option_select_region():
    """Opção 1: Selecionar região de captura."""
    print_section_header("SELEÇÃO DE REGIÃO", "🖼️")
    print("  Instruções:")
    print("  1. Clique e arraste para selecionar a área do gráfico")
    print("  2. Pressione ENTER para confirmar")
    print("  3. Pressione ESC para cancelar")
    print()
    
    try:
        select_region_and_save()
        print("\n✅ Região salva com sucesso!")
    except Exception as e:
        print(f"\n❌ Erro ao selecionar região: {e}")
    
    input("\nPressione ENTER para continuar...")


def option_test_capture():
    """Opção 2: Testar captura."""
    print_section_header("TESTE DE CAPTURA", "📷")
    
    try:
        cap = ScreenCapture()
        print(f"  Região: {capture_config.region or 'Monitor completo'}")
        print("\n  Mostrando captura ao vivo...")
        print("  Pressione 'Q' na janela para sair")
        print()
        
        import cv2
        
        while True:
            frame = cap.grab()
            cv2.imshow("SmartTrader Vision - Captura", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("✅ Teste concluído")
        
    except Exception as e:
        print(f"❌ Erro no teste de captura: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def option_test_processing():
    """Opção 3: Testar processamento."""
    print_section_header("TESTE DE PROCESSAMENTO", "🔍")
    
    try:
        import cv2
        
        cap = ScreenCapture()
        processor = ImageProcessor()
        
        print(f"  Região: {capture_config.region or 'Monitor completo'}")
        print("\n  Mostrando processamento ao vivo...")
        print("  Pressione 'Q' na janela para sair")
        print()
        
        while True:
            frame = cap.grab()
            processed = processor.highlight_candles(frame)
            
            # Combinar imagens lado a lado
            combined = cv2.hconcat([
                cv2.resize(frame, None, fx=0.7, fy=0.7),
                cv2.resize(processed, None, fx=0.7, fy=0.7),
            ])
            
            cv2.imshow("Original (esq) | Candles destacados (dir)", combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("✅ Teste concluído")
        
    except Exception as e:
        print(f"❌ Erro no teste de processamento: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def option_test_extraction():
    """Opção 4: Testar extração de candles."""
    print_section_header("TESTE DE EXTRAÇÃO DE CANDLES", "📊")
    
    try:
        import cv2
        
        cap = ScreenCapture()
        processor = ImageProcessor()
        
        print(f"  Região: {capture_config.region or 'Monitor completo'}")
        print("\n  Mostrando candles detectados...")
        print("  Pressione 'Q' na janela para sair")
        print()
        
        while True:
            frame = cap.grab()
            candles = processor.extract_candles(frame, min_height=5)
            overlay = processor.draw_candles_overlay(frame, candles)
            
            # Combinar imagens
            combined = cv2.hconcat([
                cv2.resize(frame, None, fx=0.7, fy=0.7),
                cv2.resize(overlay, None, fx=0.7, fy=0.7),
            ])
            
            cv2.imshow("Original (esq) | Candles detectados (dir)", combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("✅ Teste concluído")
        
    except Exception as e:
        print(f"❌ Erro no teste de extração: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def option_verificar_tamanho_candles():
    """Opção 11: Verificar tamanho dos candles."""
    print_section_header("VERIFICAÇÃO DE TAMANHO DOS CANDLES", "📏")
    
    try:
        import cv2
        
        cap = ScreenCapture()
        processor = ImageProcessor()
        
        print(f"  Região: {capture_config.region or 'Monitor completo'}")
        print("\n  Capturando frame e verificando tamanho dos candles...")
        print()
        
        frame = cap.grab()
        processor.verificar_tamanho_candles(frame)
        
        print("✅ Verificação concluída")
        
    except Exception as e:
        print(f"❌ Erro na verificação: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def option_debug_ohlc():
    """Opção 5: Debug OHLC sintético."""
    print_section_header("DEBUG - OHLC SINTÉTICO", "🔬")
    
    try:
        import cv2
        
        cap = ScreenCapture()
        processor = ImageProcessor()
        
        print("  Capturando frame e extraindo OHLC sintético...")
        print()
        
        frame = cap.grab()
        candles = processor.extract_candles(frame, min_height=5)
        overlay = processor.draw_candles_overlay(frame, candles)
        synthetic = processor.extract_synthetic_ohlc(frame, min_height=5)
        
        print(f"  ✅ Total de candles sintéticos: {len(synthetic)}")
        print()
        
        if synthetic:
            print("  📊 Primeiros 10 candles:")
            print()
            print("  IDX | TIPO    | OPEN    | HIGH    | LOW    | CLOSE")
            print("  " + "-" * 60)
            
            for sc in synthetic[:10]:
                print(
                    f"  {sc.index:3d} | {sc.ctype:7s} | "
                    f"{sc.open:7.3f} | {sc.high:7.3f} | "
                    f"{sc.low:7.3f} | {sc.close:7.3f}"
                )
        
        cv2.imshow("SmartTrader Vision - Candles Detectados", overlay)
        print("\n  Pressione qualquer tecla na janela para fechar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ Erro no debug OHLC: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def option_start_engine(logger: logging.Logger):
    """Opção 6: Iniciar motor de sinais profissional."""
    print_section_header("MOTOR DE SINAIS 1M - MODO PRODUÇÃO", "🚀")
    
    # Validar região
    if not capture_config.region:
        print("  ❌ ERRO: Região de captura não configurada!")
        print("  Execute a opção 1 do menu para selecionar a região do gráfico.")
        input("\nPressione ENTER para continuar...")
        return
    
    # Configurações do engine
    print("  ⚙️  Configurações do Motor:")
    print()
    print("  📊 Indicadores: EMA(9,21), Donchian(20), RSI(14), MACD(12,26,9)")
    print("    Bollinger(20,2), Stochastic(14,3), ATR(14)")
    print("  🔍 Padrões: 9 padrões de candlestick")
    print("  🎯 Score mínimo: 60/100")
    print("  ⏰ Janela de sinal: 57s-59s (3s antes do fechamento)")
    print("  📈 Sistema de confluência e scoring avançado")
    print()
    
    print("  🎮 Controles:")
    print("    • Ctrl+C para parar o motor")
    print()
    
    try:
        # Criar instâncias
        logger.info("Inicializando componentes...")
        capturer = ScreenCapture()
        processor = ImageProcessor()
        
        # Criar engine com configurações profissionais
        engine = SignalEngine1M(
            capturer=capturer,
            processor=processor,
            ema_rapida=9,
            ema_lenta=21,
            donchian_period=20,
            rsi_period=14,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            bb_period=20,
            bb_std=2.0,
            stoch_k=14,
            stoch_d=3,
            atr_period=14,
            min_candles=50,
            signal_window_start=57,
            signal_window_end=59,
            min_score_threshold=60.0,
            # REMOVIDO: pattern_min_confidence=60.0  # Esse parâmetro não existe no __init__
        )
        
        logger.info("Motor de sinais inicializado com sucesso")
        
        # Variável para controlar salvamento periódico de métricas
        last_metrics_save = time.time()
        metrics_save_interval = 300  # 5 minutos
        
        # Iniciar loop principal
        engine.run_debug_loop()
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Motor interrompido pelo usuário")
        logger.info("Motor de sinais parado pelo usuário")
        
        # Salvar métricas finais
        try:
            save_metrics(engine, logger)
        except Exception as e:
            logger.error(f"Erro ao salvar métricas: {e}")
    
    except Exception as e:
        print(f"\n❌ ERRO CRÍTICO no motor: {e}")
        logger.error(f"Erro crítico: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


def save_metrics(engine: SignalEngine1M, logger: logging.Logger):
    """Salva métricas do engine em arquivo JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_file = METRICS_DIR / f"metrics_{timestamp}.json"
    
    metrics = engine.metrics
    
    metrics_data = {
        "timestamp": timestamp,
        "session_duration": "N/A",  # TODO: calcular duração da sessão
        "total_signals": metrics.total_signals,
        "correct_signals": metrics.correct_signals,
        "wrong_signals": metrics.wrong_signals,
        "win_rate": metrics.get_win_rate(),
        "profit_factor": metrics.get_profit_factor(),
        "by_signal_type": {
            "call": {
                "total": metrics.call_signals,
                "correct": metrics.call_correct,
                "wrong": metrics.call_wrong,
                "win_rate": metrics.get_call_win_rate(),
            },
            "put": {
                "total": metrics.put_signals,
                "correct": metrics.put_correct,
                "wrong": metrics.put_wrong,
                "win_rate": metrics.get_put_win_rate(),
            },
        },
        "by_strength": {
            "strong": {
                "total": metrics.strong_signals,
                "correct": metrics.strong_correct,
                "win_rate": metrics.get_strong_win_rate(),
            },
            "moderate": {
                "total": metrics.moderate_signals,
                "correct": metrics.moderate_correct,
                "win_rate": metrics.get_moderate_win_rate(),
            },
            "weak": {
                "total": metrics.weak_signals,
                "correct": metrics.weak_correct,
                "win_rate": metrics.get_weak_win_rate(),
            },
        },
        "by_market_condition": {
            "trending": {
                "total": metrics.trending_signals,
                "correct": metrics.trending_correct,
                "win_rate": metrics.get_trending_win_rate(),
            },
            "ranging": {
                "total": metrics.ranging_signals,
                "correct": metrics.ranging_correct,
                "win_rate": metrics.get_ranging_win_rate(),
            },
            "volatile": {
                "total": metrics.volatile_signals,
                "correct": metrics.volatile_correct,
                "win_rate": metrics.get_volatile_win_rate(),
            },
        },
        "patterns": {
            "detected": metrics.patterns_detected,
            "correct": metrics.patterns_correct,
        },
        "divergences": {
            "detected": metrics.divergences_detected,
            "correct": metrics.divergences_correct,
        },
    }
    
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)
    
    logger.info(f"Métricas salvas em: {metrics_file}")
    print(f"  💾 Métricas salvas: {metrics_file}")


def option_view_metrics():
    """Opção 7: Visualizar métricas salvas."""
    print_section_header("MÉTRICAS SALVAS", "📊")
    
    # Listar arquivos de métricas
    metric_files = sorted(METRICS_DIR.glob("metrics_*.json"), reverse=True)
    
    if not metric_files:
        print("  ℹ️  Nenhuma métrica salva encontrada.")
        print("  Execute o motor de sinais (opção 6) para gerar métricas.")
        input("\nPressione ENTER para continuar...")
        return
    
    print(f"  📁 Encontrados {len(metric_files)} arquivo(s) de métricas:")
    print()
    
    for i, file in enumerate(metric_files[:10], 1):
        file_size = file.stat().st_size
        mod_time = datetime.fromtimestamp(file.stat().st_mtime)
        print(f"  {i}. {file.name} ({file_size} bytes) - {mod_time:%Y-%m-%d %H:%M:%S}")
    
    print()
    choice = input("  Digite o número do arquivo para visualizar (ou ENTER para voltar): ").strip()
    
    if not choice:
        return
    
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(metric_files[:10]):
            file = metric_files[idx]
            
            with open(file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print_section_header(f"MÉTRICAS - {file.name}", "📈")
            print()
            print(f"  🕐 Timestamp: {data['timestamp']}")
            print(f"  🎯 Win Rate Geral: {data['win_rate']:.1f}%")
            print(f"  💰 Profit Factor: {data['profit_factor']:.2f}")
            print(f"  📊 Total de sinais: {data['total_signals']}")
            print(f"    ✅ Acertos: {data['correct_signals']}")
            print(f"    ❌ Erros: {data['wrong_signals']}")
            print()
            
            print("  📈 Por tipo de sinal:")
            print(f"    CALL: {data['by_signal_type']['call']['total']} sinais | "
                  f"Win Rate: {data['by_signal_type']['call']['win_rate']:.1f}%")
            print(f"    PUT: {data['by_signal_type']['put']['total']} sinais | "
                  f"Win Rate: {data['by_signal_type']['put']['win_rate']:.1f}%")
            print()
            
            print("  💪 Por força do sinal:")
            for strength in ['strong', 'moderate', 'weak']:
                s_data = data['by_strength'][strength]
                print(f"    {strength.upper()}: {s_data['total']} sinais | "
                      f"Win Rate: {s_data['win_rate']:.1f}%")
            print()
            
            print("  🌐 Por condição de mercado:")
            for condition in ['trending', 'ranging', 'volatile']:
                c_data = data['by_market_condition'][condition]
                print(f"    {condition.upper()}: {c_data['total']} sinais | "
                      f"Win Rate: {c_data['win_rate']:.1f}%")
            
        else:
            print("  ❌ Número inválido")
    
    except ValueError:
        print("  ❌ Entrada inválida")
    except Exception as e:
        print(f"  ❌ Erro ao ler métricas: {e}")
    
    input("\nPressione ENTER para continuar...")


def option_advanced_settings():
    """Opção 8: Configurações avançadas."""
    print_section_header("CONFIGURAÇÕES AVANÇADAS", "⚙️")
    print("  [EM DESENVOLVIMENTO]")
    print()
    print("  Configurações disponíveis:")
    print("  • Ajustar parâmetros dos indicadores")
    print("  • Modificar threshold de score")
    print("  • Configurar janela de sinal")
    print("  • Ajustar cores HSV dos candles")
    print()
    input("Pressione ENTER para continuar...")


def option_help():
    """Opção 9: Ajuda e documentação."""
    print_section_header("AJUDA E DOCUMENTAÇÃO", "❓")
    print("""
  📚 GUIA RÁPIDO
  
  1. PRIMEIRO ACESSO:
    • Execute a opção 1 para selecionar a região do gráfico
    • Teste a captura (opção 2) para validar a região
    • Teste o processamento (opção 3) para verificar detecção de candles
  
  2. USAR O MOTOR DE SINAIS:
    • Execute a opção 6 para iniciar o motor profissional
    • O sistema irá sincronizar com o relógio do broker
    • Sinais serão emitidos 3 segundos antes do fechamento do candle
    • Métricas serão calculadas automaticamente
  
  3. ANÁLISE DE PERFORMANCE:
    • Use a opção 7 para visualizar métricas salvas
    • Analise win rate por tipo de sinal, força e condição de mercado
    • Use os dados para otimizar sua estratégia
  
  📖 DOCUMENTAÇÃO COMPLETA:
    • README_INDICATORS.md - Guia dos 7 indicadores técnicos
    • README_PATTERNS.md - Guia dos 9 padrões de candlestick
    • MELHORIAS_ENGINE_1M.md - Documentação técnica do motor
  
  💡 DICAS:
    • Mantenha o gráfico sempre visível na região selecionada
    • Use timeframe de 1 minuto no broker
    • Aguarde pelo menos 50 candles antes de operar
    • Priorize sinais com score acima de 70
    • Evite operar em mercado muito volátil (ATR alto)
  
  🆘 SUPORTE:
    • Logs detalhados em: ./logs/
    • Métricas em: ./metrics/
    • Em caso de erro, verifique os logs para detalhes
""")
    input("\nPressione ENTER para continuar...")


def option_calibrate_price():
    """Opção 10: Calibrar eixo de preço (2 cliques)"""
    print_section_header("CALIBRAR EIXO DE PREÇO", "📈")
    print("  Instruções:")
    print("  1. Clique no preço MAIS ALTO visível no gráfico (ex: 1.09234)")
    print("  2. Digite o valor exato e pressione ENTER")
    print("  3. Clique no preço MAIS BAIXO visível")
    print("  4. Digite o valor exato")
    print("  → Arquivo 'price_calibration.json' será criado na raiz")
    print()
    
    try:
        import cv2
        from src.capture.screen_capture import ScreenCapture
        
        cap = ScreenCapture()
        frame = cap.grab().copy()
        
        points = []
        prices = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                points.append((x, y))
                cv2.circle(frame, (x, y), 12, (0, 255, 0), -1)
                cv2.putText(frame, f"Ponto {len(points)}", (x + 15, y - 15), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Calibração de Preço - Clique nos preços", frame)
                
                price = input(f"\nDigite o preço para o ponto em Y={y}: ").strip().replace(",", ".")
                try:
                    prices.append(float(price))
                    print(f"   Registrado: Y={y} → preço {prices[-1]:.5f}")
                except:
                    print("   Valor inválido! Tente novamente.")
                    points.pop()
        
        cv2.namedWindow("Calibração de Preço - Clique nos preços", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Calibração de Preço - Clique nos preços", mouse_callback)
        cv2.imshow("Calibração de Preço - Clique nos preços", frame)
        
        print("Clique em 2 pontos: primeiro o preço mais alto, depois o mais baixo.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        if len(points) != 2 or len(prices) != 2:
            print("Calibração cancelada.")
            input("\nPressione ENTER para continuar...")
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
            "note": "Calibrado via menu do SmartTrader Vision"
        }
        
        with open("price_calibration.json", "w", encoding="utf-8") as f:
            json.dump(calibration, f, indent=4)
        
        print("\nCALIBRAÇÃO CONCLUÍDA COM SUCESSO!")
        print(f"   Preço topo: {price_top:.5f} → pixel Y={y_top}")
        print(f"   Preço base: {price_bottom:.5f} → pixel Y={y_bottom}")
        print("   Arquivo 'price_calibration.json' salvo na raiz do projeto")
        print("   Agora todos os candles terão preços reais!")
        
    except Exception as e:
        print(f"Erro na calibração: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPressione ENTER para continuar...")


# ====
# FUNÇÃO PRINCIPAL
# ====

def main():
    """Função principal - ponto de entrada do programa."""
    # Configurar logging
    logger = setup_logging(debug_mode=False)
    
    # Carregar configurações
    load_config()
    
    # Banner de boas-vindas
    os.system('clear' if os.name != 'nt' else 'cls')
    print_banner()
    print_welcome_message()
    print_config_info()
    
    while True:
        try:
            show_main_menu()
            choice = input("  Escolha uma opção: ").strip()
            
            # Limpar tela
            os.system('clear' if os.name != 'nt' else 'cls')
            print_banner()
            
            if choice == '1':
                option_select_region()
            
            elif choice == '2':
                option_test_capture()
            
            elif choice == '3':
                option_test_processing()
            
            elif choice == '4':
                option_test_extraction()
            
            elif choice == '5':
                option_debug_ohlc()
            
            elif choice == '6':
                option_start_engine(logger)
            
            elif choice == '7':
                option_view_metrics()
            
            elif choice == '8':
                option_advanced_settings()
            
            elif choice == '9':
                option_help()
            
            elif choice == '10':
                option_calibrate_price()
            
            elif choice == '11':
                option_verificar_tamanho_candles()
            
            elif choice == '0':
                print_section_header("ENCERRANDO", "👋")
                print("  Obrigado por usar o SmartTrader Vision!")
                print("  Bons trades! 🚀\n")
                logger.info("Aplicação encerrada pelo usuário")
                sys.exit(0)
            
            else:
                print("  ❌ Opção inválida. Tente novamente.")
                time.sleep(1)
            
            # Limpar tela para próxima iteração
            os.system('clear' if os.name != 'nt' else 'cls')
            print_banner()
        
        except KeyboardInterrupt:
            print("\n\n  ⏹️  Interrompido pelo usuário")
            logger.info("Aplicação interrompida por Ctrl+C")
            sys.exit(0)
        
        except Exception as e:
            print(f"\n  ❌ ERRO INESPERADO: {e}")
            logger.error(f"Erro inesperado: {e}", exc_info=True)
            input("\n  Pressione ENTER para continuar...")


# ====
# PONTO DE ENTRADA
# ====

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERRO FATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)