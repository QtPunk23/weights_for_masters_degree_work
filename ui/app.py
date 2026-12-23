"""
Локальный интерфейс системы обнаружения атак IPv6.

Запуск (из корня проекта):
    python ui/app.py --port 8000

Затем открыть http://127.0.0.1:8000

Что умеет:
- показать обученные модели и список демо-файлов PCAP;
- проанализировать выбранный демо-PCAP из data/processed/synthetic/;
- принять свой PCAP (загрузка в браузере) и разобрать его по окнам 5 с.

Ограничения:
- только чтение файлов: ни одной исходящей пакетной генерации, ни одного
  сокета, кроме самого локального HTTP-сервера;
- анализ выполняется офлайн по уже записанным PCAP (wrpcap), как и весь
  пайплайн проекта;
- требуется обученная модель: python main.py --train --save-models
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CONFIG  # noqa: E402
from src.capture.pcap_reader import PCAPReader  # noqa: E402
from src.dataset.windows import make_windows  # noqa: E402
from src.features.feature_extractor import (  # noqa: E402
    FeatureSchema,
    extract_features_from_windows,
)
from src.fusion.decision_fusion import DecisionFusion  # noqa: E402
from src.models.isolation_forest import load_model as load_if_model  # noqa: E402
from src.models.random_forest import load_model as load_rf_model  # noqa: E402
from src.parsing.packet_parser import PacketParser  # noqa: E402
from src.signatures.engine import SignatureEngine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = REPO_ROOT / "models" / "checkpoints"
SAMPLES_DIR = REPO_ROOT / "data" / "processed" / "synthetic"
INDEX_HTML = Path(__file__).resolve().parent / "index.html"

WINDOW_SIZE_SEC = 5.0
MAX_UPLOAD_BYTES = 32 * 1024 * 1024

# Признаки, которые показываются в интерфейсе подробно
HIGHLIGHTED_FEATURES = (
    "packet_count",
    "byte_count",
    "echo_request_count",
    "neighbor_solicitation_count",
    "ra_count",
    "fragment_count",
    "unique_ns_targets",
)


# =============================================================================
# АНАЛИЗ PCAP
# =============================================================================

class Detector:
    """
    Обёртка над обученной системой: PCAP -> окна -> признаки -> решения.

    Модели загружаются один раз при старте сервера.
    """

    def __init__(self) -> None:
        self.schema = FeatureSchema()
        self.feature_names: list[str] = list(self.schema.feature_names)
        self.parser = PacketParser()
        self.sig_engine = SignatureEngine(rules_dir=CONFIG.paths.rules_manual)
        self.sig_engine.load_rules()
        self.fusion = DecisionFusion(
            weight_rf=CONFIG.fusion.weight_rf,
            weight_if=CONFIG.fusion.weight_if,
            weight_sig=CONFIG.fusion.weight_sig,
            normal_threshold=CONFIG.thresholds.normal_threshold,
            attack_threshold=CONFIG.thresholds.attack_threshold,
        )
        self.rf = None
        self.iforest = None
        self.error: str | None = None
        self._load_models()

    def _load_models(self) -> None:
        """Загрузка весов из models/checkpoints (Git LFS)."""
        rf_path = CHECKPOINTS / "random_forest.joblib"
        if_path = CHECKPOINTS / "isolation_forest.joblib"
        if not rf_path.exists() or not if_path.exists():
            self.error = (
                "Модели не найдены. Обучите их: python main.py --train --save-models"
            )
            return
        try:
            self.rf = load_rf_model(str(rf_path))
            self.iforest = load_if_model(str(if_path))
        except Exception as exc:  # noqa: BLE001
            self.error = f"Не удалось загрузить модели: {exc}"

    @property
    def ready(self) -> bool:
        """Готова ли система к анализу."""
        return self.error is None and self.rf is not None and self.iforest is not None

    def analyze(self, path: Path, source_name: str | None = None) -> dict:
        """
        Полный анализ одного PCAP-файла.

        Возвращает словарь с окнами и сводкой; каждый элемент окна содержит
        баллы всех трёх детекторов, итоговый риск и сработавшие правила.
        """
        if not self.ready:
            raise RuntimeError(self.error or "Система не готова")

        parsed = [self.parser.parse(info) for info in PCAPReader(str(path))]
        windows = make_windows(parsed, WINDOW_SIZE_SEC)

        result = {
            "source": source_name or path.name,
            "window_size_sec": WINDOW_SIZE_SEC,
            "windows": [],
            "summary": {
                "total": 0,
                "Normal": 0,
                "Suspicious": 0,
                "Attack": 0,
                "mean_risk": 0.0,
            },
        }
        if not windows:
            return result

        vectors = extract_features_from_windows(
            [packets for _, packets in windows], WINDOW_SIZE_SEC
        )
        matrix = np.asarray(vectors, dtype=np.float64)
        rf_probabilities = np.asarray(self.rf.predict_proba(matrix), dtype=float)
        if_scores = np.asarray(self.iforest.anomaly_score(matrix), dtype=float)

        rows = []
        for index, (start, packets) in enumerate(windows):
            features = vectors[index]
            match = self.sig_engine.check(features, self.feature_names)
            fusion = self.fusion.fuse(
                rf_probability=float(rf_probabilities[index]),
                if_score=float(if_scores[index]),
                sig_score=match.signature_score,
            )
            rows.append(
                {
                    "index": index + 1,
                    "start": float(start),
                    "packets": len(packets),
                    "rf": round(float(rf_probabilities[index]), 4),
                    "if": round(float(if_scores[index]), 4),
                    "sig": round(float(match.signature_score), 4),
                    "risk": round(float(fusion.risk_score), 4),
                    "decision": fusion.decision,
                    "rules": [rule.id for rule in match.matched_rules],
                    "severity": match.max_severity,
                    "features": self._highlight(features),
                }
            )

        result["windows"] = rows
        summary = result["summary"]
        summary["total"] = len(rows)
        for row in rows:
            summary[row["decision"]] = summary.get(row["decision"], 0) + 1
        summary["mean_risk"] = round(
            sum(row["risk"] for row in rows) / len(rows), 4
        )
        return result

    def _highlight(self, features: list[float]) -> dict[str, float]:
        """Небольшой набор признаков для показа в интерфейсе."""
        picked: dict[str, float] = {}
        for name in HIGHLIGHTED_FEATURES:
            if name in self.feature_names:
                picked[name] = round(float(features[self.feature_names.index(name)]), 3)
        return picked


def list_samples() -> list[dict[str, str]]:
    """Демо-файлы PCAP: имя файла и ожидаемый класс (по имени файла)."""
    if not SAMPLES_DIR.exists():
        return []
    return [
        {"file": path.name, "label": path.stem}
        for path in sorted(SAMPLES_DIR.glob("*.pcap"))
    ]


# =============================================================================
# HTTP-СЕРВЕР
# =============================================================================

class Handler(BaseHTTPRequestHandler):
    """Маршруты: / — страница, /api/status, /api/analyze."""

    detector: Detector | None = None
    server_version = "IPv6IDS/0.1"

    # --- вспомогательные методы ---

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status=status)

    def log_message(self, *args: object) -> None:
        """Тихий лог: запросы не засоряют консоль."""

    # --- GET ---

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._serve_index()
        elif path == "/api/status":
            detector = self.detector
            self._send_json(
                {
                    "ready": bool(detector and detector.ready),
                    "error": detector.error if detector else "нет детектора",
                    "features": len(detector.feature_names) if detector else 0,
                    "rules": len(detector.sig_engine.rules) if detector else 0,
                    "samples": list_samples(),
                }
            )
        else:
            self._send_error_json("Не найдено", status=404)

    def _serve_index(self) -> None:
        if not INDEX_HTML.exists():
            self._send_error_json("ui/index.html отсутствует", status=500)
            return
        body = INDEX_HTML.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # --- POST ---

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/analyze":
            self._send_error_json("Не найдено", status=404)
            return

        detector = self.detector
        if detector is None or not detector.ready:
            self._send_error_json(
                detector.error if detector else "Детектор не инициализирован",
                status=503,
            )
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._send_error_json("Пустой запрос")
            return
        if length > MAX_UPLOAD_BYTES:
            self._send_error_json("Файл больше 32 МБ", status=413)
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json("Ожидался JSON")
            return

        try:
            if "file" in payload:
                result = self._analyze_sample(detector, str(payload["file"]))
            elif "pcap_b64" in payload:
                result = self._analyze_upload(detector, str(payload["pcap_b64"]))
            else:
                self._send_error_json("Нужен ключ 'file' или 'pcap_b64'")
                return
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(f"Ошибка разбора: {exc}", status=400)
            return

        self._send_json(result)

    def _analyze_sample(self, detector: Detector, name: str) -> dict:
        """Демо-файл: разрешён только .pcap внутри data/processed/synthetic."""
        if not name.endswith(".pcap"):
            raise ValueError("Ожидается файл .pcap")
        base = SAMPLES_DIR.resolve()
        target = (SAMPLES_DIR / Path(name).name).resolve()
        if base not in target.parents:
            raise ValueError("Файл вне каталога с демо-примерами")
        if not target.exists():
            raise FileNotFoundError(f"Файл не найден: {name}")
        return detector.analyze(target)

    def _analyze_upload(self, detector: Detector, encoded: str) -> dict:
        """Пользовательский PCAP из браузера: base64 -> временный файл."""
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("Некорректный base64") from exc
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Файл больше 32 МБ")

        temporary = tempfile.NamedTemporaryFile(
            suffix=".pcap", delete=False, dir=str(REPO_ROOT / "data" / "processed")
        )
        try:
            temporary.write(data)
            temporary.close()
            return detector.analyze(Path(temporary.name), source_name="загруженный.pcap")
        finally:
            Path(temporary.name).unlink(missing_ok=True)


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы запуска интерфейса."""
    parser = argparse.ArgumentParser(description="Веб-интерфейс IPv6 IDS")
    parser.add_argument("--host", default="127.0.0.1", help="адрес сервера")
    parser.add_argument("--port", type=int, default=8000, help="порт сервера")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Запуск локального сервера интерфейса."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    detector = Detector()
    Handler.detector = detector

    print("=" * 70)
    print("  IPv6 Adaptive IDS — интерфейс")
    print("=" * 70)
    if detector.ready:
        print(f"  Модели:        загружены ({CHECKPOINTS})")
    else:
        print(f"  [!] {detector.error}")
    print(f"  Признаков:     {len(detector.feature_names)}")
    print(f"  Правил:        {len(detector.sig_engine.rules)}")
    print(f"  Демо-файлов:   {len(list_samples())}")
    print(f"  Интерфейс:     http://{args.host}:{args.port}")
    print("=" * 70)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Stop] Сервер остановлен.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
