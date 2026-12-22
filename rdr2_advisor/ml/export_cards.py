"""
Calibrate the trained card reader and export it for the app.

    python -m rdr2_advisor.ml.export_cards

Uses new cards in the val typefaces. One part fits the temperatures; a separate
part picks the abstention threshold and the shortlist cutoff, so no card is used
for both. Writes models/card_reader.onnx, an int8 version of it, the settings
file, and reports/export.json with the parity check and latency.
"""
import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from rdr2_advisor.ml import calibration
from rdr2_advisor.ml.model import INPUT_BOX, count_parameters, predict_logits, to_input
from rdr2_advisor.ml.onnx_files import strip_debug_info
from rdr2_advisor.ml.reader import MODEL_PATH, SETTINGS_PATH
from rdr2_advisor.ml.train_cards import CHECKPOINT, draw_cards, load_checkpoint
from rdr2_advisor.paths import REPO_DIR


INT8_PATH = MODEL_PATH.with_name("card_reader_int8.onnx")
REPORT_PATH = REPO_DIR / "reports" / "export.json"
MAX_RISK = 0.002            # at most 2 wrong per 1,000 answered cards
MISS_RATE = 0.10            # when the app asks, 9 in 10 shortlists should hold the card


def calibrate(rank_logits, suit_logits, ranks, suits, fit_count):
    """Fit the temperatures on the first part, then the cutoffs on the rest."""
    rank_temperature = calibration.fit_temperature(rank_logits[:fit_count], ranks[:fit_count])
    suit_temperature = calibration.fit_temperature(suit_logits[:fit_count], suits[:fit_count])
    probabilities = calibration.card_probabilities(
        rank_logits[fit_count:], suit_logits[fit_count:], rank_temperature, suit_temperature
    )
    labels = calibration.card_indexes(ranks, suits)[fit_count:]
    correct = probabilities.argmax(axis=1) == labels
    threshold = calibration.choose_threshold(probabilities.max(axis=1), correct, MAX_RISK)

    if threshold is None:
        raise SystemExit(f"No threshold keeps the error rate under {MAX_RISK:.1%}. Train longer.")

    # The shortlist only appears when the reader is unsure, so calibrate it on just
    # those cards. Calibrated on all of them, it would nearly always be one card.
    unsure = probabilities.max(axis=1) < threshold

    return {
        "rank_temperature": round(rank_temperature, 4),
        "suit_temperature": round(suit_temperature, 4),
        "threshold": threshold,
        "conformal_cutoff": calibration.conformal_cutoff(probabilities[unsure], labels[unsure], MISS_RATE),
        "max_risk": MAX_RISK,
        "miss_rate": MISS_RATE,
        "unsure_cards_used": int(unsure.sum()),
        "input_box": list(INPUT_BOX)
    }


def export_onnx(model, path):
    example = torch.zeros(2, 3, INPUT_BOX[1] - INPUT_BOX[0], INPUT_BOX[3] - INPUT_BOX[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (example,), str(path), input_names=["images"], output_names=["rank", "suit"],
        dynamic_shapes=({0: torch.export.Dim("batch")},), dynamo=True, external_data=False,
        verbose=False
    )
    strip_debug_info(path)


class Batches(CalibrationDataReader):
    """Feeds example cards to the quantizer so it can measure value ranges."""

    def __init__(self, images, batch=64):
        self.batches = iter([
            {"images": to_input(images[i:i + batch])} for i in range(0, len(images), batch)
        ])

    def get_next(self):
        return next(self.batches, None)


def quantize(images, source, target):
    with tempfile.TemporaryDirectory() as folder:
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(source), str(prepared))
        quantize_static(
            str(prepared), str(target), Batches(images), quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True
        )

    strip_debug_info(target)


def open_session(path):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1

    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_onnx(session, images, batch=256):
    parts = [
        session.run(None, {"images": to_input(images[i:i + batch])})
        for i in range(0, len(images), batch)
    ]

    return tuple(np.concatenate(column) for column in zip(*parts))


def latency(call, repeats=400, warmup=40):
    """Median and 95th percentile time of one call, in milliseconds."""
    times = []

    for i in range(repeats + warmup):
        started = time.perf_counter()
        call()

        if i >= warmup:
            times.append((time.perf_counter() - started) * 1000)

    return {"median_ms": round(float(np.median(times)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate and export the card reader.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--cards", type=int, default=30_000)
    args = parser.parse_args(argv)

    model, saved = load_checkpoint(args.checkpoint)

    with ProcessPoolExecutor(2) as pool:
        images, ranks, suits = draw_cards(pool, "val", args.cards, seed=20_000)

    fit_count = args.cards // 3
    rank_logits, suit_logits = predict_logits(model, images)
    settings = calibrate(rank_logits, suit_logits, ranks, suits, fit_count)
    settings["trained_with"] = saved["params"]

    export_onnx(model, MODEL_PATH)
    quantize(images[:1024], MODEL_PATH, INT8_PATH)
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    sample = images[-4000:]
    truth = calibration.card_indexes(ranks, suits)[-4000:]
    reference = (rank_logits[-4000:], suit_logits[-4000:])
    board = to_input(images[:5])
    torch.set_num_threads(1)
    tensor = torch.from_numpy(board)

    def torch_call():
        with torch.inference_mode():
            model(tensor)

    report = {
        "parameters": count_parameters(model),
        "settings": settings,
        "latency_note": "one full board (5 cards), one CPU thread",
        "pytorch": latency(torch_call)
    }

    for name, path in (("onnx", MODEL_PATH), ("onnx_int8", INT8_PATH)):
        session = open_session(path)
        logits = run_onnx(session, sample)
        cards = calibration.card_indexes(logits[0].argmax(1), logits[1].argmax(1))
        same = calibration.card_indexes(reference[0].argmax(1), reference[1].argmax(1))
        report[name] = {
            **latency(lambda: session.run(None, {"images": board})),
            "size_kb": round(path.stat().st_size / 1024),
            "accuracy": round(float((cards == truth).mean()), 4),
            "agrees_with_pytorch": round(float((cards == same).mean()), 4),
            "largest_logit_gap": round(float(max(abs(a - b).max() for a, b in zip(logits, reference))), 5)
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
