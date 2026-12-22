"""Tidy exported ONNX files."""
import onnx


def strip_debug_info(path):
    """Remove the exporter's source paths and stack traces. The weights are untouched."""
    model = onnx.load(str(path))
    parts = [model, model.graph, *model.graph.node, *model.graph.initializer]
    parts += [*model.graph.input, *model.graph.output, *model.graph.value_info]

    for function in model.functions:
        parts += [function, *function.node]

    for part in parts:
        del part.metadata_props[:]

    onnx.save(model, str(path))
