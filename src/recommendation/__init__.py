__all__ = ["VAEPPredictor", "KeypointsPredictor", "DetectionPredictor"]


def __getattr__(name):
    if name == "VAEPPredictor":
        from .vaep import VAEPPredictor
        return VAEPPredictor
    if name == "KeypointsPredictor":
        from .keypoints import KeypointsPredictor
        return KeypointsPredictor
    if name == "DetectionPredictor":
        from .detection import DetectionPredictor
        return DetectionPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
