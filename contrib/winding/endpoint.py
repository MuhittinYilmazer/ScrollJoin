"""Long replay of the original smaller Paris 4 base fit. No checkpoint written."""

import argparse
from pathlib import Path
from unittest.mock import patch

import fit
from paired import implementations
from score import load_terminal, model_digest
from train_step import same


def run(candidate):
    modules = implementations(candidate)
    baseline, info = load_terminal(Path("runs/10340-1-base.pt"), 10340, 1, "base")
    window = fit.Window(Path("data"), 10340)
    with patch.object(fit, "get_winding_inference_losses", modules["patched"].get_winding_inference_losses):
        model = fit.train(window, [], 1, 1200)
    same(baseline.state_dict(), model.state_dict())
    digest = model_digest(model.state_dict())
    if digest != info["model_sha256"]:
        raise AssertionError("Endpoint bytes differ")
    print("Matched all model tensors after 1200 steps", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    run(parser.parse_args().candidate)
