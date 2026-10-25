"""The ``lumen`` command line: weights, training, serving, inspection and sample generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lumen import DEFECTS, SURFACES

PORT = 8771


def _fetch_weights(args: argparse.Namespace) -> int:
    from lumen.models.backbone import WEIGHTS_SHA256, WeightsError, fetch_weights

    try:
        path = fetch_weights(args.data_dir / "weights")
    except WeightsError as exc:
        print(f"weights unavailable ({exc}); the random-init fallback backbone will be used", file=sys.stderr)
        return 1
    print(f"{path} sha256 {WEIGHTS_SHA256} verified")
    return 0


def _train(args: argparse.Namespace) -> int:
    from lumen.pipeline import PipelineConfig, train_and_bundle

    manifest = train_and_bundle(PipelineConfig(allow_download=not args.offline, data_dir=args.data_dir), args.out)
    print(f"wrote bundle to {args.out} (backbone {manifest['backbone']}, {len(manifest['files'])} files)")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from lumen.api.app import create_app
    from lumen.api.settings import Settings

    settings = Settings.from_env()
    if args.bundle is not None:
        settings = Settings(**{**vars(settings), "bundle_dir": args.bundle})
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None, access_log=False)
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from lumen.imaging import ImageRejectedError, decode_image, encode_png, overlay
    from lumen.inspection import Inspector, ModelBundle

    inspector = Inspector(ModelBundle.load(args.bundle, threads=args.threads))
    status = 0
    for path in args.images:
        try:
            decoded = decode_image(path.read_bytes())
        except (ImageRejectedError, OSError) as exc:
            print(json.dumps({"file": str(path), "error": str(exc)}))
            status = 1
            continue
        result = inspector.inspect(decoded.pixels, None if args.surface == "auto" else args.surface, args.detector)
        record = {k: v for k, v in vars(result).items() if k not in {"anomaly_map", "regions"}}
        record |= {"file": str(path), "regions": [vars(r) for r in result.regions]}
        print(json.dumps(record))
        if args.overlay_dir is not None:
            args.overlay_dir.mkdir(parents=True, exist_ok=True)
            boxes = [(r.y0, r.x0, r.y1, r.x1) for r in result.regions]
            pixels = overlay(decoded.pixels, result.anomaly_map, result.pixel_threshold, boxes)
            (args.overlay_dir / f"{path.stem}_overlay.png").write_bytes(encode_png(pixels))
    return status


def _generate(args: argparse.Namespace) -> int:
    from lumen.data.dataset import render_sample, sample_key
    from lumen.data.defects import DEFECTS_BY_SURFACE
    from lumen.imaging import encode_png

    if args.defect is not None and args.defect not in DEFECTS_BY_SURFACE[args.surface]:
        print(f"{args.defect} does not occur on {args.surface}", file=sys.stderr)
        return 2
    sample = render_sample(args.surface, args.defect, sample_key(args.surface, args.seed))
    args.out.write_bytes(encode_png(sample.image))
    if args.mask is not None:
        args.mask.write_bytes(encode_png((sample.mask * 255).astype("uint8")))
    print(
        json.dumps({"out": str(args.out), "surface": args.surface, "defect": args.defect, "severity": sample.severity})
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lumen", description="Visual inspection for manufacturing.")
    sub = parser.add_subparsers(dest="command", required=True)
    weights = sub.add_parser("fetch-weights", help="download and verify the ResNet18 ImageNet weights once")
    weights.add_argument("--data-dir", type=Path, default=Path("data"))
    weights.set_defaults(func=_fetch_weights)
    train = sub.add_parser("train", help="fit every detector and write the model bundle")
    train.add_argument("--out", type=Path, default=Path("artifacts/models"))
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument("--offline", action="store_true", help="never download weights")
    train.set_defaults(func=_train)
    serve = sub.add_parser("serve", help="run the HTTP API and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=PORT)
    serve.add_argument("--bundle", type=Path, default=None, help="overrides LUMEN_BUNDLE_DIR")
    serve.set_defaults(func=_serve)
    inspect = sub.add_parser("inspect", help="inspect image files and print one JSON line each")
    inspect.add_argument("images", type=Path, nargs="+")
    inspect.add_argument("--surface", choices=("auto", *SURFACES), default="auto")
    inspect.add_argument("--detector", choices=("patchcore", "classical", "cnn"), default="patchcore")
    inspect.add_argument("--bundle", type=Path, default=Path("artifacts/models"))
    inspect.add_argument("--overlay-dir", type=Path, default=None)
    inspect.add_argument("--threads", type=int, default=2)
    inspect.set_defaults(func=_inspect)
    generate = sub.add_parser("generate", help="render one synthetic part to a PNG")
    generate.add_argument("--surface", choices=SURFACES, required=True)
    generate.add_argument("--defect", choices=DEFECTS, default=None)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--mask", type=Path, default=None, help="also write the exact defect mask")
    generate.set_defaults(func=_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
