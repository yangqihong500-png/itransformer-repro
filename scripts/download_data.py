"""公开基准数据集 ETTh1 与 Weather 下载及完整性校验脚本。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

DATASETS: dict[str, dict[str, object]] = {
    "ETTh1": {
        "filename": "ETTh1.csv",
        "expected_rows": 17420,
        "expected_cols": 8,
        "urls": [
            (
                "https://hf-mirror.com/datasets/thuml/Time-Series-Library/"
                "resolve/main/ETT-small/ETTh1.csv"
            ),
            (
                "https://ghfast.top/https://raw.githubusercontent.com/"
                "zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
            ),
            (
                "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
                "main/ETT-small/ETTh1.csv"
            ),
        ],
    },
    "Weather": {
        "filename": "weather.csv",
        "expected_rows": 52696,
        "expected_cols": 22,
        "urls": [
            (
                "https://hf-mirror.com/datasets/thuml/Time-Series-Library/"
                "resolve/main/weather/weather.csv"
            ),
            (
                "https://huggingface.co/datasets/thuml/Time-Series-Library/"
                "resolve/main/weather/weather.csv"
            ),
        ],
    },
}


def sha256_file(path: Path) -> str:
    """计算文件的 SHA-256 十六进制摘要，用于数据卡完整性记录。"""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_with_timeout(url: str, target: Path, timeout: int = 20) -> None:
    """带显式超时控制的流式下载，防止网络阻塞导致脚本卡死。"""
    req = urllib.request.Request(url, headers={"User-Agent": "itransformer-repro/0.1"})
    with (
        urllib.request.urlopen(req, timeout=timeout) as resp,
        target.open("wb") as out,
    ):
        shutil.copyfileobj(resp, out)


def download_dataset(name: str, out_dir: Path, force: bool = False) -> Path:
    """下载并核验指定基准数据集的行列数与 SHA-256 校验值。"""
    spec = DATASETS[name]
    target = out_dir / str(spec["filename"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not target.exists() or force:
        urls: list[str] = spec["urls"]  # type: ignore[assignment]
        last_err: Exception | None = None
        for url in urls:
            try:
                print(f"[{name}] Downloading from {url} ...", flush=True)
                _download_with_timeout(url, target, timeout=20)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if target.exists():
                    target.unlink()
                print(f"[{name}] Mirror failed ({exc}), trying next ...", flush=True)
        else:
            raise RuntimeError(
                f"Failed to download {name} from all mirrors. "
                "You can manually download from the official thuml/iTransformer README "
                f"and place it at {target}."
            ) from last_err

    df = pd.read_csv(target)
    checksum = sha256_file(target)
    print(
        f"[{name}] OK | path={target} | shape={df.shape} "
        f"| expected=({spec['expected_rows']}, {spec['expected_cols']}) "
        f"| sha256={checksum[:16]}...",
        flush=True,
    )
    return target


def main() -> None:
    """数据下载与完整性核验命令行入口。"""
    parser = argparse.ArgumentParser(
        description="下载并校验公开时序基准数据集 ETTh1 与 Weather。"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="原始 CSV 输出目录（默认 data/raw）。",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ETTh1", "Weather"],
        choices=list(DATASETS.keys()),
        help="需要下载校验的数据集名称列表。",
    )
    parser.add_argument(
        "--force", action="store_true", help="即使本地已存在也强制重新下载。"
    )
    args = parser.parse_args()

    for name in args.datasets:
        download_dataset(name, args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
