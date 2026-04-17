#!/usr/bin/env python3
"""Convert AV1 videos to H264 in LeRobot datasets.

This script converts all AV1 encoded videos in a LeRobot dataset to H264 format,
which has better compatibility across different platforms.

Usage:
    python scripts/convert_av1_to_h264.py --repo-id <repo_id>
    python scripts/convert_av1_to_h264.py --dataset-path /path/to/dataset
"""

import argparse
import logging
import subprocess
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_codec(video_path: Path) -> str:
    """Check the codec of a video file."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to check codec for {video_path}: {e}")
        return ""


def convert_video_to_h264(input_path: Path, output_path: Path, quality: int = 23) -> bool:
    """Convert a video to H264 format using ffmpeg.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        quality: CRF quality (0-51, lower is better, default 23 is good quality)

    Returns:
        True if conversion succeeded, False otherwise
    """
    try:
        # Create output directory
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Run ffmpeg conversion
        cmd = [
            "ffmpeg",
            "-i",
            str(input_path),
            "-c:v",
            "libx264",  # H264 codec
            "-crf",
            str(quality),  # Quality setting
            "-preset",
            "medium",  # Encoding speed/compression tradeoff
            "-c:a",
            "copy",  # Copy audio without re-encoding
            "-y",  # Overwrite output file
            str(output_path),
        ]

        logger.info(f"Converting {input_path.name} to H264...")
        subprocess.run(cmd, check=True, capture_output=True)
        logger.info(f"✓ Converted {input_path.name}")
        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to convert {input_path}: {e.stderr.decode()}")
        return False


def convert_dataset_videos(dataset_root: Path, quality: int = 23, backup: bool = True) -> None:
    """Convert all AV1 videos in a dataset to H264.

    Args:
        dataset_root: Root directory of the LeRobot dataset
        quality: CRF quality for H264 encoding (0-51, lower is better)
        backup: If True, keep original AV1 files with .av1.bak extension
    """
    if not dataset_root.exists():
        raise ValueError(f"Dataset path does not exist: {dataset_root}")

    # Find all video files
    video_files = list(dataset_root.glob("videos/**/*.mp4"))
    logger.info(f"Found {len(video_files)} video files in {dataset_root}")

    av1_files = []
    for video_path in video_files:
        codec = check_codec(video_path)
        if codec == "av1":
            av1_files.append(video_path)

    if not av1_files:
        logger.info("No AV1 videos found. All videos are already in a compatible format.")
        return

    logger.info(f"Found {len(av1_files)} AV1 videos to convert")

    converted = 0
    failed = 0

    for video_path in av1_files:
        # Create temporary output path
        temp_output = video_path.parent / f"{video_path.stem}_h264_temp.mp4"

        # Convert video
        if convert_video_to_h264(video_path, temp_output, quality):
            # Backup original if requested
            if backup:
                backup_path = video_path.parent / f"{video_path.name}.av1.bak"
                video_path.rename(backup_path)
                logger.info(f"Backed up original to {backup_path.name}")

            # Replace original with converted version
            temp_output.rename(video_path)
            converted += 1
        else:
            failed += 1
            # Clean up temp file on failure
            if temp_output.exists():
                temp_output.unlink()

    logger.info(f"\nConversion complete!")
    logger.info(f"✓ Converted: {converted}")
    logger.info(f"✗ Failed: {failed}")
    if backup and converted > 0:
        logger.info(f"Original AV1 files backed up with .av1.bak extension")


def main():
    parser = argparse.ArgumentParser(description="Convert AV1 videos to H264 in LeRobot datasets")
    parser.add_argument(
        "--repo-id",
        type=str,
        help="LeRobot dataset repository ID (will use cached version)",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        help="Direct path to dataset directory",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=23,
        help="H264 CRF quality (0-51, lower is better quality, default: 23)",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not backup original AV1 files",
    )

    args = parser.parse_args()

    if args.repo_id:
        # Get dataset path from LeRobot metadata
        meta = LeRobotDatasetMetadata(args.repo_id)
        dataset_root = meta.root
    elif args.dataset_path:
        dataset_root = args.dataset_path
    else:
        parser.error("Either --repo-id or --dataset-path must be provided")

    convert_dataset_videos(
        dataset_root=dataset_root,
        quality=args.quality,
        backup=not args.no_backup,
    )


if __name__ == "__main__":
    main()
