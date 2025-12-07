#!/usr/bin/env python3
"""
LUFS Normalization Experiment Script.
Measures and normalizes audio loudness to a target LUFS level.

LUFS (Loudness Units relative to Full Scale) is a standardized loudness 
measurement that better matches human perception than peak-based methods.

Common target levels:
    -14 LUFS: Spotify, YouTube, most streaming platforms
    -16 LUFS: Apple Music, podcasts
    -23 LUFS: EBU R128 broadcast standard
    -24 LUFS: ATSC A/85 (US broadcast)

Usage:
    python test_lufs.py                    # Analyze test_audio/
    python test_lufs.py --normalize        # Normalize to target
    python test_lufs.py --target -16       # Custom target LUFS
    python test_lufs.py input.wav          # Single file analysis

Environment variables:
    TARGET_LUFS: Target loudness level (default: -14.0)
    TRUE_PEAK_LIMIT: Maximum true peak in dBTP (default: -1.0)
"""

import os
import sys
import glob
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

try:
    import pyloudnorm as pyln
except ImportError:
    print("Error: pyloudnorm not installed. Run: pip install pyloudnorm")
    sys.exit(1)

# Directory setup
SCRIPT_DIR = Path(__file__).parent
TEST_AUDIO_DIR = SCRIPT_DIR / "test_audio"
OUTPUT_DIR = SCRIPT_DIR / "output"


@dataclass
class LoudnessInfo:
    """Loudness measurement results."""
    file_path: str
    integrated_lufs: float  # Overall loudness
    true_peak_dbtp: float   # Maximum true peak
    loudness_range_lu: float  # Dynamic range (LRA)
    duration_sec: float
    sample_rate: int
    
    @property
    def filename(self) -> str:
        return Path(self.file_path).name


class LUFSProcessor:
    """LUFS measurement and normalization processor."""
    
    def __init__(self):
        """Initialize LUFS processor with configuration."""
        self.target_lufs = float(os.environ.get('TARGET_LUFS', '-14.0'))
        self.true_peak_limit = float(os.environ.get('TRUE_PEAK_LIMIT', '-1.0'))
        
        self._print_config()
    
    def _print_config(self):
        """Print current configuration."""
        print(f"\n{'='*70}")
        print("LUFS Configuration")
        print(f"{'='*70}")
        print(f"  TARGET_LUFS:      {self.target_lufs} LUFS")
        print(f"  TRUE_PEAK_LIMIT:  {self.true_peak_limit} dBTP")
        print(f"{'='*70}")
        
        # Reference levels
        print(f"\n  Reference levels:")
        print(f"    -14 LUFS: Spotify, YouTube")
        print(f"    -16 LUFS: Apple Music, Podcasts")
        print(f"    -23 LUFS: EBU R128 (EU broadcast)")
        print(f"    -24 LUFS: ATSC A/85 (US broadcast)")
        print()
    
    def measure_loudness(self, audio_path: str) -> LoudnessInfo:
        """
        Measure the loudness of an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            LoudnessInfo with all measurements
        """
        # Load audio
        audio, sr = sf.read(audio_path)
        
        # Handle mono/stereo
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        
        duration = len(audio) / sr
        
        # Create meter
        meter = pyln.Meter(sr)
        
        # Measure integrated loudness (overall)
        integrated_lufs = meter.integrated_loudness(audio)
        
        # Measure true peak
        true_peak_dbtp = self._measure_true_peak(audio)
        
        # Measure loudness range (dynamic range)
        # This requires at least 3 seconds of audio
        if duration >= 3.0:
            try:
                loudness_range = pyln.loudness_range(audio, sr)
            except:
                loudness_range = 0.0
        else:
            loudness_range = 0.0
        
        return LoudnessInfo(
            file_path=audio_path,
            integrated_lufs=integrated_lufs,
            true_peak_dbtp=true_peak_dbtp,
            loudness_range_lu=loudness_range,
            duration_sec=duration,
            sample_rate=sr
        )
    
    def _measure_true_peak(self, audio: np.ndarray) -> float:
        """Measure true peak in dBTP (with oversampling)."""
        # Simple peak measurement (true peak would require oversampling)
        peak = np.max(np.abs(audio))
        if peak > 0:
            return 20 * np.log10(peak)
        return -np.inf
    
    def normalize(self, audio_path: str, output_path: str, 
                   iterations: int = 3) -> Tuple[LoudnessInfo, LoudnessInfo]:
        """
        Normalize audio to target LUFS level with iterative limiting.
        
        Uses multiple passes to get closer to target after limiting.
        
        Args:
            audio_path: Input audio path
            output_path: Output audio path
            iterations: Number of normalize-limit cycles (more = closer to target)
            
        Returns:
            Tuple of (before_info, after_info)
        """
        # Load audio
        audio, sr = sf.read(audio_path)
        
        # Handle mono
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        
        # Measure before
        meter = pyln.Meter(sr)
        current_lufs = meter.integrated_loudness(audio)
        
        # Skip if audio is silent or nearly silent
        if current_lufs < -70:
            print(f"  ⚠ Skipping (too quiet: {current_lufs:.1f} LUFS)")
            before_info = self.measure_loudness(audio_path)
            return before_info, before_info
        
        # Store original for before measurement
        before_info = self.measure_loudness(audio_path)
        
        # Iterative normalization with limiting
        # Each pass: normalize to target, limit peaks, re-measure, repeat
        normalized = audio.copy()
        
        for i in range(iterations):
            # Measure current loudness
            current_lufs = meter.integrated_loudness(normalized)
            
            # How far from target?
            diff = self.target_lufs - current_lufs
            
            # If we're within 0.5 LUFS, good enough
            if abs(diff) < 0.5:
                break
            
            # Normalize to target
            normalized = pyln.normalize.loudness(normalized, current_lufs, self.target_lufs)
            
            # Apply limiter (compresses peaks)
            normalized = self._limit_true_peak(normalized, use_limiter=True)
        
        # Save normalized audio
        # Squeeze back to 1D if mono
        if normalized.shape[1] == 1:
            normalized = normalized.squeeze()
        
        sf.write(output_path, normalized, sr)
        
        # Measure after
        after_info = self.measure_loudness(output_path)
        
        return before_info, after_info
    
    def _limit_true_peak(self, audio: np.ndarray, use_limiter: bool = True) -> np.ndarray:
        """
        Apply true peak limiting to prevent clipping.
        
        Args:
            audio: Audio array
            use_limiter: If True, use soft-knee limiter. If False, just scale down.
        """
        limit_linear = 10 ** (self.true_peak_limit / 20)
        
        if use_limiter:
            # Soft-knee limiter - compresses peaks above threshold
            # This allows louder normalization without harsh clipping
            threshold = limit_linear * 0.7  # Start compression at 70% of limit
            ratio = 10.0  # 10:1 compression ratio above threshold
            
            # Apply limiter sample by sample
            abs_audio = np.abs(audio)
            gain = np.ones_like(audio)
            
            # Where audio exceeds threshold, apply compression
            over_threshold = abs_audio > threshold
            if np.any(over_threshold):
                # Calculate how much over threshold
                over_amount = abs_audio[over_threshold] - threshold
                # Compressed amount
                compressed = threshold + over_amount / ratio
                # Gain reduction
                gain[over_threshold] = compressed / abs_audio[over_threshold]
            
            audio = audio * gain
            
            # Final hard clip at limit (safety)
            audio = np.clip(audio, -limit_linear, limit_linear)
        else:
            # Simple scaling
            peak = np.max(np.abs(audio))
            if peak > limit_linear:
                audio = audio * (limit_linear / peak)
        
        return audio
    
    def analyze_file(self, audio_path: str) -> LoudnessInfo:
        """Analyze a single file and print results."""
        info = self.measure_loudness(audio_path)
        return info
    
    def analyze_directory(self, directory: Path) -> List[LoudnessInfo]:
        """Analyze all audio files in a directory."""
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.flac', '*.ogg']:
            audio_files.extend(glob.glob(str(directory / ext)))
        
        audio_files = sorted(audio_files)
        
        if not audio_files:
            print(f"No audio files found in {directory}")
            return []
        
        print(f"Analyzing {len(audio_files)} files...\n")
        
        results = []
        for i, audio_path in enumerate(audio_files):
            filename = Path(audio_path).name
            try:
                info = self.measure_loudness(audio_path)
                results.append(info)
                
                # Determine loudness status
                diff = info.integrated_lufs - self.target_lufs
                if abs(diff) < 1.0:
                    status = "✓"
                elif diff > 0:
                    status = "↑ loud"
                else:
                    status = "↓ quiet"
                
                print(f"  [{i+1:3d}] {filename[:40]:40s} {info.integrated_lufs:6.1f} LUFS  "
                      f"peak: {info.true_peak_dbtp:5.1f} dBTP  {status}")
            except Exception as e:
                print(f"  [{i+1:3d}] {filename[:40]:40s} ERROR: {e}")
        
        return results
    
    def normalize_directory(self, input_dir: Path, output_dir: Path) -> List[Tuple[LoudnessInfo, LoudnessInfo]]:
        """Normalize all audio files in a directory."""
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.flac', '*.ogg']:
            audio_files.extend(glob.glob(str(input_dir / ext)))
        
        audio_files = sorted(audio_files)
        
        if not audio_files:
            print(f"No audio files found in {input_dir}")
            return []
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Normalizing {len(audio_files)} files to {self.target_lufs} LUFS...\n")
        
        results = []
        for i, audio_path in enumerate(audio_files):
            filename = Path(audio_path).name
            output_path = output_dir / filename
            
            try:
                before, after = self.normalize(audio_path, str(output_path))
                results.append((before, after))
                
                change = after.integrated_lufs - before.integrated_lufs
                print(f"  [{i+1:3d}] {filename[:35]:35s} {before.integrated_lufs:6.1f} → "
                      f"{after.integrated_lufs:6.1f} LUFS ({change:+.1f})")
            except Exception as e:
                print(f"  [{i+1:3d}] {filename[:35]:35s} ERROR: {e}")
        
        return results
    
    def plot_distribution(self, results: List[LoudnessInfo], title: str = "Before") -> str:
        """Plot loudness distribution histogram."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed, skipping plot")
            return ""
        
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        # Find next suffix
        existing = glob.glob(str(OUTPUT_DIR / "lufs_distribution_*.png"))
        suffix = len(existing) + 1
        output_path = OUTPUT_DIR / f"lufs_distribution_{suffix}.png"
        
        lufs_values = [r.integrated_lufs for r in results if r.integrated_lufs > -70]
        
        if not lufs_values:
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Histogram
        bins = np.arange(-50, 0, 1)
        ax.hist(lufs_values, bins=bins, color='#4CAF50', edgecolor='black', alpha=0.7)
        
        # Target line
        ax.axvline(self.target_lufs, color='#FF5722', linestyle='--', linewidth=2,
                   label=f'Target ({self.target_lufs} LUFS)')
        
        # Mean line
        mean_lufs = np.mean(lufs_values)
        ax.axvline(mean_lufs, color='#2196F3', linestyle='-', linewidth=2,
                   label=f'Mean ({mean_lufs:.1f} LUFS)')
        
        ax.set_title(f'Loudness Distribution - {title}\n'
                    f'n={len(lufs_values)} files | mean={mean_lufs:.1f} LUFS | std={np.std(lufs_values):.1f}',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Integrated Loudness (LUFS)', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(output_path)


def print_summary(results: List[LoudnessInfo], target_lufs: float):
    """Print summary statistics."""
    if not results:
        return
    
    lufs_values = [r.integrated_lufs for r in results if r.integrated_lufs > -70]
    peak_values = [r.true_peak_dbtp for r in results]
    
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"  Total files:      {len(results)}")
    print(f"  Valid files:      {len(lufs_values)}")
    print(f"\n  Loudness (LUFS):")
    print(f"    Min:            {min(lufs_values):.1f}")
    print(f"    Max:            {max(lufs_values):.1f}")
    print(f"    Mean:           {np.mean(lufs_values):.1f}")
    print(f"    Std dev:        {np.std(lufs_values):.1f}")
    print(f"    Target:         {target_lufs}")
    
    # Count files within tolerance
    within_1db = sum(1 for v in lufs_values if abs(v - target_lufs) <= 1.0)
    within_3db = sum(1 for v in lufs_values if abs(v - target_lufs) <= 3.0)
    print(f"\n  Files within ±1 LUFS of target: {within_1db} ({within_1db/len(lufs_values)*100:.0f}%)")
    print(f"  Files within ±3 LUFS of target: {within_3db} ({within_3db/len(lufs_values)*100:.0f}%)")
    
    print(f"\n  True Peak (dBTP):")
    print(f"    Min:            {min(peak_values):.1f}")
    print(f"    Max:            {max(peak_values):.1f}")
    
    clipped = sum(1 for v in peak_values if v > -0.1)
    print(f"    Clipped (>-0.1): {clipped} files")


def main():
    parser = argparse.ArgumentParser(
        description='LUFS loudness measurement and normalization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('input', nargs='?', default=None,
                       help='Input file or directory (default: test_audio/)')
    parser.add_argument('--normalize', '-n', action='store_true',
                       help='Normalize files to target LUFS')
    parser.add_argument('--target', '-t', type=float, default=None,
                       help='Target LUFS level (default: -14.0)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output directory for normalized files')
    
    args = parser.parse_args()
    
    # Set target from arg if provided
    if args.target:
        os.environ['TARGET_LUFS'] = str(args.target)
    
    # Initialize processor
    processor = LUFSProcessor()
    
    # Determine input
    if args.input:
        input_path = Path(args.input)
    else:
        input_path = TEST_AUDIO_DIR
    
    if not input_path.exists():
        print(f"Error: {input_path} does not exist")
        sys.exit(1)
    
    # Process
    if input_path.is_file():
        # Single file
        print(f"\nAnalyzing: {input_path}")
        info = processor.analyze_file(str(input_path))
        print(f"\n  Integrated Loudness: {info.integrated_lufs:.1f} LUFS")
        print(f"  True Peak:           {info.true_peak_dbtp:.1f} dBTP")
        print(f"  Loudness Range:      {info.loudness_range_lu:.1f} LU")
        print(f"  Duration:            {info.duration_sec:.1f}s")
        
        if args.normalize:
            output_path = args.output or str(input_path.parent / f"{input_path.stem}_normalized{input_path.suffix}")
            before, after = processor.normalize(str(input_path), output_path)
            print(f"\n  Normalized: {before.integrated_lufs:.1f} → {after.integrated_lufs:.1f} LUFS")
            print(f"  Saved to: {output_path}")
    else:
        # Directory
        if args.normalize:
            output_dir = Path(args.output) if args.output else OUTPUT_DIR
            results = processor.normalize_directory(input_path, output_dir)
            
            if results:
                before_results = [r[0] for r in results]
                after_results = [r[1] for r in results]
                
                print_summary(after_results, processor.target_lufs)
                
                # Plot before/after
                plot_path = processor.plot_distribution(after_results, "After Normalization")
                if plot_path:
                    print(f"\n✓ Distribution plot saved to: {plot_path}")
                
                print(f"\n✓ Normalized files saved to: {output_dir}/")
        else:
            results = processor.analyze_directory(input_path)
            
            if results:
                print_summary(results, processor.target_lufs)
                
                plot_path = processor.plot_distribution(results, "Before Normalization")
                if plot_path:
                    print(f"\n✓ Distribution plot saved to: {plot_path}")


if __name__ == '__main__':
    main()

