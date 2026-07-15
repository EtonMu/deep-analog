#!/usr/bin/env python3
"""
Deep Analog — Inference Benchmark
Measures per-stage latency at multiple resolutions.

Usage:
    python benchmark.py --style-lut ../models_v3_style/style_lut_best.pth --device cpu
    python benchmark.py --style-lut ../models_v3_style/style_lut_best.pth --device mps
    python benchmark.py --style-lut ../models_v3_style/style_lut_best.pth --device cuda
"""

import argparse
import time
import platform
import torch
import torch.nn.functional as F
from models import StyleLUTNet, match_tone_curve, render_grain, render_halation
from pipeline import analyze_reference_tone, apply_film_tone, DEFAULT_FILM_PARAMS


def get_device_name(device):
    d = str(device)
    if 'cuda' in d:
        return torch.cuda.get_device_name(0)
    elif 'mps' in d:
        chip = platform.processor()
        return f'Apple Silicon ({chip})'
    else:
        return platform.processor() or 'CPU'


def sync_device(device):
    """Synchronize for accurate timing."""
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def benchmark_stage(fn, *args, warmup=5, repeats=20, device=None):
    """Time a function: warmup, then measure repeats, return median ms."""
    for _ in range(warmup):
        fn(*args)
    sync_device(device)

    times = []
    for _ in range(repeats):
        sync_device(device)
        t0 = time.perf_counter()
        result = fn(*args)
        sync_device(device)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    times.sort()
    median = times[len(times) // 2]
    mean = sum(times) / len(times)
    return median, mean, result


def run_benchmark(style_lut_path, device_str):
    # ── Device ──
    if device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_str)

    dev_name = get_device_name(device)
    print(f'Device: {device}  ({dev_name})')
    print(f'PyTorch: {torch.__version__}')
    print()

    # ── Load model ──
    model = StyleLUTNet(lut_dim=33, lut_dim_low=17).to(device)
    ckpt = torch.load(style_lut_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f'StyleLUTNet loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params')
    print()

    # ── Film params ──
    fp = DEFAULT_FILM_PARAMS
    sigma_t = torch.tensor([[fp['sigma']]], device=device)
    grain_size_t = torch.tensor([[fp['grain_size']]], device=device)
    lum_params_t = torch.tensor([[fp['lum_a'], fp['lum_b'], fp['lum_c']]], device=device)
    h_threshold_t = torch.tensor([[fp['h_threshold']]], device=device)
    h_radius_t = torch.tensor([[fp['h_radius']]], device=device)
    h_intensity_t = torch.tensor([[fp['h_intensity']]], device=device)
    h_color_bias_t = torch.tensor([fp['h_color_bias']], device=device)

    # ── Resolutions ──
    resolutions = {
        '480p':  (480, 480),
        '1080p': (1920, 1080),
        '4K':    (3840, 2160),
    }

    results = {}

    for res_name, (W, H) in resolutions.items():
        print(f'{"=" * 60}')
        print(f'  Resolution: {res_name} ({W}x{H})')
        print(f'{"=" * 60}')

        # Synthetic inputs
        target = torch.rand(1, 3, H, W, device=device)
        reference = torch.rand(1, 3, H, W, device=device)
        ref_224 = torch.rand(1, 3, 224, 224, device=device)

        stage_times = {}

        with torch.no_grad():
            # Stage 1: StyleLUT encoding (reference → LUT)
            def encode_lut():
                return model.predict_lut(ref_224)

            med, avg, (lut, feat) = benchmark_stage(encode_lut, warmup=5, repeats=20, device=device)
            stage_times['LUT Encoding'] = med
            print(f'  LUT Encoding (ResNet-18 → 17³ LUT):  {med:7.1f} ms')

            # Stage 2: LUT Application (trilinear interp at full res)
            def apply_lut():
                return model.trilinear(lut, target)

            med, avg, graded = benchmark_stage(apply_lut, warmup=5, repeats=20, device=device)
            stage_times['LUT Application'] = med
            print(f'  LUT Application (trilinear interp):   {med:7.1f} ms')

            # Stage 3: Tone curve matching
            def tone_match():
                return match_tone_curve(graded, reference, strength=0.7)

            med, avg, tone_matched = benchmark_stage(tone_match, warmup=3, repeats=10, device=device)
            stage_times['Tone Matching'] = med
            print(f'  Tone Curve Matching:                  {med:7.1f} ms')

            # Stage 4: Film tone processing
            ref_tone = analyze_reference_tone(reference)
            def film_tone():
                return apply_film_tone(tone_matched, ref_tone, strength=0.7)

            med, avg, film_toned = benchmark_stage(film_tone, warmup=3, repeats=10, device=device)
            stage_times['Film Tone'] = med
            print(f'  Film Tone Processing:                 {med:7.1f} ms')

            # Stage 5: Multi-scale grain
            def grain():
                return render_grain(film_toned, sigma_t, grain_size_t, lum_params_t)

            med, avg, (grained, _) = benchmark_stage(grain, warmup=3, repeats=10, device=device)
            stage_times['Grain'] = med
            print(f'  Multi-scale Grain:                    {med:7.1f} ms')

            # Stage 6: Per-channel halation
            def halation():
                return render_halation(grained, h_threshold_t, h_radius_t, h_intensity_t, h_color_bias_t)

            med, avg, _ = benchmark_stage(halation, warmup=3, repeats=10, device=device)
            stage_times['Halation'] = med
            print(f'  Per-channel Halation:                 {med:7.1f} ms')

        # Summaries
        color_grading = stage_times['LUT Encoding'] + stage_times['LUT Application']
        film_physics = stage_times['Tone Matching'] + stage_times['Film Tone'] + stage_times['Grain'] + stage_times['Halation']
        total = color_grading + film_physics

        print(f'  {"─" * 48}')
        print(f'  Color Grading (encode + LUT):         {color_grading:7.1f} ms')
        print(f'  Film Physics (tone+grain+halation):   {film_physics:7.1f} ms')
        print(f'  Full Pipeline Total:                  {total:7.1f} ms  ({1000/total:.1f} FPS)')
        print()

        results[res_name] = {
            'stages': stage_times,
            'color_grading': color_grading,
            'film_physics': film_physics,
            'total': total,
            'fps': 1000 / total,
        }

    # ── Summary table ──
    print(f'\n{"=" * 60}')
    print(f'  SUMMARY: {dev_name}')
    print(f'{"=" * 60}')
    print(f'  {"Resolution":<10} {"Color Grade":>12} {"Film Physics":>13} {"Total":>10} {"FPS":>8}')
    print(f'  {"─" * 53}')
    for res_name in resolutions:
        r = results[res_name]
        print(f'  {res_name:<10} {r["color_grading"]:>10.1f}ms {r["film_physics"]:>11.1f}ms {r["total"]:>8.1f}ms {r["fps"]:>7.1f}')
    print()

    # ── Export-only LUT note ──
    print('  Note: Exported .cube LUT can be applied in Photoshop/Resolve')
    print('  at native application speed (zero neural-network cost).')
    print()

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Deep Analog Inference Benchmark')
    parser.add_argument('--style-lut', required=True, help='Path to StyleLUTNet checkpoint')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'],
                        help='Device to benchmark on')
    args = parser.parse_args()

    run_benchmark(args.style_lut, args.device)
