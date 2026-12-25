import argparse
import csv
import json
import os
import subprocess

import numpy as np
import torch
import pycvvdp
from pycvvdp.video_source import video_source
from pycvvdp.display_model import vvdp_display_photometry

# Compares a tone-mapped SDR video against its HDR source with ColorVideoVDP.
# The reference is the source decoded exactly like io.cpp does (PQ to absolute nits,
# BT.2020 to BT.709 with negatives clamped) and shown on an HDR display model.
# The test is the 8-bit sRGB output shown on an SDR display model.

REF_DISPLAY = "standard_hdr_linear"
TEST_DISPLAY = "standard_fhd"


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", path],
        capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den), int(s["nb_read_frames"])


def pq_to_nits(v):
    m1 = 2610.0 / 16384.0
    m2 = 2523.0 / 32.0
    c1 = 3424.0 / 4096.0
    c2 = 2413.0 / 128.0
    c3 = 2392.0 / 128.0
    vp = np.power(np.clip(v, 0.0, 1.0), 1.0 / m2)
    num = np.maximum(vp - c1, 0.0)
    den = np.maximum(c2 - c3 * vp, 1e-6)
    return 10000.0 * np.power(num / den, 1.0 / m1)


BT2020_TO_BT709 = np.array([
    [1.660491, -0.587641, -0.072850],
    [-0.124550, 1.132900, -0.008349],
    [-0.018151, -0.100579, 1.118730],
], dtype=np.float32)


class FrameStream:
    """Reads frames of one video in order through ffmpeg and keeps the last few in a cache."""

    def __init__(self, path, w, h, pix_fmt, bytes_per_value):
        self.path = path
        self.w = w
        self.h = h
        self.pix_fmt = pix_fmt
        self.frame_bytes = w * h * 3 * bytes_per_value
        self.cache = {}
        self.proc = None
        self.next_index = 0

    def _open(self):
        if self.proc is not None:
            self.proc.kill()
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "fatal", "-i", self.path, "-f", "rawvideo", "-pix_fmt", self.pix_fmt, "-"],
            stdout=subprocess.PIPE)
        self.next_index = 0

    def get(self, index):
        if index in self.cache:
            return self.cache[index]
        if self.proc is None or index < self.next_index:
            self._open()
        raw = None
        while self.next_index <= index:
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) != self.frame_bytes:
                raise RuntimeError(f"{self.path}: could not read frame {self.next_index}")
            self.next_index += 1
        self.cache[index] = raw
        # The metric asks for the same frame in a few color spaces, then moves on.
        for old in [k for k in self.cache if k < index - 2]:
            del self.cache[old]
        return raw

    def close(self):
        if self.proc is not None:
            self.proc.kill()


class TonemapVsHdrSource(video_source):

    def __init__(self, ref_path, test_path, max_frames=0, first_frame=0, ref_sdr=False):
        self.ref_sdr = ref_sdr
        rw, rh, fps, rn = probe(ref_path)
        tw, th, _, tn = probe(test_path)
        if (rw, rh) != (tw, th):
            raise RuntimeError(f"size mismatch: reference {rw}x{rh}, test {tw}x{th}")
        self.w = rw
        self.h = rh
        self.fps = fps
        self.first_frame = first_frame
        self.n = min(rn, tn) - first_frame
        if max_frames > 0:
            self.n = min(self.n, max_frames)
        self.test = FrameStream(test_path, tw, th, "rgb24", 1)
        self.test_dm = vvdp_display_photometry.load(TEST_DISPLAY, [])
        if ref_sdr:
            self.ref = FrameStream(ref_path, rw, rh, "rgb24", 1)
            self.ref_dm = self.test_dm
        else:
            self.ref = FrameStream(ref_path, rw, rh, "rgb48le", 2)
            self.ref_dm = vvdp_display_photometry.load(REF_DISPLAY, [])

    def get_video_size(self):
        return (self.h, self.w, self.n)

    def get_frames_per_second(self):
        return self.fps

    def get_reference_frame(self, frame, device, colorspace):
        if self.ref_sdr:
            return self._sdr_frame(self.ref, frame, device, colorspace)
        raw = self.ref.get(self.first_frame + frame)
        rgb = np.frombuffer(raw, dtype="<u2").reshape(self.h, self.w, 3).astype(np.float32) / 65535.0
        nits = pq_to_nits(rgb) @ BT2020_TO_BT709.T
        nits = np.maximum(nits, 0.0).astype(np.float32)
        t = torch.from_numpy(nits).permute(2, 0, 1)[None, :, None, :, :].to(device)
        return self.ref_dm.source_2_target_colorspace(t, colorspace)

    def get_test_frame(self, frame, device, colorspace):
        return self._sdr_frame(self.test, frame, device, colorspace)

    def _sdr_frame(self, stream, frame, device, colorspace):
        raw = stream.get(self.first_frame + frame)
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(self.h, self.w, 3)
        t = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None, :, None, :, :].to(device).float() / 255.0
        return self.test_dm.source_2_target_colorspace(t, colorspace)

    def close(self):
        self.ref.close()
        self.test.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="HDR source video (PQ, BT.2020), or an 8-bit video with --ref-sdr")
    parser.add_argument("--ref-sdr", action="store_true",
                        help="the reference is another tone-mapped video on the same SDR display (visibility of the change)")
    parser.add_argument("--test", required=True, nargs="+", help="tone-mapped 8-bit videos (lossless .mkv)")
    parser.add_argument("--csv", required=True, help="results file, one row per test video is appended")
    parser.add_argument("--clip", required=True, help="clip name written to the csv")
    parser.add_argument("--frames", type=int, default=0, help="limit the number of frames (0 = all)")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--heatmap-dir", default="", help="also save the distortion map (first channel, float16) as .npy")
    args = parser.parse_args()

    heatmap = "raw" if args.heatmap_dir else None
    metric = pycvvdp.cvvdp(display_name=TEST_DISPLAY, heatmap=heatmap, quiet=True)
    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["clip", "reference", "test", "frames", "jod"])
        for test_path in args.test:
            vs = TonemapVsHdrSource(args.ref, test_path, args.frames, args.first_frame, args.ref_sdr)
            with torch.no_grad():
                jod, stats = metric.predict_video_source(vs)
            vs.close()
            name = os.path.splitext(os.path.basename(test_path))[0]
            ref_name = os.path.splitext(os.path.basename(args.ref))[0] if args.ref_sdr else "hdr_source"
            print(f"{args.clip} {name} vs {ref_name}: {jod.item():.4f} JOD over {vs.n} frames")
            writer.writerow([args.clip, ref_name, name, vs.n, f"{jod.item():.4f}"])
            f.flush()
            if args.heatmap_dir:
                os.makedirs(args.heatmap_dir, exist_ok=True)
                hm = stats["heatmap"][0, 0].cpu().numpy().astype(np.float16)
                np.save(os.path.join(args.heatmap_dir, f"{args.clip}_{name}_vs_{ref_name}.npy"), hm)


if __name__ == "__main__":
    main()
