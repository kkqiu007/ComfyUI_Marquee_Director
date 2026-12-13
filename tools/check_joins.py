"""Check a rendered session: are the joins actually joins?

    python tools/check_joins.py my_chain
    python tools/check_joins.py "D:/.../output/h3_continuous/script/PROJECT_NAME"

Three things get measured, in increasing order of how much they tell you:

1. **Frame and audio bookkeeping.** Segment lengths against the manifest, each
   segment's soundtrack against its own picture length, handoff clips at exactly the
   frame count they claim. Cheap, and catches the failures that silently corrupt a
   chain rather than making it look wrong.

2. **Anchor fidelity.** Segment N's last frames against segment N+1's first frames.
   They should be near-identical; the floor to compare against is two unrelated spans
   of the same footage, printed beside it.

3. **Seam visibility.** The number that actually predicts a pop. Every adjacent frame
   pair in the joined cut is measured, and each join is placed in the distribution of
   the frames *around* it. A join in the normal range is a join you cannot see. A join
   in the bottom few percent is a bump, however good its raw PSNR looked. Each join is
   graded on the worst pair in the seam plus the three after it, because the visible
   pop is often the frame right after the cut, not the cut itself.

The joined cut is decoded in a stream (two frames resident), never as one tensor, so
chain length is not limited by RAM.

Run it from the pack directory with ComfyUI's Python, or pass --comfy.
"""

import argparse
import json
import os
import sys


def psnr(a, b):
    import torch
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10.0 * float(torch.log10(torch.tensor(1.0 / mse)))


def frame_stream(path):
    """Yield decoded frames as float32 (H, W, C) tensors, one at a time.

    Memory is the whole reason this exists. The joined cut used to be decoded
    into a single tensor before a single number was measured, which on a
    1420-frame 544x960 film is a 7.9 GB float32 allocation: the tool died with
    "DefaultCPUAllocator: not enough memory" at the seam step -- the one step
    that actually says whether a join is visible -- after happily printing the
    cheap checks above it. Streaming holds two frames, so the measurement works
    on a chain of any length. Same swscale rgb24 path as the ComfyUI decoder,
    so the dB numbers stay comparable to the calibration below.
    """
    import torch
    import av
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            yield torch.from_numpy(frame.to_ndarray(format="rgb24")).float() / 255.0


def adjacent_deltas(path):
    """(frame_count, [psnr between every adjacent pair]) without holding the film."""
    deltas = []
    prev = None
    count = 0
    for cur in frame_stream(path):
        if prev is not None:
            deltas.append(psnr(prev, cur))
        prev = cur
        count += 1
    return count, deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--comfy", default=None,
                    help="Path to the ComfyUI directory (default: three levels up)")
    ap.add_argument("--output", default=None,
                    help="ComfyUI output directory (default: <comfy>/output)")
    a = ap.parse_args()

    comfy = a.comfy or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    sys.path.insert(0, comfy)
    try:
        from comfy_api.input_impl import VideoFromFile
    except ImportError:
        raise SystemExit("could not import ComfyUI from %s -- pass --comfy" % comfy)

    out_dir = a.output or os.path.join(comfy, "output")
    # 既接受旧的 <session> 短名，也接受实际会话目录。后者对
    # <script>/<session> 嵌套布局和脚本名/会话名不同的 take 尤其重要。
    direct = os.path.abspath(a.session)
    if os.path.isfile(os.path.join(direct, "manifest.json")):
        directory = direct
    else:
        directory = os.path.join(out_dir, "h3_continuous", a.session)
    session_name = os.path.basename(os.path.normpath(directory))
    manifest_path = os.path.join(directory, "manifest.json")
    if not os.path.exists(manifest_path):
        raise SystemExit("no session at %s" % directory)

    def load(path):
        return VideoFromFile(path).get_components()

    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = manifest["segments"]
    fps = manifest.get("fps", 24)
    print("session %r: %d segments at %dx%d\n"
          % (session_name, len(records), manifest.get("width", 0), manifest.get("height", 0)))

    ok = True
    frames, audio = {}, {}
    print("--- segments ---")
    for r in records:
        c = load(os.path.join(directory, r["file"]))
        frames[r["index"]], audio[r["index"]] = c.images, c.audio
        n = frames[r["index"]].shape[0]
        note = "" if n == r["length"] else "  <-- disagrees with the manifest (%d)" % r["length"]
        ok &= n == r["length"]
        print("  %2d  %3d frames (%.2fs)  handoff %2d  seed %d%s"
              % (r["index"] + 1, n, n / float(fps), r["handoff"], r["seed"], note))

    print("\n--- audio against picture ---")
    for r in records:
        a_ = audio[r["index"]]
        if a_ is None:
            print("  %2d  NO AUDIO TRACK" % (r["index"] + 1)); ok = False; continue
        seconds = a_["waveform"].shape[-1] / float(a_["sample_rate"])
        drift = seconds - r["length"] / float(fps)
        flag = "" if abs(drift) <= 0.15 else "  <-- more than a few frames out"
        ok &= abs(drift) <= 0.15
        print("  %2d  %.3fs audio, %+.3fs against picture%s"
              % (r["index"] + 1, seconds, drift, flag))

    print("\n--- anchor fidelity (segment end vs next segment's opening) ---")
    for i in range(len(records) - 1):
        h = records[i]["handoff"]
        if not h:
            continue
        d = psnr(frames[i][-h:], frames[i + 1][:h])
        floor = psnr(frames[i][:h], frames[i + 1][:h])
        print("  %d -> %d : %5.1f dB   (unrelated-span floor %.1f dB)" % (i + 1, i + 2, d, floor))

    joined = os.path.join(directory, "%s.mp4" % session_name)
    if os.path.exists(joined):
        print("\n--- seam visibility in the joined cut ---")
        try:
            total, deltas = adjacent_deltas(joined)
        except ImportError:
            print("  skipped: PyAV is not importable (pip install av)")
            total, deltas = 0, []
        expected = (sum(r["length"] for r in records)
                    - sum(r["handoff"] for r in records[:-1]))
        flag = "" if total == expected else "  <-- expected %d" % expected
        ok &= total == expected
        print("  %d frames (%.2fs)%s" % (total, total / float(fps), flag))

        # Compare each join against the frames *around* it, not against the whole cut.
        # Whole-cut percentiles are confounded by how much the footage moves: a calm shot
        # has small frame-to-frame deltas, so any join looks terrible against its own
        # median, while a busy shot hides the same join. Measured on two chains of
        # identical join quality, whole-cut percentiles read 1-3% and 13-31% purely
        # because one was a slow misty walk and the other a busy street. The local
        # window has the same motion as the join itself, so the gap is comparable
        # across content.
        window = 24  # a second either side
        cut = 0
        if not deltas:
            print("  no frame deltas -- nothing to compare the joins against")
        for i, r in enumerate(records[:-1]):
            cut += r["length"] - (records[i - 1]["handoff"] if i else 0)
            if not 0 < cut < len(deltas):
                print("  join %d->%d at frame %d: outside the decoded range"
                      % (i + 1, i + 2, cut))
                continue
            d = deltas[cut - 1]
            # ★ The pair straddling the cut is not the whole story. Measured on a
            # delivered five-segment session: joins 1->2 and 2->3 read "-0.4 / +1.8 dB,
            # sits in its own neighbourhood" while the pair *after* the cut carried a
            # 5.8x and 6.4x motion spike (MAD 0.157 / 0.116 against a 0.027 body median).
            # That spike is the pop people see on screen -- a pinned prefix brakes the
            # motion, the first free latent pays it back in one frame. So every join is
            # graded on the worst of the seam pair plus the three after it.
            span = deltas[cut - 1:min(len(deltas), cut + 3)]
            worst = min(span)
            worst_at = cut - 1 + span.index(worst)
            near = ([deltas[k] for k in range(max(0, cut - 1 - window), cut - 1)] +
                    [deltas[k] for k in range(cut, min(len(deltas), cut + window))])
            local = sorted(near)[len(near) // 2]
            gap = worst - local
            tail = "" if worst_at == cut - 1 else "  (worst pair is %d->%d, not the cut)" % (
                worst_at, worst_at + 1)
            # Calibrated on a seven-segment 864x480 chain that reads as one unbroken
            # take on screen. Its six joins spanned -0.6 to -5.6 dB against local
            # motion, mean -2.9. So a join being a few dB below its neighbourhood is
            # normal and invisible; past about -6 dB you are outside anything that
            # reference build ever did.
            if gap >= -3.0:
                verdict = "sits in its own neighbourhood"
            elif gap >= -6.0:
                verdict = "normal for a chain (reference: -0.6 to -5.6 dB)"
            else:
                verdict = "bigger than any join in the reference build -- look at it"
            print("  join %d->%d at frame %4d: %5.1f dB at the cut, worst in window "
                  "%5.1f dB vs %5.1f dB locally (%+.1f dB)  [%s]%s"
                  % (i + 1, i + 2, cut, d, worst, local, gap, verdict, tail))
            ok &= gap >= -6.0
        if deltas:
            print("  (whole cut: median %.1f dB, worst %.1f dB -- context only, the local "
                  "comparison above is the one that means anything)"
                  % (sorted(deltas)[len(deltas) // 2], min(deltas)))
    else:
        print("\n  no joined cut yet -- run H3 Chain to Video")

    print("\n%s" % ("looks good" if ok else "something above needs a look"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
