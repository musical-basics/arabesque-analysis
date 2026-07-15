"""Find playing segments separated by silence to locate the final full take."""
import wave, numpy as np

W = wave.open("analysis.wav", "rb")
sr = W.getframerate()
n = W.getnframes()
x = np.frombuffer(W.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
W.close()

hop = int(sr * 0.05)  # 50ms frames
nf = len(x) // hop
rms = np.sqrt(np.mean(x[: nf * hop].reshape(nf, hop) ** 2, axis=1))
db = 20 * np.log10(rms + 1e-9)
t = np.arange(nf) * 0.05

# noise floor estimate
floor = np.percentile(db, 10)
peak = np.percentile(db, 95)
thresh = floor + 0.25 * (peak - floor)
print(f"floor={floor:.1f} dB  p95={peak:.1f} dB  thresh={thresh:.1f} dB")

active = db > thresh

# find contiguous playing segments, merging gaps < 2.0s
segs = []
i = 0
while i < nf:
    if active[i]:
        j = i
        while j < nf:
            if active[j]:
                j += 1
            else:
                # look ahead: gap length
                k = j
                while k < nf and not active[k]:
                    k += 1
                if (k - j) * 0.05 < 2.0:  # short gap -> keep in same segment
                    j = k
                else:
                    break
        segs.append((t[i], t[min(j, nf - 1)]))
        i = j
    else:
        i += 1

print("\nPlaying segments (gaps >= 2.0s split):")
for s, e in segs:
    print(f"  {s:7.2f} - {e:7.2f}  ({e-s:6.1f}s)   [{int(s//60)}:{s%60:05.2f} - {int(e//60)}:{e%60:05.2f}]")
