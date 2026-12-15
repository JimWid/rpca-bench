import cv2
import time
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

def gray_scaling(frame, size=(160, 120)):
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.resize(frame_gray, size, interpolation=cv2.INTER_AREA)

    return frame_gray.astype(np.float64) / 255.0

def load_video_frames(path):
    paths = sorted(glob.glob(os.path.join(path, "in*.jpg")))
    paths = paths[469::5][:100] # start at 470 frames, every 5th frame, only keep 100

    frames = [gray_scaling(cv2.imread(p)) for p in paths]

    # Returning frames to Video
    V = np.stack(frames) # [100, 120, 160] = (frames, height, width)

    return V

def plotting_frame(video, L, S, frame=70):

    t, h, w = video.shape # [frame, height, width]
    L = L.T.reshape(t, h, w)
    S = S.T.reshape(t, h, w)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(video[frame], cmap="gray", vmin=0, vmax=1); ax[0].set_title(f"Original Frame {frame}")
    ax[1].imshow(L[frame], cmap="gray", vmin=0, vmax=1); ax[1].set_title(f"L (low-rank)")
    ax[2].imshow(np.abs(S[frame]), cmap="gray"); ax[2].set_title(f"|S| (sparse)")
    plt.show()

def benchmark_algorithm(algorithm_class, X, runs=5, **kwargs):

    times = []
    final_ranks = []
    errors = []

    for _ in range(runs):

        model = algorithm_class(X, verbose=False, **kwargs)

        start = time.perf_counter()

        L, S, rank = model.fit()

        elapsed = time.perf_counter() - start

        times.append(elapsed)
        final_ranks.append(rank)

        M = X.reshape(X.shape[0], -1).T # [h * w, t]

        error = (
            np.linalg.norm(M - L - S, 'fro')
            / np.linalg.norm(M, 'fro')
        )

        errors.append(error)

    print(f"model: {algorithm_class.__name__}")
    print(f"median_time: {np.median(times):.4f} seconds")
    print(f"mean_time: {np.mean(times):.4f} seconds")
    print(f"std_time: {np.std(times):.4f} seconds")
    print(f"median_rank: {np.median(final_ranks)}")
    print(f"median_error: {np.median(errors):.4f}")
    print(f"all_times: {times}\n")