import cv2
import numpy as np
import time

# -------------------------
# Helper Functions
# -------------------------
def create_gaussian_kernel(ksize, sigma):
    """
    Creates a 2D Gaussian kernel array using mathematical formulas.
    """
    ax = np.linspace(-(ksize - 1) / 2., (ksize - 1) / 2., ksize)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))
    return kernel / np.sum(kernel)

def custom_gaussian_blur(image, ksize=(5, 5), sigma=1.5):
    """
    Applies a Gaussian blur to a 2D image.
    Generates the kernel from scratch, but uses cv2.filter2D to apply it 
    instantly rather than using slow Python 'for' loops.
    """
    # 1. Generate the custom kernel
    kernel = create_gaussian_kernel(ksize[0], sigma)
    
    # 2. Apply the convolution
    output = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)
    
    return output

def custom_pyr_down(img):
    """
    Manually replicates cv2.pyrDown by applying a custom Gaussian blur 
    and then downsampling the image by a factor of 2.
    """
    # Apply custom Gaussian Blur to prevent aliasing
    blurred = custom_gaussian_blur(img, ksize=(5, 5), sigma=1.5)
    
    # Downsample by taking every second pixel
    downsampled = blurred[::2, ::2]
    return downsampled

def get_subpix(img, center, win):
    """
    Extracts a sub-pixel accurate patch around the given center.
    """
    size = (2 * win + 1, 2 * win + 1)
    try:
        patch = cv2.getRectSubPix(img, size, (float(center[0]), float(center[1])))
    except cv2.error:
        return None
    return patch

# -------------------------
# Multi-Level Lucas-Kanade Optical Flow
# -------------------------
def optical_flow(I1, I2, input_points, window_size=15, max_level=3, tau=1e-4, max_iter=20, eps=0.03):
    I1g = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY).astype(np.float32) if I1.ndim == 3 else I1.astype(np.float32)
    I2g = cv2.cvtColor(I2, cv2.COLOR_BGR2GRAY).astype(np.float32) if I2.ndim == 3 else I2.astype(np.float32)

    # Build Pyramids using the custom downsampling function
    pyr1 = [I1g]
    pyr2 = [I2g]
    for _ in range(max_level):
        pyr1.append(custom_pyr_down(pyr1[-1]))
        pyr2.append(custom_pyr_down(pyr2[-1]))

    pts = np.asarray(input_points, dtype=np.float32).reshape(-1, 2)
    n_pts = pts.shape[0]
    status = np.ones((n_pts,), dtype=bool)
    
    curr_pts = pts.copy()

    for lvl in range(max_level, -1, -1):
        img1 = pyr1[lvl]
        img2 = pyr2[lvl]
        h, w = img1.shape
        
        Ix_all = cv2.Sobel(img1, cv2.CV_32F, 1, 0, ksize=3)
        Iy_all = cv2.Sobel(img1, cv2.CV_32F, 0, 1, ksize=3)

        for i in range(n_pts):
            if not status[i]: continue

            x_L = pts[i, 0] / (2**lvl)
            y_L = pts[i, 1] / (2**lvl)
            
            g = (curr_pts[i] / (2**lvl)) - [x_L, y_L]

            patch_I1 = get_subpix(img1, (x_L, y_L), window_size)
            patch_Ix = get_subpix(Ix_all, (x_L, y_L), window_size)
            patch_Iy = get_subpix(Iy_all, (x_L, y_L), window_size)

            if patch_I1 is None or patch_Ix is None or patch_Iy is None:
                status[i] = False
                continue

            Ix_v = patch_Ix.flatten()
            Iy_v = patch_Iy.flatten()

            G = np.array([
                [np.sum(Ix_v**2), np.sum(Ix_v * Iy_v)],
                [np.sum(Ix_v * Iy_v), np.sum(Iy_v**2)]
            ])

            try:
                if np.linalg.det(G) < tau:
                    status[i] = False
                    continue
                G_inv = np.linalg.inv(G)
            except np.linalg.LinAlgError:
                status[i] = False
                continue

            for _ in range(max_iter):
                curr_x, curr_y = x_L + g[0], y_L + g[1]
                
                if curr_x < 0 or curr_x >= w or curr_y < 0 or curr_y >= h:
                    status[i] = False
                    break

                patch_I2 = get_subpix(img2, (curr_x, curr_y), window_size)
                if patch_I2 is None:
                    status[i] = False
                    break

                It = patch_I2 - patch_I1
                b = np.array([-np.sum(It.flatten() * Ix_v), 
                              -np.sum(It.flatten() * Iy_v)])

                eta = G_inv @ b
                g += eta

                if np.linalg.norm(eta) < eps:
                    break

            curr_pts[i] = (np.array([x_L, y_L]) + g) * (2**lvl)

    return curr_pts, status

# -------------------------
# Main Tracking Script
# -------------------------
def main():
    # Note: Reduced winSize to 7 (15x15 total patch) for better stability
    lk_params = dict(winSize=(7, 7), maxLevel=3) 
    feature_params = dict(maxCorners=50, qualityLevel=0.2, minDistance=10, blockSize=7)

    trajectory_len = 30
    detect_interval = 1
    trajectories = []
    frame_idx = 0

    cap = cv2.VideoCapture('OpticalFlow2.mp4') 
    
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    out = cv2.VideoWriter("output_flow.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps_in, (width, height))

    prev_gray = None

    while True:
        start = time.time()
        suc, frame = cap.read()
        if not suc: 
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = frame.copy()

        if len(trajectories) > 0 and prev_gray is not None:
            p0 = np.float32([t[-1] for t in trajectories]).reshape(-1, 2)

            p1, st_fwd = optical_flow(prev_gray, frame_gray, p0, 
                                      window_size=lk_params['winSize'][0], 
                                      max_level=lk_params['maxLevel'])

            p0r, st_bwd = optical_flow(frame_gray, prev_gray, p1, 
                                       window_size=lk_params['winSize'][0], 
                                       max_level=lk_params['maxLevel'])

            d = np.linalg.norm(p0 - p0r, axis=1)
            good = (d < 2.0) & st_fwd & st_bwd

            new_trajectories = []
            for trajectory, (x, y), good_flag in zip(trajectories, p1, good):
                if not good_flag: continue
                trajectory.append((x, y))
                if len(trajectory) > trajectory_len:
                    del trajectory[0]
                new_trajectories.append(trajectory)
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)

            trajectories = new_trajectories
            if len(trajectories) > 0:
                cv2.polylines(img, [np.int32(t) for t in trajectories], False, (0, 255, 0), 2)

        if frame_idx % detect_interval == 0:
            mask = np.ones_like(frame_gray, dtype=np.uint8) * 255
            for t in trajectories:
                cv2.circle(mask, (int(t[-1][0]), int(t[-1][1])), 5, 0, -1)

            p = cv2.goodFeaturesToTrack(frame_gray, mask=mask, **feature_params)
            if p is not None:
                for x, y in p.reshape(-1, 2):
                    trajectories.append([(x, y)])

        frame_idx += 1
        prev_gray = frame_gray.copy()

        fps = 1.0 / max((time.time() - start), 1e-6)
        cv2.putText(img, f"FPS: {fps:.2f} | Tracks: {len(trajectories)}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out.write(img)

        cv2.imshow("Optical Flow", img)
        cv2.imshow("Track",mask)

        k = cv2.waitKey(10) & 0xFF
        if k == ord('q') or k == 27:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()