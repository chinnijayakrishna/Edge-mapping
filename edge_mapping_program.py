import cv2
import numpy as np
import matplotlib.pyplot as plt

def vertical_gradient(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.abs(grad)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX)
    return grad.astype(np.uint8)

def detect_contour(grad, start_ratio, end_ratio, max_step=3):
    h, w = grad.shape
    contour = np.zeros(w, dtype=np.int32)

    y_start = int(h * start_ratio)
    y_end = int(h * end_ratio)

    for x in range(w):
        column = grad[y_start:y_end, x]
        y_candidate = np.argmax(column) + y_start

        if x == 0:
            contour[x] = y_candidate
        else:
            prev = contour[x - 1]
            delta = y_candidate - prev

            if abs(delta) > max_step:
                y_candidate = prev + np.sign(delta) * max_step

            contour[x] = y_candidate

    contour = cv2.medianBlur(contour.astype(np.uint8), 9)

    contour = cv2.GaussianBlur(contour, (31, 1), 0)

    return contour.astype(np.int32)

def denoise_between_contours(gray, top, bottom):
    denoised_full = cv2.fastNlMeansDenoising(gray, None, 15, 7, 21)
    h, w = gray.shape
    result = gray.copy()

    for x in range(w):
        y1 = int(top[x].item())
        y2 = int(bottom[x].item())


        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        if y2 > y1:
            result[y1:y2, x] = denoised_full[y1:y2, x]

    return result

image_path = "19.BMP"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError("Image not found")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
grad = vertical_gradient(gray)

bottom = detect_contour(grad, 0.45, 1.0)
top = detect_contour(grad, 0.0, 0.45)

denoised = denoise_between_contours(gray, top, bottom)

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.plot(bottom, color="red", linewidth=2, label="Bottom contour")
plt.plot(top, color="cyan", linewidth=2, label="Top contour")
plt.title("Detected Top & Bottom Contours")
plt.legend()
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(denoised, cmap="gray")
plt.title("Denoised Region Between Contours")
plt.axis("off")

plt.tight_layout()
plt.show()

