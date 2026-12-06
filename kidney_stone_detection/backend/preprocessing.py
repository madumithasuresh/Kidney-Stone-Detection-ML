import cv2
import numpy as np

from skimage.feature import hog, local_binary_pattern


def preprocess_image(image):
    """
    Preprocess an OpenCV image for feature extraction.
    """
    if image is None:
        raise ValueError("Invalid image")

    image = cv2.resize(
        image,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.medianBlur(gray, 3)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(blurred)

    return enhanced


def extract_features_from_image(image):
    """
    Preprocess image and extract the same
    1779-dimensional features used during training.
    """

    enhanced = preprocess_image(image)

    # -----------------------------
    # HOG FEATURES
    # -----------------------------
    hog_features = hog(
        enhanced,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # -----------------------------
    # LBP FEATURES
    # -----------------------------
    radius = 1
    points = 8 * radius

    lbp = local_binary_pattern(
        enhanced,
        points,
        radius,
        method="uniform"
    )

    n_bins = points + 2

    lbp_histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )

    lbp_histogram = (
        lbp_histogram.astype(np.float32)
        / (lbp_histogram.sum() + 1e-8)
    )

    # -----------------------------
    # INTENSITY FEATURES
    # -----------------------------
    intensity_features = np.array(
        [
            np.mean(enhanced),
            np.std(enhanced),
            np.percentile(enhanced, 10),
            np.percentile(enhanced, 50),
            np.percentile(enhanced, 90)
        ],
        dtype=np.float32
    )

    # -----------------------------
    # COMBINE ALL FEATURES
    # -----------------------------
    features = np.concatenate(
        [
            hog_features.astype(np.float32),
            lbp_histogram,
            intensity_features
        ]
    )

    return enhanced, features.astype(np.float32)


def extract_features(image_path):
    """
    Used by the training script.
    Reads an image from a file path and
    returns the feature vector.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    _, features = extract_features_from_image(image)

    return features


def get_preprocessed_image(image_path):
    """
    Returns the preprocessed image from a file path.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return preprocess_image(image)