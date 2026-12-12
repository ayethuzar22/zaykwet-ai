
import cv2
import pytesseract
from pathlib import Path

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "frame_15.png"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

h, w = image.shape[:2]

# Initial test region.
# Adjust according to actual comment position.
crop = image[
    int(h * 0.45):int(h * 0.95),
    int(w * 0.02):int(w * 0.80)
]

gray = cv2.cvtColor(
    crop,
    cv2.COLOR_BGR2GRAY
)

gray = cv2.resize(
    gray,
    None,
    fx=3,
    fy=3,
    interpolation=cv2.INTER_CUBIC
)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)

_, binary = cv2.threshold(
    enhanced,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

variants = {
    "gray": gray,
    "enhanced": enhanced,
    "binary": binary,
    "inverted": cv2.bitwise_not(binary)
}

for name, processed in variants.items():

    cv2.imwrite(
        str(BASE_DIR / f"ocr_{name}.png"),
        processed
    )

    for psm in [6, 11]:

        text = pytesseract.image_to_string(
            processed,
            lang="mya+eng",
            config=f"--oem 1 --psm {psm}"
        )

        print("\n" + "=" * 50)
        print(f"METHOD: {name} | PSM: {psm}")
        print("=" * 50)
        print(text)

print("\nOCR TEST COMPLETED")
