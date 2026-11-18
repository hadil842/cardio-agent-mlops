import numpy as np
from PIL import Image, ImageDraw


IMAGE_SIZE = 128


def waveform_to_image(audio):
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)

    if samples.size == 0:
        raise ValueError("The audio recording is empty.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("The audio contains invalid values.")

    peak = float(np.max(np.abs(samples)))
    if peak == 0:
        raise ValueError("The audio recording contains only silence.")

    samples = samples / peak
    if samples.size < IMAGE_SIZE:
        samples = np.interp(
            np.linspace(0, samples.size - 1, IMAGE_SIZE),
            np.arange(samples.size),
            samples,
        ).astype(np.float32)

    chunks = np.array_split(samples, IMAGE_SIZE)
    minimums = np.asarray([chunk.min() for chunk in chunks])
    maximums = np.asarray([chunk.max() for chunk in chunks])
    means = np.asarray([chunk.mean() for chunk in chunks])

    def y_coordinate(value):
        return int(round((1.0 - value) * (IMAGE_SIZE - 1) / 2))

    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=255)
    drawing = ImageDraw.Draw(image)

    for x, (minimum, maximum) in enumerate(zip(minimums, maximums)):
        drawing.line(
            (x, y_coordinate(maximum), x, y_coordinate(minimum)),
            fill=0,
        )

    drawing.line(
        [
            (x, y_coordinate(value))
            for x, value in enumerate(means)
        ],
        fill=0,
        width=2,
    )

    return np.asarray(image, dtype=np.float32)[np.newaxis, :, :] / 255.0
