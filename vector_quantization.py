import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from skimage import io
import numpy as np
image = io.imread("sample_image_for_vector_quantization.jpg")
pixels=image.reshape(-1,3)
kmeans=KMeans(n_clusters=16)
kmeans.fit(pixels)
compressed_pixels=kmeans.cluster_centers_[kmeans.labels_]
compressed_image=compressed_pixels.reshape(image.shape)
plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(image)
plt.subplot(1,2,2)
plt.title("Compressed Image (16 colors)")
plt.imshow(compressed_image.astype(np.uint8))
plt.show()
