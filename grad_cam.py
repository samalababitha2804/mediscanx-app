import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model("model/pneumonia_model.h5")

# Pass dummy input once to "build" the model
_ = model(tf.zeros((1, 150, 150, 3)))

def generate_gradcam(pil_img):
    img = pil_img.resize((150, 150))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

    # Use the correct convolutional layer name
    conv_layer_name = "conv2d_2"  # Adjust if your model uses a different layer
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)[0]
    conv_outputs = conv_outputs[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))

    cam = np.zeros(conv_outputs.shape[0:2], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * conv_outputs[:, :, i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam.numpy(), (150, 150))
    cam -= cam.min()
    cam /= cam.max()
    cam = (cam * 255).astype("uint8")
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    img = np.array(img)
    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    return Image.fromarray(superimposed_img)
