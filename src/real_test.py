from PIL import Image
import numpy as np
import tflite_runtime.interpreter as tflite

# Load and preprocess image
img = Image.open("test.jpg").resize((224, 224))
img = np.array(img).astype(np.float32)

# Normalize
img = img / 255.0

# Add batch dimension
img = np.expand_dims(img, axis=0)

# Load model
interpreter = tflite.Interpreter(
    model_path="../models/conj_model_float16.tflite"
)
interpreter.allocate_tensors()

# Get details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Run inference
interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])

print("Raw Prediction:", output)

# Interpretation
if output[0][0] > output[0][1]:
    print("Final Result: Non-Anemic")
else:
    print("Final Result: Anemic")