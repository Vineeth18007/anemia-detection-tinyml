import numpy as np
import tflite_runtime.interpreter as tflite

# Load model
interpreter = tflite.Interpreter(model_path="../models/conj_model_float16.tflite")
interpreter.allocate_tensors()

# Get details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape']
print("Input shape:", input_shape)

# Dummy input
input_data = np.random.random_sample(input_shape).astype(np.float32)

# Run
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

# Output
output_data = interpreter.get_tensor(output_details[0]['index'])

print("Model ran successfully!")
print("Output:", output_data)