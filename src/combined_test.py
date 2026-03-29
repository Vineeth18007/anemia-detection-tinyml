from PIL import Image
import numpy as np
import tflite_runtime.interpreter as tflite

def run_model(model_path, image_path):
    img = Image.open(image_path).resize((224, 224))
    img = np.array(img).astype(np.float32)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    return output

# Run both models
eye_output = run_model("../models/conj_model_float16.tflite", "test.jpg")
finger_output = run_model("../models/finger_model_float16.tflite", "test.jpg")

print("Eye Output:", eye_output)
print("Finger Output:", finger_output)

# Combine (simple average)
final_output = (eye_output + finger_output) / 2

print("Combined Output:", final_output)

# Final decision
if final_output[0][0] > final_output[0][1]:
    print("Final Result: Non-Anemic")
else:
    print("Final Result: Anemic")   